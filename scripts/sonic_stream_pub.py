#!/usr/bin/env python3
"""SONIC 参考动作流发布端（控制台本机 .45，按需拉起）——离线 PICO。

把录制片段的 G1 参考动作按 PICO streamer 同款线格式推给机器人：
  * ZMQ XPUB  bind tcp://*:${port}，topic "pose"
      [b"pose"][1280 字节 JSON 头（null 填充）][字段二进制拼接，小端]
      header = {"v":1,"endian":"le","count":1,"fields":[{name,dtype,shape}...]}
    协议 v1（关节流）：joint_pos (N,29) f32, joint_vel (N,29) f32,
                      body_quat_w (N,4) f32 (w,x,y,z), frame_index (N,) i64,
                      catch_up u8=0
    29 关节顺序 = isaaclab 交错序（deploy JointPositions 存储口径，
    L/R 成对交错：Lhp,Rhp,wy,Lhr,Rhr,wr,...）。ref29 CSV 为分组序，
    发送前经 MUJOCO_TO_ISAACLAB 置换。
  * 同一端口 topic "command"（zmq_manager 控制口）
      fields: start u8, stop u8, planner u8, pause u8
      start=1 + planner=0 → 进入 STREAMED_MOTION 模式并启动控制
      pause=1 → 部署端 operator_state.play=false，原地保持当前帧（真机暂停），
      再次 pause=0 从当前帧继续（需 .46 部署为带 pause 字段的版本）
  * HTTP    bind 0.0.0.0:${http_port}  控制口（控制台代理调用）
      GET /status   /play   /pause   /resume   /stop   /audio.pcm   /volume?level=N
      /play?start_in=3.0  → 返回 start_epoch；此时刻发送整段预载帧
      /audio.pcm → .46 机器人音频播放器拉取：16k mono s16 裸 PCM，
                   速度已按 --speed 烘焙（ffmpeg atempo + alimiter），按 (clip,speed) 缓存
      /volume?level=N → 机器人扬声器音量（0–100，播放器轮询后 SetVolume 实时生效）

预载模式（E29 起）：deploy 的流合并器按"播放位点为左界、HISTORY=5"
滚动裁剪窗口；且政策播放游标固定按控制频率 50Hz 每 tick +1 帧（源码
"Frame advancement at control frequency (50Hz)"），结束钳制在
timesteps − saved_frame_for_observation_window_（当前配置 47 帧）。
因此：时间线重采样到 50Hz 后单包发送；尾部补 60 帧站立填充，保证收尾
段不被钳制吃掉；/play 先发 command 进入 STREAMED MOTION 并 engage
（~1.5s），到 start_epoch 一次性发送全部帧，deploy 自行从第 0 帧实时播完。

时间线：站立保持 → N 帧插值过渡到片段第 0 帧 → 舞蹈 → 尾部插值回站立。
开播前机器人应已进入 ZMQ streaming 模式并重置朝向，本站用 XPUB 订阅
事件判定"链路连通"，未连通拒绝 play（--allow-unconnected 可放开）。
--speed 只作用于舞蹈段：保持/过渡/收尾仍是真实秒数，舞蹈按 speed 重采样进
50Hz 线格式（慢放插帧、快放抽帧），部署端控制节拍固定不变。
pause/resume 通过 command 的 pause 字段让部署端冻结/恢复播放游标；
stop 发送 command stop，部署端按 operator_state.stop 优雅退出——收演即结束部署进程。

用法（在控制台本机 .45 上）：
  python scripts/sonic_stream_pub.py --clip-dir data/uploads/<clip>
  python scripts/sonic_stream_pub.py ... --probe   # 订阅端自检
"""
import argparse
import json
import math
import os
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HEADER_SIZE = 1280
TOPIC = b"pose"
CMD_TOPIC = b"command"

# 机器人扬声器音频口径：G1 AudioClient.PlayStream 只收 16kHz 单声道 s16
AUDIO_RATE = 16000
AUDIO_BYTES_PER_S = AUDIO_RATE * 2
AUDIO_CACHE = "/tmp/gear_sonic_audio"

# 部署端 policy_parameters.hpp default_angles（站立位）
DEFAULT_STAND = [
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,      # left leg
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,      # right leg
    0.0, 0.0, 0.0,                              # waist yaw/roll/pitch
    0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,          # left arm
    0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,         # right arm
]

# ref29/G1_JOINTS 为分组（mujoco/硬件）序；deploy 的 JointPositions 以 isaaclab
# 交错序存储，ZMQ 路径写入时不做置换，故在线格式里按 deploy 的
# mujoco_to_isaaclab 表转为交错序：isaaclab_slot i ← 分组下标表[i]。
MUJOCO_TO_ISAACLAB = [0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10,
                      16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28]

DTYPE = {"f32": "f", "f64": "d", "i32": "i", "i64": "q", "u8": "B"}


def load_clip(clip_dir, ref29=""):
    import numpy as np
    clip = os.path.basename(os.path.normpath(clip_dir))
    csvp = ref29 or os.path.join(clip_dir, "retarget", clip + "_ref29.csv")
    rows = [r for r in open(csvp, "r", encoding="utf-8", errors="replace")
            if r.strip() and not r.lstrip().startswith("#")]
    arr = np.array([[float(x) for x in r.split(",")] for r in rows], dtype=np.float64)
    if arr.shape[1] < 36:
        raise SystemExit("CSV 不是 36 列（含根轨迹）：%s，请先跑带根重提取" % csvp)
    fps = 30.0
    tb = os.path.join(clip_dir, "timebase.json")
    if os.path.exists(tb):
        fps = float(json.load(open(tb, "r", encoding="utf-8")).get("fps") or 30.0)
    joint_pos = arr[:, 7:36]
    q = arr[:, 3:7]                          # 根四元数 xyzw → body_quat wxyz
    body_quat = np.stack([q[:, 3], q[:, 0], q[:, 1], q[:, 2]], axis=1)
    print("[stream] 载入 %s：%d 帧 @ %.1f Hz（%s）"
          % (clip, len(joint_pos), fps, os.path.basename(csvp)))
    return joint_pos, body_quat, fps, clip


def nlerp(q0, q1, s):
    import numpy as np
    q = (1.0 - s) * q0 + s * q1
    if np.dot(q0, q1) < 0:
        q = (1.0 - s) * q0 - s * q1
    return q / (np.linalg.norm(q) or 1.0)


def yaw_only_quat_wxyz(q):
    """去掉根姿态 roll/pitch，保留 yaw；输入/输出均为 wxyz。"""
    import numpy as np
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0])
    w, x, y, z = w / n, x / n, y / n, z / n
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])


def build_timeline(joint_pos, body_quat, fps, lead_hold=1.0, blend=0.6, tail=1.0, speed=1.0):
    import numpy as np
    stand = np.array(DEFAULT_STAND, dtype=np.float64)
    # speed 只缩放舞蹈段；保持/过渡/收尾按真实秒数，因此先按 speed 放大帧数，
    # 重采样除以 speed 后正好还原成 lead_hold/blend/tail 秒。
    n_hold = max(1, int(round(lead_hold * fps * speed)))
    n_blend = max(2, int(round(blend * fps * speed)))
    n_tail = max(2, int(round(tail * fps * speed)))
    q0 = body_quat[0]
    q_start = yaw_only_quat_wxyz(q0)
    q_end = yaw_only_quat_wxyz(body_quat[-1])
    hold = np.tile(stand, (n_hold, 1))
    s = np.linspace(0.0, 1.0, n_blend)[:, None]
    blend_in = (1.0 - s) * stand + s * joint_pos[0]
    s = np.linspace(0.0, 1.0, n_tail)[:, None]
    blend_out = (1.0 - s) * joint_pos[-1] + s * stand
    jp = np.vstack([hold, blend_in, joint_pos, blend_out])
    quat_in = np.stack([nlerp(q_start, q0, float(u))
                        for u in np.linspace(0.0, 1.0, n_blend)])
    quat_out = np.stack([nlerp(body_quat[-1], q_end, float(u))
                         for u in np.linspace(0.0, 1.0, n_tail)])
    quats = np.vstack([np.tile(q_start, (n_hold, 1)), quat_in, body_quat,
                       quat_out])
    vel = np.gradient(jp, axis=0) * fps
    idx = np.arange(len(jp), dtype=np.int64)
    print("[stream] 时间线 %d 帧（站立 %d + 过渡 %d + 舞蹈 %d + 收尾 %d）"
          % (len(jp), n_hold, n_blend, len(joint_pos), n_tail))
    return jp, vel, quats, idx


def pack_message(fields, topic=TOPIC):
    """fields: [(name, np.ndarray)] → [topic][1280B header][payload]"""
    hdr_fields = []
    payload = []
    for name, arr in fields:
        if arr.dtype.name == "float32":
            dt = "f32"
        elif arr.dtype.name == "float64":
            dt = "f64"
        elif arr.dtype.name == "int64":
            dt = "i64"
        elif arr.dtype.name == "int32":
            dt = "i32"
        elif arr.dtype.name in ("uint8", "bool"):
            arr = arr.astype("uint8")
            dt = "u8"
        else:
            arr = arr.astype("float32")
            dt = "f32"
        hdr_fields.append({"name": name, "dtype": dt, "shape": list(arr.shape)})
        payload.append(arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes())
    header = json.dumps({"v": 1, "endian": "le", "count": 1,
                         "fields": hdr_fields}, separators=(",", ":")).encode()
    if len(header) > HEADER_SIZE:
        raise ValueError("header too large")
    return topic + header.ljust(HEADER_SIZE, b"\x00") + b"".join(payload)


class Service:
    def __init__(self, a):
        import numpy as np
        self.np = np
        self.a = a
        jp, quat, fps, clip = load_clip(a.clip_dir, getattr(a, "ref29", "") or "")
        self.ref29 = os.path.basename(
            (getattr(a, "ref29", "") or "").strip()
            or os.path.join(a.clip_dir, "retarget", clip + "_ref29.csv"))
        self.speed = max(0.25, min(3.0, float(a.speed or 1.0)))
        self.audio_volume = max(0, min(100, int(getattr(a, "audio_volume", 60) or 60)))
        jp, _vel30, quat, _ = build_timeline(jp, quat, fps, a.lead_hold, a.blend,
                                             a.tail, self.speed)
        perm = np.array(MUJOCO_TO_ISAACLAB)
        jp = jp[:, perm]
        # deploy 播放游标按 50Hz 每 tick +1 帧，线格式必须是 current-rate。
        # speed 烘焙进时间线：t_in 按 speed 倍步进 → 慢放插帧、快放抽帧。
        wire_fps = 50.0
        n_out = max(2, int(round(len(jp) / fps * wire_fps / self.speed)))
        t_in = np.arange(len(jp)) / fps
        t_out = np.arange(n_out) / wire_fps * self.speed
        jp50 = np.empty((n_out, jp.shape[1]))
        for j in range(jp.shape[1]):
            jp50[:, j] = np.interp(t_out, t_in, jp[:, j])
        pos = np.clip(t_out * fps, 0.0, len(quat) - 1.0)
        i0 = pos.astype(int)
        i1 = np.minimum(i0 + 1, len(quat) - 1)
        s = (pos - i0)[:, None]
        q1 = quat[i1] * np.where((quat[i0] * quat[i1]).sum(1, keepdims=True) < 0, -1.0, 1.0)
        q = quat[i0] * (1.0 - s) + q1 * s
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
        # 尾部填充：播放钳制在 timesteps − 47（观测前瞻窗），补 60 帧站立保住收尾
        pad = 60
        stand = np.tile(np.array(DEFAULT_STAND)[perm], (pad, 1))
        self.jp = np.vstack([jp50, stand])
        self.quat = np.vstack([q, np.tile(yaw_only_quat_wxyz(q[-1]), (pad, 1))])
        self.vel = np.gradient(self.jp, axis=0) * wire_fps
        self.vel[-pad:] = 0.0
        self.idx = np.arange(len(self.jp), dtype=np.int64)
        print("[stream] 50Hz 重采样：%d 帧 + 尾垫 %d = %d 帧" %
              (n_out, pad, len(self.jp)))
        self.fps = wire_fps
        self.total = len(self.idx)
        self.clip = clip
        self.state = "idle"        # idle|armed|playing|paused|finished
        self.cursor = 0
        self.start_epoch = 0.0
        self.played_base = 0.0     # 累计已播秒数（不含暂停）
        self.resume_mono = 0.0     # 本段开始计时的 monotonic 时刻
        self.robot_connected = False
        self.subs = set()
        self.lock = threading.Lock()
        self.audio_lock = threading.Lock()

    # ---------- ZMQ ----------
    def zmq_loop(self):
        import zmq
        ctx = zmq.Context.instance()
        self.xpub = ctx.socket(zmq.XPUB)
        self.xpub.setsockopt(zmq.XPUB_VERBOSE, 1)
        self.xpub.bind("tcp://*:%d" % self.a.port)
        print("[stream] XPUB bound :%d (topic %r)" % (self.a.port, TOPIC.decode()))
        threading.Thread(target=self.cmd_loop, daemon=True).start()
        while True:                       # XPUB 必须持续 recv 处理订阅事件
            msg = self.xpub.recv()
            if not msg:
                continue
            sub = msg[0] == 1
            topic = msg[1:].decode("utf-8", "replace")
            with self.lock:
                if sub:
                    self.subs.add(topic)
                else:
                    self.subs.discard(topic)
                self.robot_connected = len(self.subs) > 0
            print("[stream] %s topic=%r subs=%s" %
                  ("SUBSCRIBE" if sub else "UNSUBSCRIBE", topic, sorted(self.subs)))

    def _handoff(self):
        """等到 start_epoch：单包预载全量时间线，随后 deploy 自行实时播完。"""
        while True:
            with self.lock:
                if self.state != "armed":
                    return
                ep = self.start_epoch
            now = time.time()
            if now >= ep:
                break
            time.sleep(min(0.05, ep - now))
        msg = pack_message([
            ("joint_pos", self.jp.astype("float32")),
            ("joint_vel", self.vel.astype("float32")),
            ("body_quat_w", self.quat.astype("float32")),
            ("frame_index", self.idx.astype("int64")),
            ("catch_up", self.np.array([0], dtype="uint8")),
        ])
        try:
            self.xpub.send(msg, flags=0)
            print("[stream] 预载发送：%d 帧 %d 字节" % (self.total, len(msg)))
        except Exception as e:
            print("[stream] preload send err: %s" % e)
        time.sleep(0.1)
        try:
            self._send_command(start=True, stop=False, planner=False, pause=False)
        except Exception as e:
            print("[stream] cmd err: %s" % e)
        with self.lock:
            if self.state != "armed":
                return
            self.state = "playing"
            self.played_base = 0.0
            self.resume_mono = time.monotonic()
        print("[stream] 播放开始：%d 帧 @ %.2f×（%.1fs）"
              % (self.total, self.speed, self.total / self.fps))
        dur = self.total / self.fps + 0.5
        while True:
            with self.lock:
                st = self.state
                played = self._played_locked()
            if st in ("idle", "armed", "finished"):
                return
            if st == "playing" and played >= dur:
                with self.lock:
                    if self.state == "playing":
                        self.state = "finished"
                        self.cursor = self.total
                print("[stream] 播放结束（预载 %d 帧）" % self.total)
                return
            time.sleep(0.1)

    # ---------- 机器人音频（.46 播放器拉取 /audio.pcm） ----------
    def _audio_source(self):
        j = os.path.join(self.a.clip_dir, "audio", "audio.json")
        if os.path.exists(j):
            try:
                f = json.load(open(j, "r", encoding="utf-8")).get("file") or ""
                p = os.path.join(self.a.clip_dir, f)
                if f and os.path.exists(p):
                    return p
            except Exception:
                pass
        import glob
        cands = sorted(glob.glob(os.path.join(self.a.clip_dir, "audio", "*.wav")))
        return cands[0] if cands else ""

    def _atempo_chain(self):
        s = self.speed
        parts = []
        while s > 2.0:
            parts.append("atempo=2.0")
            s /= 2.0
        while s < 0.5:
            parts.append("atempo=0.5")
            s /= 0.5
        if abs(s - 1.0) > 0.01:
            parts.append("atempo=%.4f" % s)
        return ",".join(parts)

    def audio_pcm(self):
        """16k mono s16 裸 PCM，速度已烘焙；按 (clip, speed) 缓存。"""
        src = self._audio_source()
        if not src:
            raise RuntimeError("片段没有音轨（audio/*.wav）")
        with self.audio_lock:
            safe = "".join(ch if ch.isalnum() or ch in "-_." else "_"
                           for ch in self.clip)
            out = os.path.join(AUDIO_CACHE, "%s_%.3f_v5.s16le" % (safe, self.speed))
            if os.path.exists(out) and os.path.getsize(out) > 0:
                return out
            os.makedirs(AUDIO_CACHE, exist_ok=True)
            import subprocess
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", src]
            # 采样率转换后限幅；G1 小扬声器放不出 <100Hz，保留低频只会造成机械失真（听感像电流声）
            chain = ",".join(x for x in (self._atempo_chain(), "highpass=f=100",
                                         "aresample=%d" % AUDIO_RATE,
                                         "alimiter=limit=0.8:level=disabled:latency=true") if x)
            cmd += ["-filter:a", chain]
            cmd += ["-ar", str(AUDIO_RATE), "-ac", "1", "-f", "s16le", out + ".tmp"]
            subprocess.run(cmd, check=True, timeout=120)
            os.replace(out + ".tmp", out)
            print("[stream] 机器人音频已转码：%s（%.1fs）"
                  % (out, os.path.getsize(out) / float(AUDIO_BYTES_PER_S)))
            return out

    def _played_locked(self):
        t = self.played_base
        if self.state == "playing" and self.resume_mono:
            t += time.monotonic() - self.resume_mono
        return t

    def _send_command(self, start, stop, planner, pause=False):
        msg = pack_message([
            ("start", self.np.array([1 if start else 0], dtype="uint8")),
            ("stop", self.np.array([1 if stop else 0], dtype="uint8")),
            ("planner", self.np.array([1 if planner else 0], dtype="uint8")),
            ("pause", self.np.array([1 if pause else 0], dtype="uint8")),
        ], topic=CMD_TOPIC)
        self.xpub.send(msg, flags=0)

    def cmd_loop(self):
        """保活：播放/暂停期间以 2Hz 发 command{start=1, planner=0, pause=?}
        进入并保持 STREAMED_MOTION 模式；stop 后发一次 stop 并保持 planner=0。"""
        while True:
            time.sleep(0.5)
            with self.lock:
                st = self.state
                connected = bool(self.subs)
            if not connected:
                continue
            try:
                if st in ("playing", "paused", "armed"):
                    self._send_command(start=True, stop=False, planner=False,
                                       pause=(st == "paused"))
                elif st == "idle" and getattr(self, "_need_stop", False):
                    self._send_command(start=False, stop=True, planner=False)
                    self._need_stop = False
                    print("[stream] 已发送 STOP")
            except Exception as e:
                print("[stream] cmd send err: %s" % e)

    # ---------- control ----------
    def play(self, start_in):
        with self.lock:
            if not self.robot_connected and not self.a.allow_unconnected:
                return {"error": "机器人尚未订阅（SUB 未连接）；确认 deploy 端已进入 ZMQ 模式"}
            if self.state in ("armed", "playing"):
                return {"error": "已在播放中（先 /stop）"}
            self.cursor = 0
            self.played_base = 0.0
            self.resume_mono = 0.0
            self.start_epoch = time.time() + max(0.0, start_in)
            self.state = "armed"
            print("[stream] PLAY start_in=%.1fs（预载模式，%.2f×）" % (start_in, self.speed))
        try:
            self._send_command(start=True, stop=False, planner=False, pause=False)
        except Exception as e:
            print("[stream] cmd err: %s" % e)
        threading.Thread(target=self._handoff, daemon=True).start()
        return {"ok": True, "start_epoch": self.start_epoch,
                "frame": 0, "total": self.total, "speed": self.speed,
                "mode": "preload"}

    def pause(self):
        with self.lock:
            if self.state == "armed":
                return {"error": "开演倒数中不能暂停（先等内容开始）", "state": self.state}
            if self.state != "playing":
                return {"error": "当前不可暂停（state=%s）" % self.state, "state": self.state}
            self.played_base = self._played_locked()
            self.resume_mono = 0.0
            self.cursor = min(self.total, int(self.played_base * self.fps))
            self.state = "paused"
            frame = self.cursor
            print("[stream] PAUSE @frame %d（deploy 保持当前帧）" % frame)
        try:
            self._send_command(start=True, stop=False, planner=False, pause=True)
        except Exception as e:
            print("[stream] pause cmd err: %s" % e)
        return {"ok": True, "state": self.state, "frame": frame, "total": self.total}

    def resume(self):
        with self.lock:
            if self.state != "paused":
                return {"error": "当前不在暂停（state=%s）" % self.state, "state": self.state}
            self.resume_mono = time.monotonic()
            self.state = "playing"
            frame = self.cursor
            print("[stream] RESUME @frame %d" % frame)
        try:
            self._send_command(start=True, stop=False, planner=False, pause=False)
        except Exception as e:
            print("[stream] resume cmd err: %s" % e)
        return {"ok": True, "state": self.state, "frame": frame, "total": self.total}

    def stop(self):
        with self.lock:
            self.state = "idle"
            self._need_stop = True
            self.cursor = 0
            self.played_base = 0.0
            self.resume_mono = 0.0
            self.start_epoch = 0.0
            return {"ok": True, "state": self.state}

    def status(self):
        with self.lock:
            now = time.time()
            start_in = max(0.0, self.start_epoch - now) if self.start_epoch else 0.0
            played = self._played_locked()
            if self.state in ("playing", "paused"):
                self.cursor = min(self.total, int(played * self.fps))
            return {"state": self.state, "frame": self.cursor, "total": self.total,
                    "fps": self.fps, "clip": self.clip, "ref29": self.ref29,
                    "speed": self.speed,
                    "lead_hold": self.a.lead_hold, "blend": self.a.blend,
                    "tail": self.a.tail,
                    "played": round(played, 3),
                    "robot_connected": self.robot_connected,
                    "subs": sorted(self.subs),
                    "start_in": round(start_in, 2),
                    "start_epoch": self.start_epoch,
                    "content_epoch": (self.start_epoch + self.a.lead_hold + self.a.blend)
                                     if self.start_epoch else 0.0,
                    "audio_rate": AUDIO_RATE,
                    "audio_volume": self.audio_volume,
                    "protocol": "v1 joint stream",
                    "mode": "preload",
                    "uptime": time.time() - self.t0}


def http_loop(svc):
    class H(BaseHTTPRequestHandler):
        def _j(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            from urllib.parse import urlparse, parse_qs
            u = urlparse(self.path)
            q = parse_qs(u.query)
            try:
                if u.path == "/status":
                    self._j(svc.status())
                elif u.path == "/play":
                    r = svc.play(float(q.get("start_in", ["3.0"])[0]))
                    self._j(r, 409 if "error" in r else 200)
                elif u.path == "/pause":
                    r = svc.pause()
                    self._j(r, 409 if "error" in r else 200)
                elif u.path == "/resume":
                    r = svc.resume()
                    self._j(r, 409 if "error" in r else 200)
                elif u.path == "/stop":
                    self._j(svc.stop())
                elif u.path == "/volume":
                    v = int(float(q.get("level", ["60"])[0]))
                    svc.audio_volume = max(0, min(100, v))
                    print("[stream] 机器人音量设为 %d" % svc.audio_volume)
                    self._j({"ok": True, "audio_volume": svc.audio_volume})
                elif u.path == "/audio.pcm":
                    p = svc.audio_pcm()
                    with open(p, "rb") as f:
                        data = f.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("X-Sample-Rate", str(AUDIO_RATE))
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self._j({"error": "unknown"}, 404)
            except Exception as e:
                self._j({"error": str(e)}, 500)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("0.0.0.0", svc.a.http_port), H)
    print("[stream] HTTP control :%d" % svc.a.http_port)
    srv.serve_forever()


def probe(port):
    import zmq
    ctx = zmq.Context.instance()
    s = ctx.socket(zmq.SUB)
    s.setsockopt_string(zmq.SUBSCRIBE, "pose")
    s.connect("tcp://127.0.0.1:%d" % port)
    print("[probe] SUB connected, waiting for 'pose' messages...")
    poller = zmq.Poller()
    poller.register(s, zmq.POLLIN)
    got = 0
    while True:
        if poller.poll(20000) == []:
            print("[probe] timeout: no message in 20s")
            return 1
        msg = s.recv()
        if msg[:4] != TOPIC:
            print("[probe] bad topic prefix:", msg[:8])
            return 1
        hdr = json.loads(msg[4:4 + HEADER_SIZE].rstrip(b"\x00").decode())
        body = msg[4 + HEADER_SIZE:]
        off = 0
        print("[probe] v=%s frames=%s fields:" % (hdr.get("v"), hdr.get("count")))
        for f in hdr["fields"]:
            n = 1
            for d in f["shape"]:
                n *= d
            sz = struct.calcsize("<" + DTYPE[f["dtype"]]) * n
            print("   %-14s %-4s %-10s %d bytes" % (f["name"], f["dtype"],
                                                    str(f["shape"]), sz))
            off += sz
        print("   payload=%d bytes (expect %d) %s" %
              (len(body), off, "OK" if len(body) == off else "MISMATCH"))
        got += 1
        if got >= 3:
            return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-dir", default="")
    ap.add_argument("--ref29", default="",
                    help="覆盖参考动作 CSV（编辑页保存的版本），缺省取 retarget/<clip>_ref29.csv")
    ap.add_argument("--port", type=int, default=5556)
    ap.add_argument("--http-port", type=int, default=8781)
    ap.add_argument("--lead-hold", type=float, default=1.0, help="开头站立保持秒数")
    ap.add_argument("--blend", type=float, default=0.6, help="站立→第0帧过渡秒数")
    ap.add_argument("--tail", type=float, default=1.0, help="收尾回站立秒数")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="舞蹈播放倍速（烘焙进 50Hz 时间线，0.25–3）")
    ap.add_argument("--audio-volume", type=int, default=60,
                    help="机器人扬声器音量 0–100（播放器轮询实时设置）")
    ap.add_argument("--allow-unconnected", action="store_true",
                    help="允许无订阅者时播放（本地自测用）")
    ap.add_argument("--probe", action="store_true", help="订阅端自检模式")
    a = ap.parse_args()

    if a.probe:
        return probe(a.port)
    if not a.clip_dir:
        raise SystemExit("需要 --clip-dir（或 --probe）")
    svc = Service(a)
    svc.t0 = time.time()
    threading.Thread(target=http_loop, args=(svc,), daemon=True).start()
    svc.zmq_loop()


if __name__ == "__main__":
    sys.exit(main() or 0)
