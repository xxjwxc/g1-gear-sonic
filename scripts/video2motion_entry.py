#!/usr/bin/env python3
"""单目视频 → SMPL 动作 + 29 维参考动作（在 3090 训练机上执行）。

首选封装官方 gear_sonic 的 webcam_stream.py（headless）：
    {python} {official_dir}/webcam_stream.py --source {video} --stream-sonic
             --output {out} --fps {fps} --headless
备选 gem-infer motion-video：
    gem-infer motion-video --input {video} --output {out}/motion.pt
    .pt 里的 pred_soma_params_global 与官方 soma_pt_to_sonic_v3.py 期望的
    body_params_global 不一致 → 本脚本做键名适配后再调用官方转换器
    （转换器缺失则明确失败，不伪造产物）。

产物（写进片段目录，30 Hz 单一时钟）：
  motion/<clip>_smpl.npz      smpl_joints[F,24,3] + smpl_pose[F,21,3]（v3 部署输入）
  retarget/<clip>_ref29.csv   29/36 列（3D 骨架/对比/仿真回放口径，永不喂 v3、不进 PD）
  motion/<clip>_smpl.json     工具/帧数/校验摘要（排查用）
  timebase.json               回填 fps=30 与 n_frames（保留音轨等其它字段）

硬校验（诚实口径，不通过就失败）：
  * 提取器输出的 SMPL 帧数 == 视频帧数；有 frame_index 数组时逐帧核对，
    丢帧报第一个缺失帧号后再退出
  * ref29 行数 == SMPL 帧数 == timebase.n_frames
  * 数值有限；|dof| > 3.2 rad 只 WARN（与薄桥 RefGate 同口径）

用法：
  python scripts/video2motion_entry.py --video capture/a.mp4 --clip-dir <片段目录>
  python scripts/video2motion_entry.py --clip-dir <片段目录>          # 自动找 capture 视频
  python scripts/video2motion_entry.py --clip-dir <片段目录> --check  # 只体检产物
  python scripts/video2motion_entry.py --selftest                     # 归一化/校验自测

退出码：0 通过；2 参数/工具缺失；3 数据校验失败；4 视频探测失败；5 提取执行失败。
"""
import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataio  # noqa: E402

FPS_OUT = 30.0
MAX_SECONDS_DEFAULT = 60.0
DOF_LIMIT = 3.2
# 与 sonic_stream_pub.DEFAULT_STAND / motion_edit.REST 保持一致。
DEFAULT_STAND_DOF = [
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
    0.0, 0.0, 0.0,
    0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
    0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
]
PERSON_STAND_BLEND_FRAMES = 30  # 30Hz 下 1 秒
VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".ts")
OFFICIAL_NAMES = ("webcam_stream.py",)
CONVERT_NAMES = ("soma_pt_to_sonic_v3.py",)

DEFAULT_OFFICIAL_CMD = ("{python} {official_dir}/webcam_stream.py --source {video}"
                        " --stream-sonic --output {out} --fps {fps} --headless")
DEFAULT_GEM_CMD = "gem-infer motion-video --input {video} --output {pt}"
DEFAULT_CONVERT_CMD = ("{python} {official_dir}/soma_pt_to_sonic_v3.py"
                       " --input {npz} --output {out}")
GEMX_NAMES = ("gemx_extract.py",)
GEMX_PYTHON_DEFAULT = "/root/xxj/gemx-venv/bin/python"
DEFAULT_GEMX_CMD = ("{gemx_py} {gemx_tool} --video {video} --out {out} --fps {fps}"
                    " --gemx-root {gemx_root} --gear-sonic-root {gear_sonic_root}")
GVHMR_NAMES = ("gvhmr_extract.py",)
GVHMR_PYTHON_DEFAULT = "/root/xxj/gvhmr-venv/bin/python"
DEFAULT_GVHMR_CMD = ("{gvhmr_py} {gvhmr_tool} --video {video} --params {gvhmr_params}"
                     " --gvhmr-root {gvhmr_root}")
DEFAULT_PERSON_DETECT_CMD = ("{gvhmr_py} {gvhmr_tool} --video {video}"
                             " --params {person_mask} --detect-only"
                             " --source-fps {source_fps}")
DEFAULT_GVHMR_SOMA_CMD = ("{gemx_py} {gemx_tool} --video {video} --out {out} --fps {fps}"
                          " --gemx-root {gemx_root} --gear-sonic-root {gear_sonic_root}"
                          " --gvhmr-root {gvhmr_root} --gvhmr-params {gvhmr_params}")


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            v = json.load(f)
        return v if isinstance(v, dict) else {}
    except Exception:
        return {}


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _rel(path, base):
    return os.path.relpath(path, base).replace(os.sep, "/")


def pick_video(clip_dir):
    cap = os.path.join(clip_dir, "capture")
    if not os.path.isdir(cap):
        return None
    vids = [os.path.join(cap, n) for n in sorted(os.listdir(cap))
            if n.lower().endswith(VIDEO_EXTS)]
    return vids[0] if vids else None


def _stream(cmd, timeout, tag="tool"):
    """执行外部命令并逐行转发日志；超时杀进程组。返回 (rc, tail)。"""
    print("[%s] $ %s" % (tag, cmd))
    try:
        proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace",
                                bufsize=1, start_new_session=True)
    except Exception as e:
        print("[%s] 启动失败：%s" % (tag, e))
        return 127, str(e)
    tail = []
    try:
        for line in proc.stdout:
            line = line.rstrip("\r\n")
            tail.append(line)
            del tail[:-40]
            print("[%s] %s" % (tag, line))
        rc = proc.wait(timeout=max(10, int(timeout)))
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, 15)
        except Exception:
            proc.kill()
        rc = 124
        print("[%s] 超时（%ss）已终止" % (tag, timeout))
    return rc, "\n".join(tail)


# --------------------------------------------------------------------------- #
# 视频探测
# --------------------------------------------------------------------------- #
def probe_video(video, ffprobe="ffprobe"):
    if not os.path.isfile(video):
        raise RuntimeError("视频不存在：%s" % video)
    cmd = [ffprobe, "-v", "error", "-print_format", "json",
           "-show_streams", "-show_format", video]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except FileNotFoundError:
        raise RuntimeError("找不到 ffprobe：请安装 ffmpeg（apt install ffmpeg）")
    if out.returncode != 0:
        raise RuntimeError("ffprobe 读取失败：%s" % (out.stderr.strip()[:300] or "未知错误"))
    info = json.loads(out.stdout or "{}")
    v = None
    for s in info.get("streams") or []:
        if s.get("codec_type") == "video":
            v = s
            break
    if not v:
        raise RuntimeError("文件里没有视频流：%s" % video)

    def rate(x):
        try:
            a, b = str(x or "0/1").split("/")
            return float(a) / float(b) if float(b) else 0.0
        except Exception:
            return 0.0

    fps = rate(v.get("avg_frame_rate")) or rate(v.get("r_frame_rate")) or 30.0
    dur = float(v.get("duration") or (info.get("format") or {}).get("duration") or 0.0)
    nb = int(v.get("nb_frames") or 0)
    frames = nb or int(round(dur * fps))
    return {"fps": round(fps, 6), "frames": frames, "duration_s": round(dur, 6),
            "width": int(v.get("width") or 0), "height": int(v.get("height") or 0),
            "nb_frames_reported": bool(nb)}


# --------------------------------------------------------------------------- #
# 官方工具定位与执行
# --------------------------------------------------------------------------- #
def find_tool(explicit, names):
    """在显式目录 / 环境变量 / 常见部署路径里找工具脚本，返回 (path, roots_tried)。"""
    roots = []
    if explicit:
        roots.append(explicit)
    env = os.environ.get("GEAR_SONIC_OFFICIAL_DIR") or os.environ.get("GEAR_SONIC_OFFICIAL")
    if env:
        roots.append(env)
    home = os.path.expanduser("~")
    roots += [os.path.join(home, "gear_sonic"), os.path.join(home, "gear-sonic-official"),
              os.path.join(home, "xxj", "gear_sonic"), "/root/xxj/gear_sonic",
              "/root/gear_sonic", "/opt/gear_sonic", "/opt/gear-sonic",
              "/srv/gear_sonic"]
    tried = []
    for root in roots:
        root = os.path.abspath(os.path.expanduser(root))
        if not os.path.isdir(root):
            tried.append(root + "（不存在）")
            continue
        tried.append(root)
        for name in names:
            p = os.path.join(root, name)
            if os.path.isfile(p):
                return p, tried
        # 允许 root 是仓库父目录：向下两层找
        for dirpath, dirnames, filenames in os.walk(root):
            depth = dirpath[len(root):].count(os.sep)
            if depth >= 2:
                dirnames[:] = []
                continue
            dirnames[:] = [d for d in dirnames
                           if not d.startswith(".") and d not in
                           ("node_modules", "__pycache__", ".git")]
            for name in names:
                if name in filenames:
                    return os.path.join(dirpath, name), tried
    return "", tried


# --------------------------------------------------------------------------- #
# npz 写入 / 读取（不依赖 numpy，和 dataio.load_npz 同格式）
# --------------------------------------------------------------------------- #
def _npy_bytes(shape, values):
    shape_txt = ", ".join(str(int(s)) for s in shape)
    if len(shape) == 1:
        shape_txt += ","
    header = ("{'descr': '<f4', 'fortran_order': False, 'shape': (%s), }"
              % shape_txt)
    pad = (64 - (10 + len(header) + 1) % 64) % 64
    header = header + " " * pad + "\n"
    flat = [float(x) for x in values]
    return (b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header))
            + header.encode("latin1") + struct.pack("<%df" % len(flat), *flat))


def write_npz(path, arrays):
    """arrays: {name: (shape, flat_values)}，float32 C 序。"""
    tmp = path + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name, (shape, values) in arrays.items():
            z.writestr(name + ".npy", _npy_bytes(shape, values))
    os.replace(tmp, path)


def _flat(nested):
    out = []
    for x in nested:
        if isinstance(x, list):
            out.extend(_flat(x))
        else:
            out.append(x)
    return out


def load_npz(path):
    d = dataio.load_npz(path)
    shapes = d.get("_shape") or {}
    return d, shapes


def _as_frames(arr, shape, what):
    if len(shape) != 3:
        raise RuntimeError("%s 形状应为 [F, J, 3]，实际 %s" % (what, shape))
    return len(arr), shape[1], shape[2]


def load_smpl_npz(path):
    """读 SMPL：优先 smpl_joints/smpl_pose，容忍 joints/pose 命名。"""
    d, shapes = load_npz(path)
    pairs = (("smpl_joints", "smpl_pose"), ("joints", "pose"),
             ("smpl_joints_24", "smpl_pose_21"), ("joint_positions", "pose_aa"))
    for jk, pk in pairs:
        if jk in d and pk in d:
            jn, jj, _ = _as_frames(d[jk], shapes.get(jk) or [], jk)
            pn, pj, _ = _as_frames(d[pk], shapes.get(pk) or [], pk)
            fps = float(d["fps"][0]) if isinstance(d.get("fps"), list) and d["fps"] else 0.0
            idx = d.get("frame_index")
            frame_index = _flat(idx) if isinstance(idx, list) else None
            if jn != pn:
                raise RuntimeError("%s/%s 帧数不一致：%d vs %d" % (jk, pk, jn, pn))
            if jj != 24 or pj != 21:
                raise RuntimeError("关节维度不符合 v3 口径：%s=[F,%d,3] %s=[F,%d,3]"
                                   "（期望 24 / 21）" % (jk, jj, pk, pj))
            return {"joints": d[jk], "pose": d[pk], "frames": jn,
                    "fps": fps, "frame_index": frame_index}
    raise RuntimeError("SMPL npz 缺少关节键：需要 smpl_joints[F,24,3]+smpl_pose[F,21,3]"
                       "（现有键：%s）" % ", ".join(k for k in d if not k.startswith("_")))


def load_actions_npz(path):
    d, shapes = load_npz(path)
    for k in ("actions", "action", "joint_pos", "g1_joint_pos", "dof_pos", "q"):
        if k in d:
            sh = shapes.get(k) or []
            if len(sh) == 2 and sh[1] == 29:
                fps = float(d["fps"][0]) if isinstance(d.get("fps"), list) and d["fps"] else 0.0
                idx = d.get("frame_index")
                frame_index = _flat(idx) if isinstance(idx, list) else None
                out = {"dof": d[k], "frames": sh[0], "fps": fps,
                       "frame_index": frame_index, "key": k,
                       "root_pos": None, "root_quat": None}
                rsh = shapes.get("root") or []
                root = d.get("root")
                if len(rsh) == 2 and rsh[1] == 7 and isinstance(root, list) \
                        and len(root) == sh[0]:
                    # root 行 = 根 pos(3) + 根 quat xyzw(4)
                    out["root_pos"] = [[float(v) for v in r[:3]] for r in root]
                    out["root_quat"] = [[float(v) for v in r[3:7]] for r in root]
                return out
    raise RuntimeError("输出里没有 29 维动作数组（找过 actions/action/joint_pos/…，"
                       "现有键：%s）" % ", ".join(k for k in d if not k.startswith("_")))


def load_csv_rows(path):
    rows = []
    bad = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.replace(";", ",").split(",")
            if len(parts) < 29:
                bad += 1
                continue
            try:
                rows.append([float(v) for v in parts])
            except ValueError:
                bad += 1
    return rows, bad


# --------------------------------------------------------------------------- #
# 收集工具产物
# --------------------------------------------------------------------------- #
def collect_products(outdir, video_frames, video_fps):
    """在工具输出目录里找 SMPL 与 29 维动作；返回 raw 字典。"""
    smpl = None
    actions = None
    npzs = []
    csvs = []
    for dirpath, dirnames, filenames in os.walk(outdir):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for fn in sorted(filenames):
            p = os.path.join(dirpath, fn)
            if fn.lower().endswith(".npz"):
                npzs.append(p)
            elif fn.lower().endswith(".csv"):
                csvs.append(p)
    smpl_try = []
    act_try = []
    for p in npzs:
        try:
            smpl_try.append((p, load_smpl_npz(p)))
        except Exception:
            pass
        try:
            act_try.append((p, load_actions_npz(p)))
        except Exception:
            pass
    if not smpl_try:
        raise RuntimeError("工具输出目录里没有可用 SMPL npz（%s）：需要 "
                           "smpl_joints[F,24,3]+smpl_pose[F,21,3]" % outdir)
    # 选帧数与视频最接近的那份（同目录可能有中间产物）
    smpl_try.sort(key=lambda kv: abs(kv[1]["frames"] - video_frames))
    smpl = smpl_try[0][1]
    smpl["source"] = smpl_try[0][0]

    if act_try:
        act_try.sort(key=lambda kv: abs(kv[1]["frames"] - video_frames))
        actions = act_try[0][1]
        actions["source"] = act_try[0][0]
    else:
        best = None
        for p in csvs:
            try:
                rows, bad = load_csv_rows(p)
            except Exception:
                continue
            if len(rows) < 2:
                continue
            score = abs(len(rows) - video_frames) + (bad * 0.01)
            if best is None or score < best[0]:
                best = (score, p, rows)
        if best:
            _, p, rows = best
            has_root = len(rows[0]) >= 36
            actions = {"dof": [r[7:36] if has_root else r[:29] for r in rows],
                       "root_pos": [r[0:3] for r in rows] if has_root else None,
                       "root_quat": [r[3:7] for r in rows] if has_root else None,
                       "frames": len(rows),
                       "fps": 0.0, "frame_index": None, "source": p}
    if not actions:
        raise RuntimeError("工具输出里没有 29 维参考动作（%d 个 npz、%d 个 csv 都没命中）"
                           % (len(npzs), len(csvs)))
    return smpl, actions


# --------------------------------------------------------------------------- #
# 重采样（线性；四元数走最近路径 nlerp）
# --------------------------------------------------------------------------- #
def _lerp(a, b, t):
    return a + (b - a) * t


def _nlerp_q(a, b, t):
    d = sum(x * y for x, y in zip(a, b))
    if d < 0:
        b = [-x for x in b]
    q = [_lerp(x, y, t) for x, y in zip(a, b)]
    n = math.sqrt(sum(x * x for x in q)) or 1.0
    return [x / n for x in q]


def _root_yaw_only_xyzw(q):
    """去掉根姿态的 roll/pitch，只保留世界坐标系下的 yaw。"""
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-8:
        return [0.0, 0.0, 0.0, 1.0]
    x, y, z, w = x / n, y / n, z / n, w / n
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return [0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)]


def _resample_frames(n, fps_in, fps_out, fn):
    """fn(i0, i1, t) -> 新帧。覆盖 [0, (n-1)/fps_in] 的时长。"""
    dur = (n - 1) / fps_in
    m = max(2, int(round(dur * fps_out)) + 1)
    out = []
    for j in range(m):
        x = (j / fps_out) * fps_in
        i0 = min(int(math.floor(x)), n - 1)
        i1 = min(i0 + 1, n - 1)
        out.append(fn(i0, i1, x - i0))
    return out, m


def resample_smpl(smpl, fps_out):
    joints = smpl["joints"]
    pose = smpl["pose"]
    fps_in = smpl["fps"] or 0.0
    if fps_in <= 0:
        raise RuntimeError("SMPL npz 没有 fps 字段，无法确定重采样时钟")
    if abs(fps_in - fps_out) < 1e-9:
        return smpl
    nj, m = _resample_frames(len(joints), fps_in, fps_out,
                             lambda a, b, t: [[_lerp(p, q, t) for p, q in zip(x, y)]
                                              for x, y in zip(joints[a], joints[b])])
    np_, _ = _resample_frames(len(pose), fps_in, fps_out,
                              lambda a, b, t: [[_lerp(p, q, t) for p, q in zip(x, y)]
                                               for x, y in zip(pose[a], pose[b])])
    return {"joints": nj, "pose": np_, "frames": m, "fps": fps_out,
            "frame_index": None, "source": smpl.get("source")}


def resample_actions(act, fps_in, fps_out):
    if fps_in <= 0:
        raise RuntimeError("29 维动作没有 fps 字段：工具需输出 fps 或由脚本按视频帧率推断")
    if abs(fps_in - fps_out) < 1e-9:
        return act
    dof, m = _resample_frames(len(act["dof"]), fps_in, fps_out,
                              lambda a, b, t: [_lerp(p, q, t)
                                               for p, q in zip(act["dof"][a], act["dof"][b])])
    rp = rq = None
    if act.get("root_pos"):
        rp, _ = _resample_frames(len(act["root_pos"]), fps_in, fps_out,
                                 lambda a, b, t: [_lerp(p, q, t) for p, q in
                                                  zip(act["root_pos"][a], act["root_pos"][b])])
        rq, _ = _resample_frames(len(act["root_quat"]), fps_in, fps_out,
                                 lambda a, b, t: _nlerp_q(act["root_quat"][a],
                                                          act["root_quat"][b], t))
    return {"dof": dof, "root_pos": rp, "root_quat": rq, "frames": m,
            "fps": fps_out, "frame_index": None, "source": act.get("source")}


# --------------------------------------------------------------------------- #
# 校验
# --------------------------------------------------------------------------- #
def check_frame_index(name, idx, n_expect):
    """frame_index 必须正好是 arange(F)；返回错误串或 ""。"""
    if not idx:
        return ""
    if len(idx) != n_expect:
        return "%s.frame_index 长度 %d != %d" % (name, len(idx), n_expect)
    for i, v in enumerate(idx):
        try:
            iv = int(v)
        except (TypeError, ValueError):
            return "%s.frame_index 第 %d 项不是整数：%r" % (name, i, v)
        if iv != i:
            return "%s.frame_index 第 %d 帧应为 %d，实际 %d（丢帧起点）" % (name, i, i, iv)
    return ""


def finite_stats(frames_nested, what):
    """返回 (坏值数, 极值)。坏值（NaN/Inf）> 0 即失败。"""
    bad = 0
    peak = 0.0
    for row in frames_nested:
        for v in row:
            xs = v if isinstance(v, list) else [v]
            for x in xs:
                x = float(x)
                if not math.isfinite(x):
                    bad += 1
                else:
                    peak = max(peak, abs(x))
    return bad, peak


def write_smpl_npz(path, smpl, meta):
    frames = smpl["frames"]
    flat_j = _flat(smpl["joints"])
    flat_p = _flat(smpl["pose"])
    arrays = {"smpl_joints": ((frames, 24, 3), flat_j),
              "smpl_pose": ((frames, 21, 3), flat_p),
              "fps": ((1,), [smpl["fps"]]),
              "frame_index": ((frames,), list(range(frames)))}
    write_npz(path, arrays)
    _write_json(path[:-4] + ".json", meta)


def write_ref29_csv(path, act):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write("# ref29 %g Hz %d frames | source=%s\n"
                % (act["fps"], act["frames"], os.path.basename(act.get("source") or "?")))
        for i in range(act["frames"]):
            vals = []
            if act.get("root_pos") and act.get("root_quat"):
                vals += ["%.6f" % v for v in act["root_pos"][i]]
                vals += ["%.6f" % v for v in act["root_quat"][i]]
            vals += ["%.6f" % v for v in act["dof"][i]]
            f.write(",".join(vals) + "\n")
    os.replace(path + ".tmp", path)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def update_timebase(clip_dir, fps, n_frames, video_info):
    tb_path = os.path.join(clip_dir, "timebase.json")
    tb = _read_json(tb_path)
    tb["fps"] = round(float(fps), 6)
    tb["n_frames"] = int(n_frames)
    if not tb.get("duration_s"):
        tb["duration_s"] = round(n_frames / fps, 6)
    tb.setdefault("offset_s", 0.0)
    tb["video2motion_fps"] = round(float(fps), 6)   # 与 audio_extract 的 video_* 区分
    _write_json(tb_path, tb)
    return tb


def load_person_mask(path):
    """只读取很小的 mask/fps，避免把同文件里的海量顶点也展开成 Python list。"""
    if not path or not os.path.isfile(path):
        return None
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        if "person_valid.npy" not in names:
            return None
        with z.open("person_valid.npy") as f:
            _, values = dataio._read_npy(f)
        valid = [int(v) != 0 for v in values]
        if not valid:
            return None
        fps = 30.0
        if "fps.npy" in names:
            with z.open("fps.npy") as f:
                _, fps_values = dataio._read_npy(f)
            if fps_values:
                fps = float(fps_values[0])
    return valid, fps


def resample_person_valid(valid, fps_in, n_out):
    """输出帧区间只要碰到无人源帧就判为无效，避免向 hallucinated 姿态插值。"""
    n = len(valid)
    out = []
    for j in range(n_out):
        x = (j / FPS_OUT) * fps_in
        i0 = min(int(math.floor(x)), n - 1)
        i1 = min(i0 + 1, n - 1)
        t = x - i0
        if t <= 1e-9 or i1 == i0:
            ok = valid[i0]
        else:
            ok = valid[i0] and valid[i1]
        out.append(bool(ok))
    return out


def apply_person_hold(smpl, act, valid, stand_blend_frames=PERSON_STAND_BLEND_FRAMES):
    """开头保持默认站姿，中间丢失保持上一有效帧，结尾平滑回默认站姿。

    根位置和 SMPL 在无人区间保持稳定；29 个机器人 DoF 仅在尾部过渡到
    DEFAULT_STAND_DOF，同时根姿态平滑去掉 roll/pitch、保留 yaw，到位后持续
    直立站立。中间丢失仍严格复制上一有效帧。
    """
    n = act["frames"]
    if len(valid) != n or smpl["frames"] != n:
        raise RuntimeError("人体有效标记帧数 %d 与输出帧数 %d 不一致" % (len(valid), n))
    first_valid = next((i for i, ok in enumerate(valid) if ok), -1)
    final_valid = next((i for i in range(n - 1, -1, -1) if valid[i]), -1)
    if first_valid < 0:
        raise RuntimeError("整段视频均未检测到有效人体，拒绝生成机器人动作")
    if stand_blend_frames < 2:
        raise ValueError("stand_blend_frames 必须至少为 2")

    has_root = bool(act.get("root_pos")) and bool(act.get("root_quat"))
    last_dof = act["dof"][first_valid]
    last_rp = act["root_pos"][first_valid] if has_root else None
    last_rq = act["root_quat"][first_valid] if has_root else None
    last_joints = smpl["joints"][first_valid]
    last_pose = smpl["pose"][first_valid]
    first_stand_rq = (_root_yaw_only_xyzw(act["root_quat"][first_valid])
                      if has_root else None)
    final_stand_rq = (_root_yaw_only_xyzw(act["root_quat"][final_valid])
                      if has_root else None)
    held = leading = middle = tail = 0

    for i in range(n):
        if valid[i]:
            last_dof = act["dof"][i]
            if has_root:
                last_rp = act["root_pos"][i]
                last_rq = act["root_quat"][i]
            last_joints = smpl["joints"][i]
            last_pose = smpl["pose"][i]
            continue

        held += 1
        root_q = last_rq
        if i < first_valid:
            # 人尚未出现：使用部署默认站姿和直立根朝向，而不是提前模仿首帧。
            act["dof"][i] = list(DEFAULT_STAND_DOF)
            root_q = first_stand_rq
            leading += 1
        elif i > final_valid:
            # 尾部连续无人：从最后有效姿态用 smoothstep 用 1 秒回站，随后保持。
            u = min(1.0, float(i - final_valid) / stand_blend_frames)
            s = u * u * (3.0 - 2.0 * u)
            act["dof"][i] = [(1.0 - s) * a + s * b
                             for a, b in zip(last_dof, DEFAULT_STAND_DOF)]
            if has_root:
                root_q = _nlerp_q(last_rq, final_stand_rq, s)
            tail += 1
        else:
            # 后面还有有效帧，说明只是中间短暂丢失：严格保持当前有效姿态。
            act["dof"][i] = list(last_dof)
            middle += 1

        if has_root:
            act["root_pos"][i] = list(last_rp)
            act["root_quat"][i] = list(root_q)
        smpl["joints"][i] = [list(p) for p in last_joints]
        smpl["pose"][i] = [list(p) for p in last_pose]

    return {"held_frames": held, "first_valid_frame": first_valid,
            "last_valid_frame": final_valid, "leading_stand_frames": leading,
            "middle_hold_frames": middle, "tail_stand_frames": tail,
            "stand_blend_frames": stand_blend_frames}


def normalize_and_write(clip_dir, smpl_raw, act_raw, video_info, tool_note, person=None):
    """重采样到 30 Hz、硬校验、写三份产物。返回摘要 dict。"""
    clip = os.path.basename(clip_dir.rstrip("/"))
    v_frames = video_info["frames"]
    v_fps = video_info["fps"]

    # --- 硬校验 1：SMPL 覆盖与视频同一时间区间
    # 提取器与视频同帧率时必须逐帧对齐（丢帧即失败）；提取器用自己的时钟
    # （如 GEM-X motion 固定 30Hz）时，按时长容差接受，后续统一重采样。
    n_smpl = smpl_raw["frames"]
    if n_smpl != v_frames:
        fps_s = float(smpl_raw.get("fps") or 0.0)
        # 只有帧率几乎相同才算同一时钟；29.999 vs 30.000 这类差异走时长容差，
        # 否则会因归一化多出的 ±1 帧把整段提取判死
        same_clock = fps_s > 0 and abs(fps_s - v_fps) <= 1e-4
        dur_v = (v_frames - 1) / v_fps if v_fps > 0 else 0.0
        dur_s = (n_smpl - 1) / fps_s if fps_s > 0 else -1.0
        if same_clock or abs(dur_s - dur_v) > 0.2:
            extra = check_frame_index("smpl", smpl_raw.get("frame_index"), n_smpl)
            if n_smpl < v_frames:
                miss = v_frames - n_smpl
                msg = ("SMPL 帧数 %d < 视频帧数 %d：从第 %d 帧起缺失 %d 帧"
                       % (n_smpl, v_frames, n_smpl, miss))
            else:
                msg = ("SMPL 帧数 %d > 视频帧数 %d：多出 %d 帧"
                       % (n_smpl, v_frames, n_smpl - v_frames))
            if fps_s > 0:
                msg += "（SMPL %.3f Hz 时长 %.3fs vs 视频 %.3fs）" % (fps_s, dur_s, dur_v)
            if extra:
                msg += "；" + extra
            raise RuntimeError(msg)
        print("[check] WARN 提取器原生时钟 %.3f Hz、%d 帧；视频 %.3f Hz、%d 帧；"
              "时长差 %.3fs（≤0.2s）按同一区间接受，稍后重采样到 %.0f Hz"
              % (fps_s, n_smpl, v_fps, v_frames, abs(dur_s - dur_v), FPS_OUT))
    err = check_frame_index("smpl", smpl_raw.get("frame_index"), n_smpl)
    if err:
        raise RuntimeError(err)

    bad, peak = finite_stats(smpl_raw["joints"], "smpl_joints")
    if bad:
        raise RuntimeError("smpl_joints 含 %d 个 NaN/Inf" % bad)
    if peak > 50.0:
        raise RuntimeError("smpl_joints 量纲异常（极值 %.1f，预期米制 < 5）" % peak)

    # --- ref29 帧数：工具若给出与视频同帧数的动作，直接对齐；否则按时长重采样
    fps_in_smpl = smpl_raw["fps"] or v_fps
    act_fps = act_raw.get("fps") or 0.0
    if act_fps <= 0:
        # 没有显式 fps：帧数与视频一致就按视频帧率，否则按 SMPL 时钟推断
        if act_raw["frames"] == v_frames:
            act_fps = v_fps
        else:
            act_fps = fps_in_smpl * (act_raw["frames"] - 1) / max(1, (n_smpl - 1))
            print("[check] WARN 动作无 fps 字段，按帧比推断 %.3f Hz" % act_fps)
    err = check_frame_index("actions", act_raw.get("frame_index"), act_raw["frames"])
    if err:
        raise RuntimeError(err)

    bad, peak = finite_stats(act_raw["dof"], "actions")
    if bad:
        raise RuntimeError("29 维动作含 %d 个 NaN/Inf" % bad)
    over = sum(1 for row in act_raw["dof"] for v in row if abs(v) > DOF_LIMIT)
    if over:
        print("[check] WARN %d 个关节值 |q| > %.1f rad（薄桥 RefGate 会截断，检查提取质量）"
              % (over, DOF_LIMIT))

    smpl = resample_smpl(smpl_raw, FPS_OUT)
    act = resample_actions(act_raw, act_fps, FPS_OUT)
    if smpl["frames"] != act["frames"]:
        raise RuntimeError("重采样后帧数仍不一致：SMPL %d vs ref29 %d"
                           % (smpl["frames"], act["frames"]))
    n_out = smpl["frames"]
    person_meta = {}
    if person is not None:
        valid_src, person_fps = person
        valid_out = resample_person_valid(valid_src, person_fps, n_out)
        hold = apply_person_hold(smpl, act, valid_out)
        person_meta = {
            "person_hold_frames": hold["held_frames"],
            "person_first_valid_frame": hold["first_valid_frame"],
            "person_last_valid_frame": hold["last_valid_frame"],
            "person_leading_stand_frames": hold["leading_stand_frames"],
            "person_middle_hold_frames": hold["middle_hold_frames"],
            "person_tail_stand_frames": hold["tail_stand_frames"],
            "person_stand_blend_frames": hold["stand_blend_frames"],
        }
        if hold["held_frames"]:
            print("[person] 无人帧：开头站姿 %d，中间保持 %d，结尾回站 %d；"
                  "最后有效帧 %d，回站过渡 %d 帧"
                  % (hold["leading_stand_frames"], hold["middle_hold_frames"],
                     hold["tail_stand_frames"], hold["last_valid_frame"],
                     hold["stand_blend_frames"]))
        else:
            print("[person] 全部 %d 帧检测到有效人体；播放收尾仍会回默认站姿" % n_out)

    # --- 写产物
    mdir = os.path.join(clip_dir, "motion")
    rdir = os.path.join(clip_dir, "retarget")
    os.makedirs(mdir, exist_ok=True)
    os.makedirs(rdir, exist_ok=True)
    smpl_path = os.path.join(mdir, clip + "_smpl.npz")
    csv_path = os.path.join(rdir, clip + "_ref29.csv")
    meta = {"tool": tool_note, "video_frames": v_frames, "video_fps": v_fps,
            "native_smpl_fps": fps_in_smpl, "native_actions_fps": act_fps,
            "frames_out": n_out, "fps_out": FPS_OUT,
            "source_smpl": os.path.basename(smpl_raw.get("source") or ""),
            "source_actions": os.path.basename(act_raw.get("source") or ""),
            "dof_limit_warns": over}
    meta.update(person_meta)
    write_smpl_npz(smpl_path, smpl, meta)
    write_ref29_csv(csv_path, act)
    tb = update_timebase(clip_dir, FPS_OUT, n_out, video_info)
    return {"frames_out": n_out, "fps": FPS_OUT, "smpl": smpl_path, "ref29": csv_path,
            "timebase": tb, "meta": meta}


def run(args):
    clip_dir = os.path.abspath(args.clip_dir)
    if not os.path.isdir(clip_dir):
        print("[video2motion] FAIL 片段目录不存在：%s" % clip_dir)
        return 2
    video = os.path.abspath(args.video) if args.video else pick_video(clip_dir)
    if not video:
        print("[video2motion] FAIL capture/ 下没有视频（%s）" % clip_dir)
        return 2
    try:
        vinfo = probe_video(video, args.ffprobe)
    except Exception as e:
        print("[video2motion] FAIL 视频探测：%s" % e)
        return 4
    print("[video2motion] 视频 %s | %dx%d | %.3f fps | %d 帧 | %.3fs"
          % (os.path.basename(video), vinfo["width"], vinfo["height"],
             vinfo["fps"], vinfo["frames"], vinfo["duration_s"]))
    if vinfo["duration_s"] > args.max_seconds and not args.force:
        print("[video2motion] FAIL 视频 %.1fs > %.0fs 上限：先裁剪（ffmpeg -ss 0 -t 60 …）"
              "或加 --force 强行处理" % (vinfo["duration_s"], args.max_seconds))
        return 2

    official, tried = find_tool(args.official_dir, OFFICIAL_NAMES)
    gem = shutil.which("gem-infer")
    gemx_tool = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gemx_extract.py")
    if not os.path.isfile(gemx_tool):
        gemx_tool, _ = find_tool(args.official_dir, GEMX_NAMES)
    gemx_py = os.environ.get("GEMX_PYTHON") or GEMX_PYTHON_DEFAULT
    gemx_ok = bool(gemx_tool) and os.path.isfile(gemx_py)
    gvhmr_tool = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gvhmr_extract.py")
    if not os.path.isfile(gvhmr_tool):
        gvhmr_tool, _ = find_tool(args.official_dir, GVHMR_NAMES)
    gvhmr_py = os.environ.get("GVHMR_PYTHON") or GVHMR_PYTHON_DEFAULT
    gvhmr_ok = bool(gvhmr_tool) and os.path.isfile(gvhmr_py)
    adapter = args.adapter
    if adapter == "auto":
        if gemx_ok:
            adapter = "gemx"
        elif official:
            adapter = "official"
        elif gem:
            adapter = "gem"
        else:
            adapter = ""
    if adapter == "gemx" and not gemx_ok:
        print("[video2motion] FAIL gemx 适配器不可用：提取脚本 %s / 解释器 %s。"
              "处理：确认 /root/xxj/gemx-venv/bin/python 已建好（或设 GEMX_PYTHON）"
              % (gemx_tool or "<missing>", gemx_py))
        return 2
    if adapter == "gvhmr" and not (gvhmr_ok and gemx_ok):
        print("[video2motion] FAIL gvhmr 适配器不可用：GVHMR 脚本 %s / 解释器 %s；"
              "SOMA 转换与 G1 重定向仍需要 gemx_extract.py + %s"
              % (gvhmr_tool or "<missing>", gvhmr_py, gemx_py))
        return 2
    if adapter == "official" and not official:
        print("[video2motion] FAIL 找不到 webcam_stream.py。搜索过：\n  " + "\n  ".join(tried))
        print("  处理：把官方 gear_sonic 仓库放到 --official-dir 或环境变量 "
              "GEAR_SONIC_OFFICIAL_DIR 指向的位置")
        return 2
    if adapter == "gem" and not gem:
        print("[video2motion] FAIL 找不到 gem-infer（备选适配器）。处理：pip install 官方 GEM 包，"
              "或改走 --adapter official")
        return 2
    if not adapter:
        print("[video2motion] FAIL 三个提取器都没有：\n  " + "\n  ".join(tried))
        print("  处理：部署 gemx_extract.py + gemx-venv（首选）、官方 webcam_stream.py，"
              "或安装 gem-infer（备选）")
        return 2

    tmp = tempfile.mkdtemp(prefix="v2m_" + os.path.basename(clip_dir) + "_")
    print("[video2motion] adapter=%s | 输出临时目录 %s" % (adapter, tmp))
    vals = {"python": sys.executable or "python3", "official_dir": os.path.dirname(official)
            if official else "", "video": video, "out": tmp, "fps": args.fps,
            "pt": os.path.join(tmp, "motion.pt"), "npz": os.path.join(tmp, "motion_remap.npz"),
            "gemx_py": gemx_py, "gemx_tool": gemx_tool or "",
            "gemx_root": os.environ.get("GEMX_ROOT") or "/root/xxj/GEM-X",
            "gvhmr_py": gvhmr_py, "gvhmr_tool": gvhmr_tool or "",
            "gvhmr_root": os.environ.get("GVHMR_ROOT") or "/root/xxj/GVHMR",
            "gvhmr_params": os.path.join(tmp, "gvhmr_smpl.npz"),
            "person_mask": os.path.join(tmp, "person_valid.npz"),
            "source_fps": vinfo["fps"],
            "gear_sonic_root": os.environ.get("GEAR_SONIC_ROOT")
            or "/root/xxj/GR00T-WholeBodyControl"}
    person = None
    try:
        if adapter != "gvhmr":
            if gvhmr_ok:
                cmd = DEFAULT_PERSON_DETECT_CMD.format(**vals)
                rc, tail = _stream(cmd, min(args.timeout, 600), "person-detect")
                if rc != 0:
                    print("[video2motion] FAIL 人体检测失败 rc=%d。日志尾部：\n%s"
                          % (rc, tail))
                    return 5
                person = load_person_mask(vals["person_mask"])
                if person is None:
                    print("[video2motion] FAIL 人体检测未产出有效 mask：%s"
                          % vals["person_mask"])
                    return 5
                if not any(person[0]):
                    print("[video2motion] FAIL 整段视频均未检测到有效人体，拒绝生成机器人动作")
                    return 3
            else:
                print("[person] WARN 未找到可用的 YOLO 检测环境，本次不执行无人帧冻结")

        if adapter == "gemx":
            cmd = (args.gemx_cmd or DEFAULT_GEMX_CMD).format(**vals)
            rc, tail = _stream(cmd, args.timeout, "gemx")
            if rc != 0:
                print("[video2motion] FAIL gemx 提取失败 rc=%d。检查：\n"
                      "  1) gemx-venv / GEM-X 权重（weights/、assets/soma）是否就绪，"
                      "命令可加 --keep-tmp 保留中间产物\n"
                      "  2) 日志尾部：\n%s" % (rc, tail))
                return 5
        elif adapter == "gvhmr":
            cmd = (args.gvhmr_cmd or DEFAULT_GVHMR_CMD).format(**vals)
            if args.gvhmr_static_cam and "--static-cam" not in cmd:
                cmd += " --static-cam"
            rc, tail = _stream(cmd, args.timeout, "gvhmr")
            if rc != 0:
                print("[video2motion] FAIL GVHMR 推理失败 rc=%d。日志尾部：\n%s"
                      % (rc, tail))
                return 5
            if not os.path.isfile(vals["gvhmr_params"]):
                print("[video2motion] FAIL GVHMR 未产出 %s" % vals["gvhmr_params"])
                return 5
            person = load_person_mask(vals["gvhmr_params"])
            if person is None:
                print("[person] WARN GVHMR 产物缺少人体有效标记，本次不执行无人帧冻结")
            cmd = DEFAULT_GVHMR_SOMA_CMD.format(**vals)
            rc, tail = _stream(cmd, args.timeout, "gvhmr-soma")
            if rc != 0:
                print("[video2motion] FAIL GVHMR→SOMA/G1 转换或重定向失败 rc=%d。"
                      "日志尾部：\n%s" % (rc, tail))
                return 5
        elif adapter == "official":
            cmd = (args.official_cmd or DEFAULT_OFFICIAL_CMD).format(**vals)
            rc, tail = _stream(cmd, args.timeout, "official")
            if rc != 0:
                print("[video2motion] FAIL 官方提取失败 rc=%d。检查：\n"
                      "  1) 官方环境（CUDA/torch/模型权重）是否就绪，命令可加 --keep-tmp 保留输出\n"
                      "  2) 日志尾部：\n%s" % (rc, tail))
                return 5
        else:
            cmd = (args.gem_cmd or DEFAULT_GEM_CMD).format(**vals)
            rc, tail = _stream(cmd, args.timeout, "gem")
            if rc != 0:
                print("[video2motion] FAIL gem-infer 失败 rc=%d：\n%s" % (rc, tail))
                return 5
            conv, tried2 = find_tool(args.official_dir, CONVERT_NAMES)
            if not conv:
                print("[video2motion] FAIL gem 产物需要官方 soma_pt_to_sonic_v3.py 转 v3 口径，"
                      "但没找到。处理：把官方仓库配到 --official-dir（键名适配层已内置："
                      "pred_soma_params_global → body_params_global）")
                return 2
            remap_gem_pt(vals["pt"], vals["npz"])
            vals["official_dir"] = os.path.dirname(conv)
            cmd = (args.convert_cmd or DEFAULT_CONVERT_CMD).format(**vals)
            rc, tail = _stream(cmd, args.timeout, "convert")
            if rc != 0:
                print("[video2motion] FAIL 官方转换器失败 rc=%d：\n%s" % (rc, tail))
                return 5

        smpl_raw, act_raw = collect_products(tmp, vinfo["frames"], vinfo["fps"])
        if not smpl_raw["fps"]:
            print("[video2motion] WARN SMPL 输出无 fps，按视频帧率 %.3f 处理" % vinfo["fps"])
            smpl_raw["fps"] = vinfo["fps"]
        notes = {"gemx": "gemx:gem-infer motion-video + official v3 + soma-retargeter",
                 "gvhmr": "gvhmr:SMPL-X vertices + SOMA PoseInversion + soma-retargeter",
                 "official": "official:webcam_stream --stream-sonic",
                 "gem": "gem+official-convert"}
        summary = normalize_and_write(clip_dir, smpl_raw, act_raw, vinfo,
                                      tool_note=notes.get(adapter, adapter), person=person)
    except RuntimeError as e:
        print("[video2motion] FAIL %s" % e)
        return 3
    finally:
        if args.keep_tmp or args.keep:
            print("[video2motion] 保留临时目录：%s" % tmp)
        else:
            shutil.rmtree(tmp, ignore_errors=True)

    print("[video2motion] PASS %s" % os.path.basename(clip_dir))
    print("  SMPL  : %s（%d 帧 @ %.0f Hz，原始 %.3f Hz / %d 帧）"
          % (_rel(summary["smpl"], clip_dir), summary["frames_out"], FPS_OUT,
             smpl_raw["fps"], smpl_raw["frames"]))
    print("  ref29 : %s（%d 行）" % (_rel(summary["ref29"], clip_dir), summary["frames_out"]))
    print("  timebase: fps=%.0f n_frames=%d offset_s=%s"
          % (summary["timebase"]["fps"], summary["timebase"]["n_frames"],
             summary["timebase"].get("offset_s")))
    return 0


def remap_gem_pt(pt_path, npz_path):
    """gem .pt → npz：pred_soma_params_global 键名适配成 body_params_global。"""
    try:
        import torch  # noqa: F401  训练机才有
    except ImportError:
        raise RuntimeError("适配 gem .pt 需要 torch：请在有 GEM 环境的 3090 上运行，"
                           "或设置 --adapter official")
    import torch
    d = torch.load(pt_path, map_location="cpu")
    if not isinstance(d, dict):
        raise RuntimeError("gem .pt 不是 dict（%s）" % type(d).__name__)
    key = None
    for k in ("body_params_global", "pred_soma_params_global"):
        if k in d:
            key = k
            break
    if key is None:
        raise RuntimeError("gem .pt 里既没有 body_params_global 也没有 "
                           "pred_soma_params_global（现有键：%s）" % ", ".join(d.keys()))
    params = d[key]
    if hasattr(params, "detach"):
        params = params.detach().cpu().numpy()
    import numpy as np
    arr = np.asarray(params, dtype=np.float32)
    if arr.ndim < 2:
        raise RuntimeError("body params 形状异常：%s" % (arr.shape,))
    np.savez(npz_path, body_params_global=arr)
    print("[gem] 键名适配 %s -> body_params_global，形状 %s" % (key, arr.shape))


# --------------------------------------------------------------------------- #
# --check / --selftest
# --------------------------------------------------------------------------- #
def check_clip(clip_dir):
    clip = os.path.basename(clip_dir.rstrip("/"))
    tb = _read_json(os.path.join(clip_dir, "timebase.json"))
    smpl_p = os.path.join(clip_dir, "motion", clip + "_smpl.npz")
    csv_p = os.path.join(clip_dir, "retarget", clip + "_ref29.csv")
    fails, warns = [], []
    if not tb:
        fails.append("缺 timebase.json")
    fps = float(tb.get("fps") or 0)
    n = int(tb.get("n_frames") or 0)
    if not (5.0 <= fps <= 240.0):
        fails.append("timebase.fps 不合理：%s" % fps)
    if n < 2:
        fails.append("timebase.n_frames 不足：%s" % n)
    if not os.path.isfile(smpl_p):
        fails.append("缺 motion/%s_smpl.npz" % clip)
    else:
        try:
            s = load_smpl_npz(smpl_p)
            if s["frames"] != n:
                fails.append("SMPL 帧数 %d != timebase.n_frames %d" % (s["frames"], n))
            bad, peak = finite_stats(s["joints"], "joints")
            if bad:
                fails.append("SMPL 含 %d 个 NaN/Inf" % bad)
            if peak > 50.0:
                fails.append("SMPL 量纲异常（峰值 %.1f）" % peak)
            if abs(float(s["fps"] or 0) - fps) > 1e-6:
                warns.append("SMPL fps %.3f != timebase %.3f" % (s["fps"], fps))
        except Exception as e:
            fails.append("SMPL 读取失败：%s" % e)
    if not os.path.isfile(csv_p):
        fails.append("缺 retarget/%s_ref29.csv" % clip)
    else:
        rows, bad = load_csv_rows(csv_p)
        if len(rows) != n:
            fails.append("ref29 行数 %d != timebase.n_frames %d" % (len(rows), n))
        if bad:
            warns.append("ref29 有 %d 行无法解析/列数不足" % bad)
        if rows:
            dof = [v for r in rows for v in (r[7:36] if len(r) >= 36 else r[:29])]
            over = sum(1 for v in dof if abs(v) > DOF_LIMIT)
            if over:
                warns.append("%d 个关节值 |q| > %.1f" % (over, DOF_LIMIT))
    state = "PASS" if not fails else "FAIL"
    print("[check] %s clip=%s fps=%.1f frames=%d" % (state, clip, fps, n))
    for w in warns:
        print("[check] WARN %s" % w)
    for f in fails:
        print("[check] FAIL %s" % f)
    return 0 if not fails else 3


def selftest():
    """不跑真实提取器：合成 SMPL/动作，走归一化+硬校验+读回。"""
    ok = True
    n_video, fps_in = 45, 30.0
    with tempfile.TemporaryDirectory(prefix="v2m_selftest_") as clip_dir:
        clip = os.path.basename(clip_dir)
        joints = [[[0.0 + 0.001 * f, 0.1, 1.0 - 0.002 * j] for j in range(24)]
                  for f in range(n_video)]
        pose = [[[0.01 * f * 0.0 + 0.001 * j, 0.0, 0.0] for j in range(21)]
                for f in range(n_video)]
        dof = [[0.05 * (f % 5) * 0.1 for _ in range(29)] for f in range(n_video)]
        smpl_raw = {"joints": joints, "pose": pose, "frames": n_video,
                    "fps": fps_in, "frame_index": list(range(n_video)), "source": "selftest.npz"}
        act_raw = {"dof": dof, "root_pos": None, "root_quat": None,
                   "frames": n_video, "fps": fps_in, "frame_index": None,
                   "source": "selftest.npz"}
        vinfo = {"frames": n_video, "fps": fps_in, "duration_s": n_video / fps_in,
                 "width": 64, "height": 48}
        try:
            s = normalize_and_write(clip_dir, smpl_raw, act_raw, vinfo, "selftest")
            print("[selftest] 产物：%d 帧" % s["frames_out"])
        except RuntimeError as e:
            print("[selftest] FAIL 归一化异常：%s" % e)
            return 1
        rc = check_clip(clip_dir)
        ok = ok and rc == 0
        d, sh = load_npz(os.path.join(clip_dir, "motion", clip + "_smpl.npz"))
        if sh.get("smpl_joints") != [n_video, 24, 3]:
            print("[selftest] FAIL 读回 shape=%s" % sh.get("smpl_joints"))
            ok = False

        # 负例：丢 3 帧必须失败并报起点
        bad = dict(smpl_raw)
        bad["frames"] = n_video - 3
        bad["joints"] = joints[:-3]
        bad["pose"] = pose[:-3]
        bad["frame_index"] = list(range(n_video - 3))
        try:
            normalize_and_write(clip_dir, bad, act_raw, vinfo, "selftest")
            print("[selftest] FAIL 丢帧没有拦截")
            ok = False
        except RuntimeError as e:
            if "第 %d 帧" % (n_video - 3) in str(e):
                print("[selftest] 丢帧拦截 OK：%s" % e)
            else:
                print("[selftest] FAIL 丢帧报错不指向丢失起点：%s" % e)
                ok = False

        # 负例：frame_index 跳号
        bad2 = dict(smpl_raw)
        idx = list(range(n_video))
        idx[10] = 11
        bad2["frame_index"] = idx
        try:
            normalize_and_write(clip_dir, bad2, act_raw, vinfo, "selftest")
            print("[selftest] FAIL 跳号没有拦截")
            ok = False
        except RuntimeError as e:
            print("[selftest] 跳号拦截 OK：%s" % e)

    print("[selftest] %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description="单目视频 → SMPL + 29 维参考动作（3090 端）")
    ap.add_argument("--video", default="", help="视频路径（默认找 capture/ 第一个视频）")
    ap.add_argument("--clip-dir", default="", help="片段目录（产物落盘位置）")
    ap.add_argument("--adapter", choices=("auto", "gemx", "gvhmr", "official", "gem"),
                    default="auto")
    ap.add_argument("--official-dir", default="", help="官方 gear_sonic 仓库路径")
    ap.add_argument("--official-cmd", default="", help="官方提取命令模板（可覆盖）")
    ap.add_argument("--gem-cmd", default="", help="gem-infer 命令模板（可覆盖）")
    ap.add_argument("--gemx-cmd", default="", help="gemx_extract.py 命令模板（可覆盖）")
    ap.add_argument("--gvhmr-cmd", default="", help="gvhmr_extract.py 命令模板（可覆盖）")
    ap.add_argument("--gvhmr-static-cam", action="store_true",
                    help="GVHMR 输入为固定相机，跳过 SimpleVO；移动相机不要开启")
    ap.add_argument("--convert-cmd", default="", help="soma_pt_to_sonic_v3.py 命令模板")
    ap.add_argument("--fps", type=float, default=FPS_OUT, help="输出参考帧率（默认 30）")
    ap.add_argument("--timeout", type=float, default=3600, help="单步外部命令超时（秒）")
    ap.add_argument("--max-seconds", type=float, default=MAX_SECONDS_DEFAULT,
                    help="视频时长上限（默认 60s，超出需 --force）")
    ap.add_argument("--ffprobe", default="ffprobe")
    ap.add_argument("--force", action="store_true", help="超过 60s 也处理")
    ap.add_argument("--check", action="store_true", help="只体检已有产物")
    ap.add_argument("--selftest", action="store_true", help="归一化/校验自测")
    ap.add_argument("--keep-tmp", action="store_true", help="保留提取临时目录")
    ap.add_argument("--keep", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.check:
        if not a.clip_dir:
            print("[check] FAIL 需要 --clip-dir")
            return 2
        return check_clip(os.path.abspath(a.clip_dir))
    if not a.clip_dir:
        print("[video2motion] FAIL 需要 --clip-dir（片段目录）")
        return 2
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
