#!/usr/bin/env python3
"""视频学舞控制台：上传 → 解析 → 演示 → 真机演出。

只做一件事：把一个视频变成 .46 SONIC 部署认识的 ref29 参考动作流，
再按同一条时间轴在网页里放视频、画骨架、指挥机器人。

跑法：
    python web/server.py --port 8780
依赖：
    网页与骨架预览：Python 标准库
    解析（SSH 到 .15）：paramiko
    发流（本机）：numpy + pyzmq
"""
import argparse
import importlib.util
import json
import mimetypes
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
UPLOADS = os.path.join(ROOT, "data", "uploads")
STATIC = os.path.join(ROOT, "web", "static")
CONFIG = os.path.join(ROOT, "configs", "console.json")
sys.path.insert(0, SCRIPTS)

VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v")

DEFAULT_CFG = {
    "g1_model": "assets/g1/g1_29dof.xml",
    "hosts": {
        "train": {"label": "转换机（GPU）", "ip": "", "user": "root", "password": "",
                  "python": "python3", "dest": "/root/xxj/gear-sonic",
                  "gemx_python": "/root/xxj/gemx-venv/bin/python",
                  "gemx_root": "/root/xxj/GEM-X",
                  "gvhmr_python": "/root/xxj/gvhmr-venv/bin/python",
                  "gvhmr_root": "/root/xxj/GVHMR",
                  "gear_root": "/root/xxj/GR00T-WholeBodyControl"},
        "robot": {"label": "机器人（G1）", "ip": "", "user": "unitree", "password": "",
                  "dest": "/home/unitree/xxj/gear-sonic",
                  "deploy_dir": "/home/unitree/xxj/sonic_deploy", "iface": "eth0"},
    },
    "extract": {"adapter": "gvhmr", "fps": 30, "static_cam": True},
    "deploy": {"obs_config": "policy/release/observation_config.yaml",
               "decoder": "policy/release/model_decoder.onnx",
               "encoder": "policy/release/model_encoder.onnx",
               "motion_ref": "reference/only_stand", "stream_host": "", "stream_port": 5556},
    "show": {"pub_http_port": 8781, "stream_port": 5556, "lead_in_s": 3.0,
             "lead_hold": 1.0, "blend": 0.6, "tail": 1.0},
}


# --------------------------------------------------------------------------- #
# 配置与片段
# --------------------------------------------------------------------------- #
def load_cfg():
    cfg = json.loads(json.dumps(DEFAULT_CFG))
    try:
        with open(CONFIG, "r", encoding="utf-8") as f:
            user = json.load(f)
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    except (OSError, ValueError):
        pass
    return cfg


def save_cfg(cfg):
    tmp = CONFIG + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    os.replace(tmp, CONFIG)


def clip_dir(clip):
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", clip or ""):
        raise ValueError("片段名不合法")
    return os.path.join(UPLOADS, clip)


def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            v = json.load(f)
        return v if isinstance(v, dict) else {}
    except (OSError, ValueError):
        return {}


def clip_info(clip):
    d = clip_dir(clip)
    meta = _read_json(os.path.join(d, "meta.json"))
    cap = os.path.join(d, "capture")
    video = ""
    if os.path.isdir(cap):
        for n in sorted(os.listdir(cap)):
            if n.lower().endswith(VIDEO_EXTS):
                video = "capture/" + n
                break
    tb = _read_json(os.path.join(d, "timebase.json"))
    audio = tb.get("audio") or ""
    retarget = os.path.join(d, "retarget", clip + "_ref29.csv")
    rows = 0
    if os.path.isfile(retarget):
        with open(retarget, "r", encoding="utf-8", errors="replace") as f:
            rows = sum(1 for line in f if line.strip() and not line.lstrip().startswith("#"))
    return {
        "clip": clip,
        "name": meta.get("name") or clip,
        "video": video if video and os.path.isfile(os.path.join(d, *video.split("/"))) else "",
        "audio": audio if audio and os.path.isfile(os.path.join(d, *audio.split("/"))) else "",
        "ref29": bool(rows),
        "frames": rows,
        "fps": float(tb.get("fps") or 0),
        "n_frames": int(tb.get("n_frames") or 0),
        "duration": float(tb.get("duration_s") or 0),
        "offset_s": float(tb.get("offset_s") or 0),
    }


def local_ip_for(target):
    """取能到达 target 的本机网卡地址，作为 .46 回连的发流地址。"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(((target or "8.8.8.8"), 9))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


# --------------------------------------------------------------------------- #
# 后台任务（内存日志，前端轮询）
# --------------------------------------------------------------------------- #
TASKS = {}
TASK_LOCK = threading.Lock()
TASK_SEQ = [0]


def task_new(kind, title):
    with TASK_LOCK:
        TASK_SEQ[0] += 1
        tid = "t%d" % TASK_SEQ[0]
        TASKS[tid] = {"id": tid, "kind": kind, "title": title, "status": "running",
                      "lines": [], "rc": None}
        return TASKS[tid]


def task_line(t, line):
    with TASK_LOCK:
        t["lines"].append(str(line))
        if len(t["lines"]) > 3000:
            del t["lines"][:500]


def task_finish(t, rc, note=""):
    with TASK_LOCK:
        t["status"] = "ok" if rc == 0 else "fail"
        t["rc"] = rc
        if note:
            t["lines"].append(note)


def task_view(t, since=0):
    with TASK_LOCK:
        return {"id": t["id"], "status": t["status"], "rc": t["rc"],
                "lines": t["lines"][since:], "total": len(t["lines"])}


def run_local(cmd, t):
    """本机子进程，逐行转发输出。"""
    task_line(t, "$ " + " ".join(shlex.quote(x) for x in cmd))
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, errors="replace")
    for line in iter(p.stdout.readline, ""):
        task_line(t, line.rstrip("\r\n"))
    p.wait()
    return p.returncode


# --------------------------------------------------------------------------- #
# SSH
# --------------------------------------------------------------------------- #
def ssh_client(host):
    try:
        import paramiko
    except ImportError:
        raise RuntimeError("没装 paramiko：pip install paramiko。解析和演出都需要 SSH。")
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(host["ip"], port=22, username=host.get("user") or "root",
                password=host.get("password") or "", timeout=12)
    return cli


def ssh_exec(host, cmd, timeout=30):
    cli = ssh_client(host)
    try:
        _, out, _ = cli.exec_command(cmd, timeout=timeout)
        text = out.read().decode("utf-8", "replace")
        rc = out.channel.recv_exit_status()
        return rc, text.strip()
    finally:
        cli.close()


def sftp_mkdirs(sftp, path):
    parts, cur = path.strip("/").split("/"), ""
    for p in parts:
        cur += "/" + p
        try:
            sftp.stat(cur)
        except IOError:
            sftp.mkdir(cur)


def sync_scripts(sftp, host, t, names):
    rdir = host["dest"].rstrip("/") + "/scripts"
    sftp_mkdirs(sftp, rdir)
    for name in names:
        lp = os.path.join(SCRIPTS, name)
        if os.path.isfile(lp):
            sftp.put(lp, rdir + "/" + name)
            if t is not None:
                task_line(t, "[push] scripts/%s" % name)


# --------------------------------------------------------------------------- #
# 第 2 步：解析（本地抽音轨 → .15 提取 → 拉回产物）
# --------------------------------------------------------------------------- #
def extract_cmd(cfg, clip):
    h, e = cfg["hosts"]["train"], cfg["extract"]
    dest = h["dest"].rstrip("/")
    env = "GEMX_PYTHON=%s GEMX_ROOT=%s GVHMR_PYTHON=%s GVHMR_ROOT=%s GEAR_SONIC_ROOT=%s" % (
        shlex.quote(h["gemx_python"]), shlex.quote(h["gemx_root"]),
        shlex.quote(h["gvhmr_python"]), shlex.quote(h["gvhmr_root"]),
        shlex.quote(h["gear_root"]))
    static = " --gvhmr-static-cam" if e.get("static_cam") and e.get("adapter") == "gvhmr" else ""
    return ("cd %s && %s %s scripts/video2motion_entry.py "
            "--clip-dir %s --fps %d --adapter %s%s" % (
                shlex.quote(dest), env, shlex.quote(h.get("python") or "python3"),
                shlex.quote(dest + "/data/uploads/" + clip),
                int(e.get("fps") or 30), e.get("adapter") or "gvhmr", static))


def parse_work(t, clip, cfg):
    d = clip_dir(clip)
    info = clip_info(clip)
    if not info["video"]:
        raise RuntimeError("片段里没有视频")
    task_line(t, "片段 %s，原文件 %s" % (clip, info["name"]))

    # 1. 本地抽音轨，同时写出 timebase.json（远端提取会回填 fps / n_frames）
    task_line(t, "[1/3] 抽音轨、写 timebase.json")
    rc = run_local([sys.executable, os.path.join(SCRIPTS, "audio_extract.py"),
                    "--clip-dir", d, "--force"], t)
    if rc != 0:
        task_line(t, "抽音轨没成功（ffmpeg/ffprobe 没装，或视频本来没声音）。"
                     "继续提取动作，网页预览会没有声音。")

    host = cfg["hosts"]["train"]
    if not host.get("ip"):
        raise RuntimeError("没填转换机 IP。点右上角「连接配置」先填 .15 的地址。")
    cli = ssh_client(host)
    try:
        dest = host["dest"].rstrip("/")
        base = dest + "/data/uploads/" + clip
        sftp = cli.open_sftp()
        try:
            # 2. 同步脚本、推视频与 timebase
            task_line(t, "[2/3] 同步脚本与素材到 .15")
            sync_scripts(sftp, host, t, [n for n in os.listdir(SCRIPTS) if n.endswith(".py")])
            sftp_mkdirs(sftp, base + "/capture")
            lp = os.path.join(d, *info["video"].split("/"))
            sftp.put(lp, base + "/capture/" + os.path.basename(lp))
            task_line(t, "[push] %s" % os.path.basename(lp))
            tb = os.path.join(d, "timebase.json")
            if os.path.isfile(tb):
                sftp.put(tb, base + "/timebase.json")
                task_line(t, "[push] timebase.json")
        finally:
            sftp.close()

        # 3. 跑提取，逐行回传日志
        task_line(t, "[3/3] .15 上跑 GEM-X / GVHMR → SOMA → ref29")
        cmd = extract_cmd(cfg, clip)
        task_line(t, "$ " + cmd)
        _, stdout, _ = cli.exec_command(cmd, get_pty=True)
        for line in iter(stdout.readline, ""):
            task_line(t, line.rstrip("\r\n"))
        rc = stdout.channel.recv_exit_status()
        if rc != 0:
            raise RuntimeError("远端提取失败，退出码 %d。往上翻日志看具体报错。" % rc)

        # 4. 拉回产物
        sftp = cli.open_sftp()
        try:
            for stage, fn in (("motion", clip + "_smpl.npz"),
                              ("retarget", clip + "_ref29.csv")):
                lp = os.path.join(d, stage, fn)
                os.makedirs(os.path.dirname(lp), exist_ok=True)
                sftp.get(base + "/" + stage + "/" + fn, lp)
                task_line(t, "[pull] %s/%s" % (stage, fn))
            try:
                sftp.get(base + "/timebase.json", os.path.join(d, "timebase.json"))
                task_line(t, "[pull] timebase.json")
            except IOError:
                pass
        finally:
            sftp.close()
    finally:
        cli.close()
    out = clip_info(clip)
    task_line(t, "完成：%d 帧 @ %.1f Hz，时长 %.2fs" %
              (out["frames"], out["fps"] or 30, out["duration"]))


# --------------------------------------------------------------------------- #
# 第 4 步：演出
# --------------------------------------------------------------------------- #
PUB = {"proc": None, "clip": "", "log": None}


def pub_url(cfg, path):
    return "http://127.0.0.1:%d%s" % (int(cfg["show"]["pub_http_port"]), path)


def pub_status(cfg):
    with urllib.request.urlopen(pub_url(cfg, "/status"), timeout=2) as r:
        return json.load(r)


def pub_call(cfg, path):
    with urllib.request.urlopen(pub_url(cfg, path), timeout=8) as r:
        return json.load(r)


def pub_stop_service():
    p = PUB["proc"]
    if p and p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
    if PUB["log"]:
        try:
            PUB["log"].close()
        except OSError:
            pass
        PUB["log"] = None
    PUB["proc"], PUB["clip"] = None, ""


def pub_ensure(clip, cfg):
    if PUB["proc"] and PUB["proc"].poll() is None and PUB["clip"] == clip:
        return True
    pub_stop_service()
    show = cfg["show"]
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    PUB["log"] = open(os.path.join(ROOT, "logs", "stream_pub.log"), "ab")
    cmd = [sys.executable, os.path.join(SCRIPTS, "sonic_stream_pub.py"),
           "--clip-dir", clip_dir(clip),
           "--port", str(show["stream_port"]),
           "--http-port", str(show["pub_http_port"]),
           "--lead-hold", str(show["lead_hold"]),
           "--blend", str(show["blend"]),
           "--tail", str(show["tail"])]
    PUB["proc"] = subprocess.Popen(cmd, stdout=PUB["log"], stderr=subprocess.STDOUT)
    PUB["clip"] = clip
    for _ in range(40):
        try:
            pub_status(cfg)
            return True
        except Exception:
            time.sleep(0.25)
    return False


def deploy_cmd(cfg):
    h, d = cfg["hosts"]["robot"], cfg["deploy"]
    host = d.get("stream_host") or local_ip_for(h.get("ip"))
    parts = ["./target/release/g1_deploy_onnx_ref", h.get("iface") or "eth0",
             d["decoder"], d["motion_ref"],
             "--obs-config", d["obs_config"], "--encoder-file", d["encoder"],
             "--input-type", "zmq_manager", "--output-type", "zmq",
             "--zmq-host", host, "--zmq-port", str(d["stream_port"])]
    return ("cd %s && nohup env LD_LIBRARY_PATH=/home/unitree/deploy/lib:. %s "
            "> /tmp/gear_sonic_deploy.log 2>&1 & echo DEPLOY_STARTED" %
            (shlex.quote(h["deploy_dir"]), " ".join(shlex.quote(x) for x in parts)))


ALIVE_CMD = ("n=0; for p in /proc/[0-9]*; do "
             "r=$(readlink $p/exe 2>/dev/null); "
             "case \"$r\" in *g1_deploy_onnx_ref) n=$((n+1));; esac; done; echo N=$n")
STOP_CMD = ("for p in /proc/[0-9]*; do r=$(readlink $p/exe 2>/dev/null); "
            "case \"$r\" in *g1_deploy_onnx_ref) kill -TERM ${p#/proc/} 2>/dev/null;; esac; done; "
            "echo STOPPED")


def deploy_alive(cfg):
    h = cfg["hosts"]["robot"]
    try:
        _, out = ssh_exec(h, ALIVE_CMD, timeout=12)
        m = re.search(r"N=(\d+)", out)
        return int(m.group(1)) if m else -1
    except Exception:
        return -1


def deploy_start(cfg):
    return ssh_exec(cfg["hosts"]["robot"], deploy_cmd(cfg), timeout=15)


def deploy_stop(cfg):
    return ssh_exec(cfg["hosts"]["robot"], STOP_CMD, timeout=15)


def mode_restore(cfg):
    """演出结束后交还官方运控，机器人会重新站立。"""
    h = cfg["hosts"]["robot"]
    cli = ssh_client(h)
    try:
        sftp = cli.open_sftp()
        try:
            sync_scripts(sftp, h, None, ["g1_mode_switch.py"])
        finally:
            sftp.close()
        py = h["dest"].rstrip("/") + "/scripts/g1_mode_switch.py"
        _, out, _ = cli.exec_command(
            "python3 %s restore --apply --iface %s" %
            (shlex.quote(py), shlex.quote(h.get("iface") or "eth0")), timeout=45)
        return out.read().decode("utf-8", "replace").strip()
    finally:
        cli.close()


def precheck(clip, cfg):
    d = clip_dir(clip)
    info = clip_info(clip)
    items = []
    items.append(("参考动作", info["ref29"], "retarget/%s_ref29.csv" % clip))
    items.append(("时间基", os.path.isfile(os.path.join(d, "timebase.json")), "timebase.json"))
    items.append(("音轨", bool(info["audio"]), info["audio"] or "无（网页将静音）"))
    ok_dep = (importlib.util.find_spec("zmq") is not None and
              importlib.util.find_spec("numpy") is not None)
    items.append(("发流依赖", ok_dep, "numpy + pyzmq" if ok_dep else "缺 numpy / pyzmq"))
    h = cfg["hosts"]["robot"]
    if not h.get("ip"):
        items.append(("机器人", False, "没填机器人 IP"))
    else:
        try:
            _, out = ssh_exec(h, "test -x %s && echo OK || echo MISSING" %
                              shlex.quote(h["deploy_dir"].rstrip("/") +
                                          "/target/release/g1_deploy_onnx_ref"), timeout=12)
            items.append(("部署程序", "OK" in out, out or "SSH 无输出"))
        except Exception as e:
            items.append(("部署程序", False, "SSH 失败：%s" % e))
    return [{"name": n, "ok": bool(o), "detail": str(v)} for n, o, v in items]


def show_start(clip, cfg):
    checks = precheck(clip, cfg)
    bad = [c["name"] for c in checks if not c["ok"] and c["name"] != "音轨"]
    if bad:
        return {"error": "预检没过：" + "、".join(bad), "checks": checks}
    if not pub_ensure(clip, cfg):
        return {"error": "发流服务没起来，看 logs/stream_pub.log", "checks": checks}

    st = pub_status(cfg)
    if not st.get("robot_connected"):
        if deploy_alive(cfg) == 0:
            rc, out = deploy_start(cfg)
            if rc != 0 or "DEPLOY_STARTED" not in out:
                return {"error": "拉起 .46 部署失败：" + out, "checks": checks}
        deadline = time.time() + 60
        while time.time() < deadline:
            time.sleep(0.5)
            st = pub_status(cfg)
            if st.get("robot_connected"):
                break
    if not st.get("robot_connected"):
        return {"error": ".46 部署没有订阅发流。看 .46 的 /tmp/gear_sonic_deploy.log",
                "checks": checks, "status": st}

    play = pub_call(cfg, "/play?start_in=%.2f" % float(cfg["show"]["lead_in_s"]))
    if play.get("error"):
        return {"error": play["error"], "checks": checks}
    st = pub_status(cfg)
    return {"ok": True, "checks": checks, "status": st, "play": play,
            "media": clip_info(clip), "command": deploy_cmd(cfg)}


def show_stop(cfg, estop=False):
    notes = []
    try:
        notes.append("发流 /stop：" + json.dumps(pub_call(cfg, "/stop"), ensure_ascii=False))
    except Exception as e:
        notes.append("发流 /stop 失败：%s" % e)
    for _ in range(16 if not estop else 4):
        if deploy_alive(cfg) == 0:
            break
        time.sleep(0.5)
    if deploy_alive(cfg) != 0:
        try:
            deploy_stop(cfg)
            notes.append("部署进程已强制停止")
        except Exception as e:
            notes.append("停止部署失败：%s" % e)
    try:
        notes.append("交还运控：" + mode_restore(cfg).replace("\n", " | "))
    except Exception as e:
        notes.append("交还运控失败：%s（请手动跑 g1_mode_switch.py restore --apply）" % e)
    pub_stop_service()
    return {"ok": True, "notes": notes}


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #
class Handler(BaseHTTPRequestHandler):
    server_version = "GearSonic/1.0"

    def log_message(self, fmt, *args):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if not n:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except ValueError:
            return {}

    def _file(self, path, ctype=None, ranged=True):
        if not os.path.isfile(path):
            return self._json({"error": "not found"}, 404)
        size = os.path.getsize(path)
        ctype = ctype or mimetypes.guess_type(path)[0] or "application/octet-stream"
        start, length = 0, size
        rng = self.headers.get("Range") if ranged else None
        if rng:
            m = re.match(r"bytes=(\d*)-(\d*)", rng)
            if m:
                start = int(m.group(1)) if m.group(1) else 0
                end = int(m.group(2)) if m.group(2) else size - 1
                end = min(end, size - 1)
                length = max(0, end - start + 1)
                self.send_response(206)
                self.send_header("Content-Range", "bytes %d-%d/%d" %
                                 (start, end, size))
            else:
                self.send_response(200)
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes" if ranged else "none")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            with open(path, "rb") as f:
                f.seek(start)
                left = length
                while left > 0:
                    chunk = f.read(min(65536, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        p = u.path
        try:
            if p in ("/", "/index.html"):
                return self._file(os.path.join(STATIC, "index.html"), "text/html; charset=utf-8", False)
            if p.startswith("/static/"):
                rel = p[len("/static/"):]
                path = os.path.abspath(os.path.join(STATIC, rel))
                if not path.startswith(os.path.abspath(STATIC) + os.sep):
                    return self._json({"error": "bad path"}, 403)
                return self._file(path, None, False)
            if p.startswith("/media/"):
                parts = p[len("/media/"):].split("/", 1)
                if len(parts) != 2:
                    return self._json({"error": "bad path"}, 400)
                clip, rel = parts
                d = os.path.abspath(clip_dir(clip))
                path = os.path.abspath(os.path.join(d, rel))
                if not path.startswith(d + os.sep):
                    return self._json({"error": "bad path"}, 403)
                return self._file(path)
            if p == "/api/config":
                return self._json(load_cfg())
            if p == "/api/clip":
                return self._json(clip_info((q.get("clip") or [""])[0]))
            if p == "/api/skeleton":
                clip = (q.get("clip") or [""])[0]
                info = clip_info(clip)
                if not info["ref29"]:
                    return self._json({"error": "还没有 ref29，先解析"}, 400)
                import ref_to_skeleton
                payload, _, _, _ = ref_to_skeleton.build_payload(
                    os.path.join(clip_dir(clip), "retarget", clip + "_ref29.csv"),
                    fps=0, fps_out=0, step=1)
                return self._json(payload)
            if p == "/api/task":
                tid = (q.get("id") or [""])[0]
                t = TASKS.get(tid)
                if not t:
                    return self._json({"error": "任务不存在"}, 404)
                since = int((q.get("since") or ["0"])[0])
                return self._json(task_view(t, since))
            if p == "/api/show/status":
                cfg = load_cfg()
                try:
                    st = pub_status(cfg)
                except Exception as e:
                    st = {"error": str(e)}
                return self._json({"pub": st, "deploy": deploy_alive(cfg)})
            return self._json({"error": "not found"}, 404)
        except Exception as e:
            return self._json({"error": "%s: %s" % (type(e).__name__, e)}, 500)

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        p = u.path
        try:
            if p == "/api/upload":
                raw = (q.get("name") or ["video.mp4"])[0]
                n = int(self.headers.get("Content-Length") or 0)
                if n <= 0 or n > 2 * 1024 ** 3:
                    return self._json({"error": "文件为空或超过 2 GB"}, 400)
                ext = os.path.splitext(raw)[1].lower()
                if ext not in VIDEO_EXTS:
                    ext = ".mp4"
                clip = "clip_" + time.strftime("%Y%m%d_%H%M%S")
                d = os.path.join(clip_dir(clip), "capture")
                os.makedirs(d, exist_ok=True)
                path = os.path.join(d, clip + ext)
                left = n
                with open(path, "wb") as f:
                    while left > 0:
                        chunk = self.rfile.read(min(1024 * 1024, left))
                        if not chunk:
                            break
                        f.write(chunk)
                        left -= len(chunk)
                with open(os.path.join(clip_dir(clip), "meta.json"), "w", encoding="utf-8") as f:
                    json.dump({"name": raw, "source": "upload",
                               "time": time.strftime("%Y-%m-%d %H:%M:%S")},
                              f, ensure_ascii=False, indent=2)
                return self._json({"ok": True, "clip": clip, "name": raw, "size": n})
            if p == "/api/config":
                body = self._body()
                cfg = load_cfg()
                for key in ("train", "robot"):
                    if isinstance(body.get(key), dict):
                        cfg["hosts"][key].update(body[key])
                save_cfg(cfg)
                return self._json({"ok": True})
            if p == "/api/parse":
                clip = (self._body().get("clip") or "").strip()
                cfg = load_cfg()
                if not clip:
                    return self._json({"error": "没有片段"}, 400)
                with TASK_LOCK:
                    for t in TASKS.values():
                        if t["kind"] == "parse" and t["status"] == "running":
                            return self._json({"error": "已有解析任务在跑，等它结束"}, 409)
                t = task_new("parse", "解析 " + clip)

                def work():
                    try:
                        parse_work(t, clip, cfg)
                        task_finish(t, 0)
                    except Exception as e:
                        task_line(t, "ERROR %s: %s" % (type(e).__name__, e))
                        task_finish(t, 1)
                threading.Thread(target=work, daemon=True).start()
                return self._json({"ok": True, "task": t["id"], "clip": clip})
            if p == "/api/show":
                body = self._body()
                action = body.get("action") or "precheck"
                clip = (body.get("clip") or "").strip()
                cfg = load_cfg()
                if action == "precheck":
                    return self._json({"checks": precheck(clip, cfg)})
                if action == "start":
                    if not body.get("confirmed"):
                        return self._json({"error": "真机演出需要勾选安全确认"}, 400)
                    return self._json(show_start(clip, cfg))
                if action in ("stop", "estop"):
                    return self._json(show_stop(cfg, estop=(action == "estop")))
                return self._json({"error": "未知 action"}, 400)
            return self._json({"error": "not found"}, 404)
        except Exception as e:
            return self._json({"error": "%s: %s" % (type(e).__name__, e)}, 500)


def main():
    ap = argparse.ArgumentParser(description="视频 → G1 跳舞控制台")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8780)
    a = ap.parse_args()
    os.makedirs(UPLOADS, exist_ok=True)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True
    print("gear-sonic 控制台： http://%s:%d" % (a.host, a.port))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        pub_stop_service()
        srv.server_close()


if __name__ == "__main__":
    main()
