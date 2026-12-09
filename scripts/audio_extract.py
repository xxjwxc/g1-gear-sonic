#!/usr/bin/env python3
"""从片段的 capture 视频里抽出音轨，并写 audio/audio.json + timebase.json。

只做三件事，不碰动作、不碰机器人：
  * ffmpeg 把视频音轨转成 48 kHz 单声道 wav：audio/<clip>.wav
  * ffprobe 读视频/音频时长与帧率，写 timebase.json（音画同步的唯一时间基）
  * 校验 |n_frames/fps - audio_duration|，偏差大只 WARN 不失败（帧数可能是估计值）

用法：
  python scripts/audio_extract.py --clip-dir <片段目录>
  python scripts/audio_extract.py --clip-dir <片段目录> --force       # 重抽
  python scripts/audio_extract.py --clip-dir <片段目录> --check       # 只检查
  python scripts/audio_extract.py --clip-dir <片段目录> --fps 30      # 指定参考帧率

工具查找顺序：--ffmpeg > 环境变量 FFMPEG > PATH；ffprobe 默认取 ffmpeg 同目录。
没有 ffmpeg 时返回 2 并给安装建议，绝不假装抽好了。

timebase.json 字段（下游编排器/对比页只认它）：
  fps              参考动作帧率（Hz）。上传视频默认取视频帧率；参考动作回填后会改。
  n_frames         参考动作帧数。
  duration_s       动作时长（= 音频时长，音画同轴的口径）。
  audio            音轨相对路径（相对片段根目录）。
  audio_duration_s 音轨实际时长（ffprobe）。
  offset_s         音频相对动作 t=0 的偏移（正=音频晚于动作）。默认 0。
  video / video_duration_s / video_fps   原视频信息，供排查。
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".ts")
SAMPLE_RATE = 48000
DURATION_TOL = 0.05          # 50 ms：超过就 WARN（不阻断）


def now():
    import datetime
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            v = json.load(f)
        return v if isinstance(v, dict) else {}
    except Exception:
        return {}


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def find_tool(name, explicit="", sibling_of_ffmpeg=""):
    """按 --ffmpeg > 环境变量 > PATH 找可执行文件；ffprobe 默认取 ffmpeg 同目录。"""
    exe = name + (".exe" if os.name == "nt" else "")
    cands = []
    if explicit:
        cands.append(explicit)
    env = os.environ.get("FFMPEG") if name == "ffmpeg" else os.environ.get("FFPROBE")
    if env:
        cands.append(env)
    if sibling_of_ffmpeg:
        cands.append(os.path.join(os.path.dirname(sibling_of_ffmpeg), exe))
    w = shutil.which(name) or shutil.which(exe)
    if w:
        cands.append(w)
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return ""


def probe(path, ffprobe):
    """ffprobe -show_format -show_streams -print_format json，返回 dict。"""
    cmd = [ffprobe, "-v", "error", "-print_format", "json",
           "-show_format", "-show_streams", path]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=60).stdout
        return json.loads(out or "{}")
    except Exception as e:
        return {"_error": str(e)}


def _float(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _rate(s):
    """'30000/1001' -> 29.97；坏值返回 0。"""
    try:
        if "/" in s:
            a, b = s.split("/", 1)
            b = float(b)
            return float(a) / b if b else 0.0
        return float(s)
    except (TypeError, ValueError):
        return 0.0


def pick_video(clip_dir):
    cap = os.path.join(clip_dir, "capture")
    if not os.path.isdir(cap):
        return ""
    for fn in sorted(os.listdir(cap)):
        if fn.lower().endswith(VIDEO_EXTS) and os.path.isfile(os.path.join(cap, fn)):
            return os.path.join(cap, fn)
    return ""


def stream_of(info, kind):
    for s in info.get("streams") or []:
        if s.get("codec_type") == kind:
            return s
    return {}


def extract(clip_dir, ffmpeg, ffprobe, fps_override=0.0, force=False):
    clip_dir = os.path.abspath(clip_dir)
    clip = os.path.basename(clip_dir.rstrip("/\\"))
    video = pick_video(clip_dir)
    if not video:
        print("[audio] NG  %s 下没有 capture/*.mp4（或 mov/mkv/avi/webm）" % clip_dir)
        return 3

    audio_dir = os.path.join(clip_dir, "audio")
    wav = os.path.join(audio_dir, "%s.wav" % clip)
    rel_wav = "audio/%s.wav" % clip
    tb_path = os.path.join(clip_dir, "timebase.json")
    tb_old = read_json(tb_path)

    if os.path.isfile(wav) and not force:
        print("[audio] 已有 %s，跳过抽取（--force 可重抽）" % rel_wav)
    else:
        os.makedirs(audio_dir, exist_ok=True)
        tmp = wav + ".part.wav"
        cmd = [ffmpeg, "-y", "-i", video, "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
               "-c:a", "pcm_s16le", tmp]
        print("[audio] $ %s" % " ".join('"%s"' % c if " " in c else c for c in cmd))
        r = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        if r.returncode != 0 or not os.path.isfile(tmp):
            err = (r.stderr or "").strip().splitlines()
            tail = " | ".join(err[-3:]) if err else "(无 stderr)"
            if "does not contain any stream" in (r.stderr or "") or \
                    "Output file does not contain any stream" in (r.stderr or ""):
                print("[audio] NG  视频没有音轨（没有可抽取的音频流）。"
                      "请换一段带原声的视频，或用 --music 另配音轨。")
            else:
                print("[audio] NG  ffmpeg 失败：%s" % tail)
            try:
                if os.path.isfile(tmp):
                    os.remove(tmp)
            except OSError:
                pass
            return 3
        os.replace(tmp, wav)

    vinfo = probe(video, ffprobe)
    ainfo = probe(wav, ffprobe)
    vstream = stream_of(vinfo, "video")
    astream = stream_of(ainfo, "audio")
    vdur = _float((vinfo.get("format") or {}).get("duration")) or \
        _float(vstream.get("duration"))
    adur = _float((ainfo.get("format") or {}).get("duration")) or \
        _float(astream.get("duration"))
    vfps = _rate(vstream.get("avg_frame_rate")) or _rate(vstream.get("r_frame_rate"))
    nb = vstream.get("nb_frames")
    try:
        n_video_frames = int(nb)
    except (TypeError, ValueError):
        n_video_frames = int(round(vdur * vfps)) if vfps > 0 else 0

    if adur <= 0.0:
        print("[audio] NG  读不到音频时长（ffprobe 失败：%s）"
              % (ainfo.get("_error") or "未知原因"))
        return 4

    # timebase：参考动作字段优先沿用旧值（例如 video2motion 已回填 30 Hz/497 帧），
    # 否则用视频帧率与帧数作占位。音频时长是硬口径。
    fps = _float(fps_override) or _float(tb_old.get("fps")) or vfps or 30.0
    n_frames = int(tb_old.get("n_frames") or 0) or n_video_frames or \
        int(round(adur * fps))
    tb = dict(tb_old)
    tb.update({
        "clip": clip,
        "fps": round(fps, 6),
        "n_frames": int(n_frames),
        "duration_s": round(adur, 6),
        "audio": rel_wav,
        "audio_duration_s": round(adur, 6),
        "offset_s": round(_float(tb_old.get("offset_s")), 6),
        "video": os.path.relpath(video, clip_dir).replace(os.sep, "/"),
        "video_duration_s": round(vdur, 6),
        "video_fps": round(vfps, 6),
        "updated_at": now(),
    })
    tb.setdefault("created_at", now())
    write_json(tb_path, tb)

    aj = {"file": os.path.relpath(wav, clip_dir).replace(os.sep, "/"),
          "sample_rate": int(astream.get("sample_rate") or SAMPLE_RATE),
          "channels": int(astream.get("channels") or 1),
          "codec": astream.get("codec_name") or "pcm_s16le",
          "duration_s": round(adur, 6),
          "source_video": tb["video"],
          "created_at": now()}
    write_json(os.path.join(audio_dir, "audio.json"), aj)

    drift = (n_frames / fps) - adur if fps > 0 else 0.0
    print("[audio] OK  %s  时长 %.3fs  48kHz/mono  |  timebase fps=%.3f frames=%d "
          "动作时长 %.3fs  offset=%.3fs" %
          (rel_wav, adur, fps, n_frames, n_frames / fps if fps > 0 else 0.0,
           tb["offset_s"]))
    if abs(drift) > DURATION_TOL:
        print("[audio] WARN  |n_frames/fps - audio_duration| = %.3fs > %.2fs；"
              "参考动作回填后请复跑本脚本" % (abs(drift), DURATION_TOL))
    return 0


def check(clip_dir):
    clip_dir = os.path.abspath(clip_dir)
    tb_path = os.path.join(clip_dir, "timebase.json")
    tb = read_json(tb_path)
    if not tb:
        print("[audio] FAIL 缺少 timebase.json：%s" % tb_path)
        return 3
    rel = tb.get("audio") or ""
    wav = os.path.join(clip_dir, *rel.split("/")) if rel else ""
    if not wav or not os.path.isfile(wav):
        print("[audio] FAIL timebase.audio 指向的文件不存在：%s" % (wav or "<空>"))
        return 3
    fps = _float(tb.get("fps"))
    n = int(tb.get("n_frames") or 0)
    adur = _float(tb.get("audio_duration_s")) or _float(tb.get("duration_s"))
    if fps <= 0 or n <= 0 or adur <= 0:
        print("[audio] FAIL timebase 字段不完整：fps=%s n_frames=%s audio_duration=%s"
              % (fps, n, adur))
        return 3
    drift = abs(n / fps - adur)
    state = "PASS" if drift <= DURATION_TOL else "WARN"
    print("[audio] %s clip=%s fps=%.3f frames=%d action=%.3fs audio=%.3fs drift=%.3fs"
          % (state, tb.get("clip", ""), fps, n, n / fps, adur, drift))
    return 0


def main():
    # Windows 控制台/管道默认 GBK，会让中文日志在控制台任务里变乱码
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="抽音轨 + 写 timebase.json")
    ap.add_argument("--clip-dir", required=True, help="片段目录（含 capture/ 视频）")
    ap.add_argument("--ffmpeg", default="", help="ffmpeg 路径（默认 FFMPEG 环境变量或 PATH）")
    ap.add_argument("--ffprobe", default="", help="ffprobe 路径（默认 ffmpeg 同目录或 PATH）")
    ap.add_argument("--fps", type=float, default=0.0, help="参考动作帧率（默认沿用 timebase/视频帧率）")
    ap.add_argument("--force", action="store_true", help="已有 wav 也重抽")
    ap.add_argument("--check", action="store_true", help="只检查 timebase/音轨一致性")
    a = ap.parse_args()

    if a.check:
        return check(a.clip_dir)

    ffmpeg = find_tool("ffmpeg", a.ffmpeg)
    if not ffmpeg:
        print("[audio] NG  找不到 ffmpeg。安装或在配置里指定："
              "Windows 可用 winget install ffmpeg / 下载后把 bin 加进 PATH；"
              "也可 export FFMPEG=/path/to/ffmpeg（ffprobe 会取同目录）。")
        return 2
    ffprobe = find_tool("ffprobe", a.ffprobe, sibling_of_ffmpeg=ffmpeg)
    if not ffprobe:
        print("[audio] NG  找不到 ffprobe（应与 ffmpeg 同目录）。")
        return 2
    return extract(a.clip_dir, ffmpeg, ffprobe, a.fps, a.force)


if __name__ == "__main__":
    sys.exit(main())
