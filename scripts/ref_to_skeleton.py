#!/usr/bin/env python3
"""29 维参考动作 CSV → Skel3D 骨架载荷（G1 MJCF FK，毫米整数帧）。

ref29.csv 是舞曲参考动作的「可视化/对比/仿真回放」口径（30 Hz，
`retarget/<clip>_ref29.csv`），永远不喂 v3、也不直接进 PD：
  * 36 列：root_xyz(3) + root_quat_xyzw(4) + 29 dof（与数据集重定向产物同格式）
  * 29 列：只有 dof，根节点固定在 G1 骨盆默认高度
  * `#` 注释行与不可解析行自动跳过

产物与 dataio.skeleton_payload() 的载荷完全同构：
  {stage, joints, parents, bones, fps, total_frames, step, frames[][3*J]}

用法：
  python scripts/ref_to_skeleton.py --csv <ref29.csv>                 # 只体检
  python scripts/ref_to_skeleton.py --csv <ref29.csv> --out skel.json # 写载荷
  python scripts/ref_to_skeleton.py --csv <ref29.csv> --resample 50   # 重采样后输出
  python scripts/ref_to_skeleton.py --check <clip_dir>                # 体检片段的 ref29

退出码：0 通过；2 参数/工具错误；3 数据缺失或校验失败。
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataio  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_XML = os.path.join(ROOT, "assets", "g1", "g1_29dof.xml")
DOF_LIMIT = 3.2          # 与薄桥 RefGate 同一口径：超过即视为异常参考
JITTER_WARN = 0.9        # 单帧单关节变化 > 0.9 rad 时 WARN（快速舞蹈动作约 0.3~0.5）


def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            v = json.load(f)
        return v if isinstance(v, dict) else {}
    except Exception:
        return {}


def clip_fps(clip_dir, default=30.0):
    """timebase.json 里的参考 fps；没有/不合理就用 default。"""
    tb = _read_json(os.path.join(clip_dir, "timebase.json"))
    try:
        fps = float(tb.get("fps") or 0)
    except (TypeError, ValueError):
        fps = 0.0
    return fps if 5.0 <= fps <= 240.0 else default


def load_csv(path):
    """读 ref29 CSV；返回 (traj, n_rows)。根缺失时填默认站姿。"""
    if not os.path.isfile(path):
        raise RuntimeError("找不到参考 CSV：%s" % path)
    traj = dataio.load_retarget_csv(path)
    n = len(traj["dof"])
    if n < 2:
        raise RuntimeError("参考 CSV 有效帧不足 2 帧（%s）：列数需 >=29，且不能全是表头/注释" % path)
    return traj, n


def _lerp(a, b, t):
    return a + (b - a) * t


def _nlerp_q(a, b, t):
    """四元数最近路径线性插值（可视化够用，不做严格 slerp）。"""
    d = sum(x * y for x, y in zip(a, b))
    if d < 0:
        b = tuple(-x for x in b)
    q = tuple(_lerp(x, y, t) for x, y in zip(a, b))
    n = math.sqrt(sum(x * x for x in q)) or 1.0
    return tuple(x / n for x in q)


def resample(traj, fps_in, fps_out):
    """线性重采样；输出帧时刻 j/fps_out 覆盖 [0, (n-1)/fps_in]。"""
    if abs(fps_out - fps_in) < 1e-9:
        return traj
    n = len(traj["dof"])
    dur = (n - 1) / fps_in
    m = max(2, int(round(dur * fps_out)) + 1)
    rp, rq, dof = [], [], []
    for j in range(m):
        x = (j / fps_out) * fps_in
        i0 = min(int(math.floor(x)), n - 1)
        i1 = min(i0 + 1, n - 1)
        t = x - i0
        rp.append(tuple(_lerp(a, b, t) for a, b in zip(traj["root_pos"][i0], traj["root_pos"][i1])))
        rq.append(_nlerp_q(traj["root_quat"][i0], traj["root_quat"][i1], t))
        dof.append([_lerp(a, b, t) for a, b in zip(traj["dof"][i0], traj["dof"][i1])])
    return {"root_pos": rp, "root_quat": rq, "dof": dof, "fps": fps_out}


EXT_LINKS = ("left_wrist_yaw_link", "right_wrist_yaw_link",
             "left_ankle_roll_link", "right_ankle_roll_link")


def fk_frames(traj, g1_xml):
    bodies = dataio.load_g1_model(g1_xml)
    idx = {b["name"]: i for i, b in enumerate(bodies)}
    lids = [idx[nm] for nm in EXT_LINKS]
    frames, oris = [], []
    for d, rp, rq in zip(traj["dof"], traj["root_pos"], traj["root_quat"]):
        Ms = dataio.g1_fk(bodies, d, rp, rq, return_matrices=True)
        frames.append([(m[3], m[7], m[11]) for m in Ms])
        row = []
        for i in lids:
            m = Ms[i]
            # 每个终端链接 6 个数：局部 x̂（手指/脚尖方向）+ 局部 ŷ（掌法向）
            row.extend([m[0], m[4], m[8], m[1], m[5], m[9]])
        oris.append(row)
    # 与 skeleton_payload 的重定向口径一致：按首帧朝向摆正到 +X
    try:
        q0 = traj["root_quat"][0]
        yaw0 = 2.0 * math.atan2(q0[2], q0[3])
    except Exception:
        yaw0 = 0.0
    if abs(yaw0) > 0.05:
        frames = dataio._rotate_z(frames, yaw0)
        c, s = math.cos(-yaw0), math.sin(-yaw0)
        rot = []
        for row in oris:
            out = []
            for k in range(0, len(row), 3):
                vx, vy, vz = row[k], row[k + 1], row[k + 2]
                out.extend([vx * c - vy * s, vx * s + vy * c, vz])
            rot.append(out)
        oris = rot
    return bodies, frames, oris


def _payload_of(traj, g1_xml, fps_use, step, csv_name):
    traj["fps"] = fps_use   # load_retarget_csv 的 fps 是数据集占位 60，这里必须覆盖
    bodies, frames, oris = fk_frames(traj, g1_xml)
    names = [b["name"] for b in bodies]
    idx = {nm: i for i, nm in enumerate(names)}
    return {
        "stage": "ref29",
        "source": "ref29",
        "csv": csv_name,
        "joints": names,
        "parents": [(-1 if b["parent"] is None else idx[b["parent"]]) for b in bodies],
        "bones": dataio.g1_bones(bodies),
        "fps": round(fps_use, 6),
        "total_frames": len(frames),
        "step": step,
        "frames": dataio._round_frames(frames, step),
        # 手/脚板绘制用的终端链接朝向（x̂+ŷ 各 3 分量），与 frames 同步抽帧
        "extremities": {"links": list(EXT_LINKS),
                        "frames": [[round(v, 4) for v in row] for row in oris[::step]]},
    }


def build_payload(csv_path, g1_xml=DEFAULT_XML, fps=0.0, fps_out=0.0, step=1):
    """CSV → Skel3D 载荷。fps=0 取 timebase（若 CSV 在片段目录内），否则 30。"""
    traj, n = load_csv(csv_path)
    fps_in = fps or clip_fps(os.path.dirname(os.path.dirname(os.path.abspath(csv_path))))
    fps_use = fps_out or fps_in
    traj = resample(traj, fps_in, fps_use)
    payload = _payload_of(traj, g1_xml, fps_use, step, os.path.basename(csv_path))
    return payload, traj, n, fps_in


def payload_from_rows(rows, g1_xml=DEFAULT_XML, fps=30.0, step=1, csv_name=""):
    """36 列内存行（编辑器预览）→ 骨架载荷，与 skeleton_payload 同构。"""
    traj = {"root_pos": [tuple(r[0:3]) for r in rows],
            "root_quat": [tuple(r[3:7]) for r in rows],
            "dof": [list(r[7:36]) for r in rows],
            "fps": fps}
    if len(traj["dof"]) < 2:
        raise RuntimeError("参考动作不足 2 帧")
    return _payload_of(traj, g1_xml, fps, step, csv_name)


def _jitter(traj):
    """相邻帧单关节角变化的最大值（rad）与根位移最大值（m）。"""
    dmax, rmax = 0.0, 0.0
    for a, b in zip(traj["dof"], traj["dof"][1:]):
        dmax = max(dmax, max(abs(x - y) for x, y in zip(a, b)))
    for a, b in zip(traj["root_pos"], traj["root_pos"][1:]):
        rmax = max(rmax, math.dist(a, b))
    return dmax, rmax


def check(payload, traj, fps_in, n_in):
    """体检：帧数、有限值、关节幅度、跳变。返回 (ok, lines)。"""
    lines, ok = [], True
    n_out = len(traj["dof"])
    dur_in = (n_in - 1) / fps_in if fps_in > 0 else 0.0
    dur_out = (n_out - 1) / traj["fps"] if traj["fps"] > 0 else 0.0
    lines.append("输入 %d 帧 @ %.3f Hz（%.3f s）→ FK %d 帧 @ %.3f Hz（%.3f s）· %d body"
                 % (n_in, fps_in, dur_in, payload["total_frames"], traj["fps"], dur_out,
                    len(payload["joints"])))
    bad = 0
    vmax = 0.0
    for row in traj["dof"]:
        for v in row:
            if not math.isfinite(v):
                bad += 1
            else:
                vmax = max(vmax, abs(v))
    if bad:
        ok = False
        lines.append("[FAIL] dof 里出现 %d 个非有限值（NaN/Inf）" % bad)
    if vmax > DOF_LIMIT:
        ok = False
        lines.append("[FAIL] 关节角峰值 %.2f rad 超出 RefGate 口径 ±%.1f rad" % (vmax, DOF_LIMIT))
    else:
        lines.append("[ OK ] 关节角峰值 %.2f rad（限 ±%.1f）" % (vmax, DOF_LIMIT))
    dmax, rmax = _jitter(traj)
    if dmax > JITTER_WARN:
        lines.append("[WARN] 相邻帧单关节最大变化 %.2f rad（>%.1f）：可能有跳变/丢帧" % (dmax, JITTER_WARN))
    else:
        lines.append("[ OK ] 相邻帧单关节最大变化 %.2f rad，根位移 %.3f m/帧" % (dmax, rmax))
    if payload["frames"]:
        zs = payload["frames"][0][2::3]
        lines.append("[ OK ] 首帧高度范围 %.2f..%.2f m" % (min(zs) / 1000.0, max(zs) / 1000.0))
    return ok, lines


def version_csv(clip_dir, version=""):
    """版本名 → CSV 路径（空/原始 = 原始 ref29；其余 = retarget/edits/<名>.csv）。"""
    clip = os.path.basename(os.path.normpath(clip_dir))
    version = (version or "").strip()
    if not version or version == "原始":
        return os.path.join(clip_dir, "retarget", "%s_ref29.csv" % clip)
    p = os.path.join(clip_dir, "retarget", "edits", version + ".csv")
    if not os.path.isfile(p):
        raise RuntimeError("版本不存在：%s" % version)
    return p


def payload_from_clip(clip_dir, g1_xml, step=1, version=""):
    """console 用：读片段原始或编辑版本的 ref29 → 载荷。"""
    csvp = version_csv(clip_dir, version)
    if not os.path.isfile(csvp):
        clip = os.path.basename(os.path.normpath(clip_dir))
        raise RuntimeError("缺少 retarget/%s_ref29.csv：先在「动作提取 → 视频→参考动作」生成" % clip)
    payload, _traj, _n, _fps = build_payload(csvp, g1_xml, fps=0.0, step=step)
    return payload


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="ref29 CSV → Skel3D 骨架载荷（G1 FK）")
    ap.add_argument("--csv", default="", help="ref29 CSV 路径")
    ap.add_argument("--check", default="", metavar="CLIP_DIR",
                    help="体检片段目录里的 retarget/<clip>_ref29.csv")
    ap.add_argument("--g1", default=DEFAULT_XML, help="G1 MJCF 路径")
    ap.add_argument("--fps", type=float, default=0.0, help="输入帧率（默认取 timebase，其次 30）")
    ap.add_argument("--resample", type=float, default=0.0, metavar="HZ",
                    help="重采样到该帧率（如 50）")
    ap.add_argument("--step", type=int, default=1, help="抽帧步长（骨架预览降采样）")
    ap.add_argument("--out", default="", help="输出载荷 JSON（省略则只体检）")
    a = ap.parse_args()

    csvp = a.csv
    if a.check:
        clip_dir = os.path.abspath(a.check)
        clip = os.path.basename(clip_dir.rstrip("/\\"))
        csvp = os.path.join(clip_dir, "retarget", "%s_ref29.csv" % clip)
    if not csvp:
        ap.print_help()
        return 2

    try:
        payload, traj, n_in, fps_in = build_payload(
            csvp, a.g1, fps=a.fps, fps_out=a.resample, step=max(1, a.step))
    except RuntimeError as e:
        print("[ref29] FAIL %s" % e)
        return 3

    ok, lines = check(payload, traj, fps_in, n_in)
    print("[ref29] %s" % os.path.abspath(csvp))
    for ln in lines:
        print("  " + ln)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))
        print("  wrote %s（%.1f KB）" % (a.out, os.path.getsize(a.out) / 1024.0))
    print("RESULT", "PASS" if ok else "FAIL")
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
