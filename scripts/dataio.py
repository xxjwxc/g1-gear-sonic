#!/usr/bin/env python3
"""动作数据解析与骨架导出（纯标准库，numpy 可选）。

v3 来源：
  * retarget/<clip>_ref29.csv —— 36 列：root_xyz(3) + root_quat_xyzw(4) + dof(29)
  * motion/<clip>_smpl.npz    —— SMPL 关节序列（.15 GEM-X 产物，读取工具保留）

统一输出 `skeleton_payload()`：{joints, parents, bones, fps, frames, ...}，
帧数据按毫米取整以压缩体积，前端直接画火柴人。

自检： python scripts/dataio.py --check <clip_dir>
"""
import argparse
import gzip
import io
import json
import math
import os
import struct
import sys
import zipfile

G1_JOINTS = [
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee",
    "left_ankle_pitch", "left_ankle_roll",
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee",
    "right_ankle_pitch", "right_ankle_roll",
    "waist_yaw", "waist_roll", "waist_pitch",
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
    "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow",
    "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",
]

# --------------------------------------------------------------------------- #
# 基础数学
# --------------------------------------------------------------------------- #
def _eye4():
    return [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]


def mat_mul(a, b):
    out = [0.0] * 16
    for r in range(4):
        for c in range(4):
            out[r * 4 + c] = (a[r * 4] * b[c] + a[r * 4 + 1] * b[4 + c]
                              + a[r * 4 + 2] * b[8 + c] + a[r * 4 + 3] * b[12 + c])
    return out


def mat_trans(x, y, z):
    m = _eye4()
    m[3], m[7], m[11] = x, y, z
    return m


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    m = _eye4()
    m[5], m[6], m[9], m[10] = c, -s, s, c
    return m


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    m = _eye4()
    m[0], m[2], m[8], m[10] = c, s, -s, c
    return m


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    m = _eye4()
    m[0], m[1], m[4], m[5] = c, -s, s, c
    return m


def axis_angle(axis, angle):
    x, y, z = axis
    n = math.sqrt(x * x + y * y + z * z) or 1.0
    x, y, z = x / n, y / n, z / n
    c, s = math.cos(angle), math.sin(angle)
    t = 1.0 - c
    m = _eye4()
    m[0] = t * x * x + c
    m[1] = t * x * y - s * z
    m[2] = t * x * z + s * y
    m[4] = t * x * y + s * z
    m[5] = t * y * y + c
    m[6] = t * y * z - s * x
    m[8] = t * x * z - s * y
    m[9] = t * y * z + s * x
    m[10] = t * z * z + c
    return m


def quat_xyzw_to_mat(q):
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    m = _eye4()
    m[0] = 1 - 2 * (y * y + z * z)
    m[1] = 2 * (x * y - z * w)
    m[2] = 2 * (x * z + y * w)
    m[4] = 2 * (x * y + z * w)
    m[5] = 1 - 2 * (x * x + z * z)
    m[6] = 2 * (y * z - x * w)
    m[8] = 2 * (x * z - y * w)
    m[9] = 2 * (y * z + x * w)
    m[10] = 1 - 2 * (x * x + y * y)
    return m


def mat_pos(m):
    return (m[3], m[7], m[11])


# --------------------------------------------------------------------------- #
# G1 MJCF + FK
# --------------------------------------------------------------------------- #
def load_g1_model(xml_path):
    import xml.etree.ElementTree as ET
    root = ET.parse(xml_path).getroot()
    world = root.find("worldbody")
    if world is None:
        raise RuntimeError("MJCF 缺少 worldbody：%s" % xml_path)
    bodies = []

    def walk(node, parent_name):
        for child in node.findall("body"):
            name = child.get("name") or ("body%d" % len(bodies))
            pos = child.get("pos")
            pos = tuple(float(v) for v in pos.split()) if pos else (0.0, 0.0, 0.0)
            quat = child.get("quat")  # MJCF: w x y z，父坐标系到 body 的朝向偏移
            if quat:
                w, qx, qy, qz = (float(v) for v in quat.split())
                bq = (qx, qy, qz, w)
            else:
                bq = (0.0, 0.0, 0.0, 1.0)
            axis = rng = jn = None
            jt = child.find("joint")
            if jt is not None and (jt.get("type") or "hinge") != "free":
                a = jt.get("axis")
                axis = tuple(float(v) for v in a.split()) if a else (0.0, 0.0, 1.0)
                r = jt.get("range")
                rng = tuple(float(v) for v in r.split()) if r else (-3.14, 3.14)
                jn = jt.get("name")
            bodies.append({
                "name": name, "parent": parent_name, "pos": pos, "quat": bq,
                "axis": axis, "range": rng, "joint": jn,
                "index": len(bodies),
            })
            walk(child, name)

    walk(world, None)
    if not bodies:
        raise RuntimeError("MJCF 里没有解析到 body：%s" % xml_path)
    by_name = {b["name"] for b in bodies}
    for b in bodies:
        if b["parent"] not in by_name:
            b["parent"] = None
    return bodies


def g1_fk(bodies, dof, root_pos=(0.0, 0.0, 0.793), root_quat=(0.0, 0.0, 0.0, 1.0),
          return_matrices=False):
    """给定 29 个铰链角与根位姿，返回各 body 的世界位置（Z-up）。

    return_matrices=True 时改为返回各 body 的 4x4 世界矩阵，供渲染手掌/脚掌朝向。
    """
    jidx = {nm: i for i, nm in enumerate(G1_JOINTS)}
    worlds = {}
    for b in bodies:
        if b["parent"] is None:
            # 根节点的世界位姿完全由轨迹提供（MJCF 里的 pelvis pos 只是默认站高）
            world = mat_mul(mat_trans(*root_pos), quat_xyzw_to_mat(root_quat))
        else:
            parent = worlds.get(b["parent"], _eye4())
            local = mat_mul(mat_trans(*b["pos"]), quat_xyzw_to_mat(b.get("quat") or (0, 0, 0, 1)))
            k = jidx.get((b.get("joint") or "").replace("_joint", ""))
            if b.get("axis") and k is not None:
                ang = dof[k] if k < len(dof) else 0.0
                local = mat_mul(local, axis_angle(b["axis"], ang))
            world = mat_mul(parent, local)
        worlds[b["name"]] = world
    if return_matrices:
        return [worlds[b["name"]] for b in bodies]
    return [mat_pos(worlds[b["name"]]) for b in bodies]


def g1_bones(bodies):
    idx = {b["name"]: i for i, b in enumerate(bodies)}
    bones = []
    for b in bodies:
        if b["parent"] and b["parent"] in idx:
            bones.append((idx[b["parent"]], idx[b["name"]]))
    return bones


# --------------------------------------------------------------------------- #
# 轨迹读取
# --------------------------------------------------------------------------- #
def load_retarget_csv(path):
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            parts = s.replace(";", ",").split(",")
            if len(parts) < 29:
                continue
            try:
                rows.append([float(v) for v in parts])
            except ValueError:
                continue
    root_pos, root_quat, dof = [], [], []
    for r in rows:
        if len(r) >= 36:
            root_pos.append(tuple(r[0:3]))
            root_quat.append(tuple(r[3:7]))
            dof.append(r[7:36])
        else:  # 只有 29 dof
            root_pos.append((0.0, 0.0, 0.793))
            root_quat.append((0.0, 0.0, 0.0, 1.0))
            dof.append(r[:29])
    return {"root_pos": root_pos, "root_quat": root_quat, "dof": dof, "fps": 60.0}


def _read_npy(fp):
    """最小 .npy 读取器：float32/float64/int64，C 序。"""
    import re
    magic = fp.read(6)
    if magic != b"\x93NUMPY":
        raise RuntimeError("不是 .npy")
    major = ord(fp.read(1))
    fp.read(1)
    if major == 1:
        hlen = struct.unpack("<H", fp.read(2))[0]
    else:
        hlen = struct.unpack("<I", fp.read(4))[0]
    header = fp.read(hlen).decode("latin1")
    m = re.search(r"'descr'\s*:\s*'([^']+)'", header)
    dtype = (m.group(1) if m else "f4").lstrip("<>=|")
    m = re.search(r"'shape'\s*:\s*\(([^)]*)\)", header)
    shape = tuple(int(x) for x in m.group(1).split(",") if x.strip()) if m else ()
    m = re.search(r"'fortran_order'\s*:\s*(True|False)", header)
    order = "F" if (m and m.group(1) == "True") else "C"
    total = _prod(shape)
    fmt = {"f4": "f", "f8": "d", "i8": "q", "i4": "i", "u1": "B"}.get(dtype)
    if fmt is None:
        raise RuntimeError("不支持的 dtype: %s" % dtype)
    size = struct.calcsize(fmt)
    raw = fp.read(total * size)
    flat = list(struct.unpack("<%d%s" % (total, fmt), raw))
    if order == "F" and len(shape) > 1:
        # 转 C 序
        import itertools
        nd = len(shape)
        cflat = [0.0] * total
        for i, v in enumerate(flat):
            rem = i
            idx = [0] * nd
            for d in range(nd):
                idx[nd - 1 - d] = (i // _prod(shape[nd - 1 - d + 1:])) % shape[nd - 1 - d]
            pos = 0
            for d in range(nd):
                pos = pos * shape[d] + idx[d]
            cflat[pos] = v
        flat = cflat
    return shape, flat


def _prod(seq):
    out = 1
    for s in seq:
        out *= s
    return out


def _nest(shape, flat):
    if not shape:
        return flat[0]
    if len(shape) == 1:
        return list(flat)
    step = _prod(shape[1:])
    return [_nest(shape[1:], flat[i * step:(i + 1) * step]) for i in range(shape[0])]


def load_npz(path):
    out = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.endswith(".npy"):
                continue
            with z.open(name) as f:
                shape, flat = _read_npy(f)
            key = name[:-4]
            out[key] = _nest(shape, flat) if shape else flat[0]
            out.setdefault("_shape", {})[key] = list(shape)
    fps = out.get("fps")
    if isinstance(fps, list):
        fps = fps[0] if fps else 60.0
    out["_fps"] = float(fps or 60.0)
    return out


# --------------------------------------------------------------------------- #
# 统一骨架载荷
# --------------------------------------------------------------------------- #
def _round_frames(frames, step=1, scale=1000.0):
    """每帧展平成 [x0,y0,z0, x1,y1,z1, ...]，单位毫米。"""
    flat = []
    for i in range(0, len(frames), step):
        row = []
        for p in frames[i]:
            row.append(int(round(p[0] * scale)))
            row.append(int(round(p[1] * scale)))
            row.append(int(round(p[2] * scale)))
        flat.append(row)
    return flat


def _rotate_z(frames, yaw):
    """整体绕 Z 旋转，让机器人正面朝向 +X，方便对比不同片段。"""
    c, s = math.cos(-yaw), math.sin(-yaw)
    out = []
    for fr in frames:
        out.append([(p[0] * c - p[1] * s, p[0] * s + p[1] * c, p[2]) for p in fr])
    return out


def skeleton_payload(stage, clip_dir, g1_xml, step=1, version=""):
    """返回可直接 JSON 的骨架数据；v3 只有 ref29 一种口径。

    version 为空 / 「原始」时读原始 ref29；其余读 retarget/edits/<version>.csv。
    """
    if stage != "ref29":
        raise RuntimeError("只支持 ref29 骨架（v3 不再生成 %s）" % stage)
    # ref29 只有可视化口径：复用 ref_to_skeleton（它反过来 import dataio，
    # 这里延迟导入，避免模块初始化期循环）
    import ref_to_skeleton as r2s
    return r2s.payload_from_clip(clip_dir, g1_xml, step, version=version)


def cache_path(cache_root, clip, stage, version=""):
    version = (version or "").strip()
    if not version or version == "原始":
        return os.path.join(cache_root, "%s-%s.json.gz" % (clip, stage))
    import hashlib
    tag = hashlib.md5(version.encode("utf-8")).hexdigest()[:10]
    return os.path.join(cache_root, "%s-%s-v%s.json.gz" % (clip, stage, tag))


def load_or_build(cache_root, clip, clip_dir, g1_xml, stage, step=1, force=False,
                  version=""):
    cp = cache_path(cache_root, clip, stage, version)
    if not force and os.path.exists(cp):
        try:
            with gzip.open(cp, "rt", encoding="utf-8") as f:
                payload = json.load(f)
            # 旧缓存没有 extremities（手/脚朝向），ref29 一律重建，保证网页能画手脚
            if stage != "ref29" or "extremities" in payload:
                return payload
        except Exception:
            pass
    payload = skeleton_payload(stage, clip_dir, g1_xml, step, version=version)
    os.makedirs(os.path.dirname(cp), exist_ok=True)
    tmp = cp + ".tmp"
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    os.replace(tmp, cp)
    return payload


def motion_stats(clip_dir):
    """ref29 概览指标：帧数、时长、根位移。"""
    clip = os.path.basename(clip_dir)
    p = os.path.join(clip_dir, "retarget", clip + "_ref29.csv")
    if not os.path.exists(p):
        raise RuntimeError("缺少 retarget/%s_ref29.csv" % clip)
    traj = load_retarget_csv(p)
    fps = 30.0
    try:
        with open(os.path.join(clip_dir, "timebase.json"), encoding="utf-8") as f:
            fps = float(json.load(f).get("fps") or fps)
    except Exception:
        pass
    rp = traj["root_pos"]
    dist = sum(math.dist(a, b) for a, b in zip(rp, rp[1:]))
    return {"frames": len(rp), "fps": fps,
            "duration": round(len(rp) / fps, 2) if fps > 0 else 0.0,
            "root_dist": round(dist, 2)}


def _check(clip_dir):
    clip = os.path.basename(os.path.normpath(clip_dir))
    print("clip:", clip)
    g1xml = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "assets", "g1", "g1_29dof.xml")
    bodies = load_g1_model(g1xml)
    print("  g1 bodies:", len(bodies), "bones:", len(g1_bones(bodies)))
    rcsv = os.path.join(clip_dir, "retarget", clip + "_ref29.csv")
    if not os.path.isfile(rcsv):
        print("  [FAIL] 缺 retarget/%s_ref29.csv：先跑「视频 → 参考动作」" % clip)
        return
    traj = load_retarget_csv(rcsv)
    fr = g1_fk(bodies, traj["dof"][0], traj["root_pos"][0], traj["root_quat"][0])
    print("  ref29: %d frames @ %.1ffps" % (len(traj["dof"]), traj["fps"]))
    print("  g1 frame0 z range: %.2f..%.2f (期望 ~0.03..1.1)" %
          (min(p[2] for p in fr), max(p[2] for p in fr)))
    print("  stats:", motion_stats(clip_dir))
    print("OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("clip_dir", nargs="?")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.clip_dir:
        _check(a.clip_dir)
    else:
        ap.print_help()
