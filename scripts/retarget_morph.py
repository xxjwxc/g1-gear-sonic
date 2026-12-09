#!/usr/bin/env python3
"""重定向后处理开关：骨长匹配 / 腰部去偏置 / 幅值增益，默认全开，可回退。

背景：
1) NewtonPipeline 的 IK 目标是「人体缩放后的关节点 + 固定关节偏移」。
   G1 的实际小臂链（elbow→wrist）只有 0.184 m，而目标小臂含偏移约 0.22 m，
   IK 只能用更直的肘去够目标 → 视频里手肘发僵、动作“不像”。
2) GEM-X 估计出的 SOMA 躯干（Chest 相对 Hips）带常数前倾：test001/719/273
   三段实测目标 pitch 中位数 +10~13°，重定向忠实复现 → 机器人全程微驼背，
   waist pitch 只在 0~22° 之间摆，观感“腰不动/没对齐”。

开关（环境变量）：
  GEAR_RETARGET_MORPH=0        关闭目标空间骨长匹配（**默认开启**）。把四肢
                               目标骨段长度重设为 G1 实际链长（大腿/小腿/
                               上臂/小臂），方向与根不变，手脚端点随之移动。
  GEAR_RETARGET_DEBIAS=0       关闭腰部去偏置（**默认开启**）。对每段片段
                               的 Chest-vs-Hips 目标 pitch 减去中位数（只在
                               初始化帧之后统计与应用），保留动态分量，让
                               机器人先直立再放大动态。回正作用于 Chest 及
                               其子链（双臂）的整个目标子树（位置+姿态刚体
                               旋转），避免只转 Chest 姿态时被胸/手位置目标
                               拉扯、手臂被拧到别的 IK 分支。
  GEAR_RETARGET_AMP=0          关闭幅值增益（**默认开启**）。默认 waist ×1.15、
                               hip ×1.00（仅放大腰部，髋部未单独验证故不动）；
                               GEAR_RETARGET_AMP_WAIST / _HIP 可改。
                               放大后钳制到 MJCF 关节限位内 0.02 rad。

实验数据（719282/273482 全身片段 A/B，根局部对比 SMPL）：
  morph：肘屈曲 MAE 10.2/12.4° → 7.3/8.4°（719282），8.4/9.4° → 6.6/6.4°
         （273482）；手目标误差 5.1–6.3 cm → 3.2–4.0 cm；test001 肘 MAE
         11.9° → 7.4°。
  debias：273 目标 pitch 中位数 +11.6°、与 G1 输出 corr 0.91；去偏置后
         waist pitch 中位数 ≈0、动态幅度保留（p95-p5 不变）。
  amp：  腰 yaw 幅度 +2.6~3.8°，pitch +2~3°；相对去偏置版 dCOM ≤1 cm，
         关节速度峰值不变，钳制后仍在限位内。腰增益 ≥1.30 会顶到 pitch
         限位，不推荐。
只改 ref29 生成侧，不改 NewtonPipeline / 部署侧；关闭开关即回到原行为。
"""
import numpy as np

# 目标空间长度匹配的 G1 实际链长（由 assets/g1/g1_29dof.xml 零位 FK 得到，
# 与 dataio.g1_fk 结果一致），见 chain_lengths()。
_L_THIGH = 0.3061
_L_SHIN = 0.3176
_L_UPPER = 0.1845
_L_FORE = 0.1843

WAIST_DOFS = (12, 13, 14)
HIP_DOFS = (0, 1, 2, 6, 7, 8)


def chain_lengths(xml_path):
    """从 MJCF 零位 FK 重新推导四条链长（用于自检/未来改模型）。"""
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import dataio
    bodies = dataio.load_g1_model(xml_path)
    idx = {b["name"]: i for i, b in enumerate(bodies)}
    P = np.array(dataio.g1_fk(bodies, [0.0] * 29, (0, 0, 0.793), (0, 0, 0, 1)))
    seg = lambda a, b: float(np.linalg.norm(P[idx[a]] - P[idx[b]]))
    return (seg("left_hip_roll_link", "left_knee_link"),
            seg("left_knee_link", "left_ankle_roll_link"),
            seg("left_shoulder_roll_link", "left_elbow_link"),
            seg("left_elbow_link", "left_wrist_yaw_link"))


def _norm(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def length_match(eff, names):
    """eff (F,J,7)：把四肢目标骨段改成 G1 实际长度，方向/根不变。"""
    idx = {n: i for i, n in enumerate(names)}
    out = np.array(eff, copy=True)
    for side in ("Left", "Right"):
        hip = eff[:, idx[side + "Leg"], :3]
        knee = eff[:, idx[side + "Shin"], :3]
        foot = eff[:, idx[side + "Foot"], :3]
        knee2 = hip + _norm(knee - hip) * _L_THIGH
        foot2 = knee2 + _norm(foot - knee) * _L_SHIN
        out[:, idx[side + "Shin"], :3] = knee2
        out[:, idx[side + "Foot"], :3] = foot2

        sho = eff[:, idx[side + "Arm"], :3]
        elb = eff[:, idx[side + "ForeArm"], :3]
        wri = eff[:, idx[side + "Hand"], :3]
        elb2 = sho + _norm(elb - sho) * _L_UPPER
        wri2 = elb2 + _norm(wri - elb) * _L_FORE
        out[:, idx[side + "ForeArm"], :3] = elb2
        out[:, idx[side + "Hand"], :3] = wri2
    return out


def patch_pipeline(pipeline):
    """接管 scaler.compute_effectors_from_buffer；失败返回 False。"""
    scaler = getattr(pipeline, "human_robot_scaler", None)
    if scaler is None or not hasattr(scaler, "compute_effectors_from_buffer"):
        return False
    try:
        names = scaler.effector_names()
    except Exception:
        return False
    orig = scaler.compute_effectors_from_buffer

    def patched(buffer, scale_animation, xform=None):
        if xform is None:
            import warp as wp
            xform = wp.transform_identity()
        eff = orig(buffer, scale_animation, xform)
        return length_match(eff, names)

    scaler.compute_effectors_from_buffer = patched
    return True


# --------------------------------------------------------------------------- #
# 腰部去偏置：Chest-vs-Hips 目标 pitch 去中位数（保留动态分量）
# --------------------------------------------------------------------------- #
def _qmat(q):
    """四元数 (…,4) xyzw → 旋转矩阵 (…,3,3)。"""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[..., 0, 1] = 2.0 * (x * y - z * w)
    R[..., 0, 2] = 2.0 * (x * z + y * w)
    R[..., 1, 0] = 2.0 * (x * y + z * w)
    R[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[..., 1, 2] = 2.0 * (y * z - x * w)
    R[..., 2, 0] = 2.0 * (x * z - y * w)
    R[..., 2, 1] = 2.0 * (y * z + x * w)
    R[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return R


def _mat2quat(R):
    """旋转矩阵 (F,3,3) → 四元数 (F,4) xyzw（逐帧 Shepperd）。"""
    qs = np.empty((len(R), 4), dtype=np.float64)
    for i, m in enumerate(R):
        t = m[0, 0] + m[1, 1] + m[2, 2]
        if t > 0.0:
            s = np.sqrt(t + 1.0) * 2.0
            qs[i] = ((m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s,
                     (m[1, 0] - m[0, 1]) / s, 0.25 * s)
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
            qs[i] = (0.25 * s, (m[0, 1] + m[1, 0]) / s,
                     (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s)
        elif m[1, 1] > m[2, 2]:
            s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
            qs[i] = ((m[0, 1] + m[1, 0]) / s, 0.25 * s,
                     (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s)
        else:
            s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
            qs[i] = ((m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s,
                     0.25 * s, (m[1, 0] - m[0, 1]) / s)
    return qs / np.maximum(np.linalg.norm(qs, axis=1, keepdims=True), 1e-9)


def chest_hips_pitch(eff, names):
    """Chest 相对 Hips 的 pitch（deg，G1 pelvis 系，前倾为正）。

    eff: 缩放后的目标变换 (F, J, 7)；旋转 R_c = R_h · R_rel，
    G1 腰 pitch 轴为骨盆系 y 轴，前倾对应 R_rel·ẑ 的 +x 分量。
    """
    iH = names.index("Hips")
    iC = names.index("Chest")
    Rh = _qmat(eff[:, iH, 3:7])
    Rc = _qmat(eff[:, iC, 3:7])
    E = np.einsum("fji,fjk->fik", Rh, Rc)          # R_rel = R_h^T · R_c
    return np.degrees(np.arcsin(np.clip(E[:, 0, 2], -1.0, 1.0)))


def _subtree(mapped_joints, parents, root):
    """返回 root 及其映射子链的列下标（parents 为 mapped_joints 之父索引）。"""
    idx = {mapped_joints.index(root)}
    changed = True
    while changed:
        changed = False
        for j, p in enumerate(parents):
            if p in idx and j not in idx:
                idx.add(j)
                changed = True
    return sorted(idx)


def debias_upper(eff, hips_i, sub_idx, med_deg, start=0):
    """从第 start 帧起，把 Chest 及双臂目标整体绕骨盆 y 轴回正 med_deg。

    只转 Chest 姿态会让 Chest/手的位置目标与旋转目标互相拉扯（IK 只兑现
    ~40% 回正，且手臂会被拧到别的分支）；因此按刚体旋转整个上身目标子链
    （位置与姿态一起），保持上身内部相对姿态不变。
    """
    out = np.array(eff, copy=True)
    Rh = _qmat(out[start:, hips_i, 3:7])
    a = np.radians(-float(med_deg))
    c, s = np.cos(a), np.sin(a)
    Ry = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    Rw = np.einsum("fij,jk,flk->fil", Rh, Ry, Rh)   # Rh · Ry · Rh^T
    H = out[start:, hips_i, :3]
    for j in sub_idx:
        if j == hips_i:
            continue
        p = out[start:, j, :3] - H
        out[start:, j, :3] = H + np.einsum("fij,fj->fi", Rw, p)
        R = np.einsum("fij,fjk->fik", Rw, _qmat(out[start:, j, 3:7]))
        q2 = _mat2quat(R)
        q1 = out[start:, j, 3:7]
        flip = (q2 * q1).sum(axis=1, keepdims=True) < 0.0
        out[start:, j, 3:7] = np.where(flip, -q2, q2)
    return out


def patch_debias(pipeline, log=None):
    """接管 scaler.compute_effectors_from_buffer，对上身目标去常数前倾。

    中位数只在初始化/稳定帧之后统计（这些帧不参与输出），应用也从其后开始，
    避免把初始化帧的去偏置值带进输出与造成目标跳变。
    """
    scaler = getattr(pipeline, "human_robot_scaler", None)
    if scaler is None or not hasattr(scaler, "compute_effectors_from_buffer"):
        return False
    try:
        names = scaler.effector_names()
    except Exception:
        return False
    if "Chest" not in names or "Hips" not in names:
        return False
    parents = list(getattr(scaler, "mapped_joint_parents", []) or [])
    if len(parents) == len(names):
        sub = _subtree(names, parents, "Chest")
    else:  # 退化：只转 Chest 姿态
        sub = [names.index("Chest")]
    hips_i = names.index("Hips")
    orig = scaler.compute_effectors_from_buffer
    init = (int(getattr(pipeline, "num_initialization_frames", 0) or 0)
            + int(getattr(pipeline, "num_stabilization_frames", 0) or 0))

    def patched(buffer, scale_animation, xform=None):
        if xform is None:
            import warp as wp
            xform = wp.transform_identity()
        eff = orig(buffer, scale_animation, xform)
        pitches = chest_hips_pitch(eff, names)
        n0 = min(init, max(0, len(pitches) - 1))
        core = pitches[n0:] if len(pitches) > n0 else pitches
        med = float(np.median(core))
        if log is not None:
            log("retarget debias：Chest-vs-Hips pitch 中位数 %+.1f°（%d 帧参与；"
                "Chest+双臂目标整体回正，动态保留）" % (med, len(core)))
        return debias_upper(eff, hips_i, sub, med, start=n0)

    scaler.compute_effectors_from_buffer = patched
    return True


# --------------------------------------------------------------------------- #
# 幅值增益（围绕中位数放大，钳制到 MJCF 限位）
# --------------------------------------------------------------------------- #
def amp_post(data, waist_gain=1.15, hip_gain=1.0, xml_path=None):
    """腰/髋中位数增益 + 限位钳制。data (F, 7+29)。默认仅放大腰部。"""
    out = np.array(data, copy=True)
    for j in WAIST_DOFS:
        med = float(np.median(out[:, 7 + j]))
        out[:, 7 + j] = med + waist_gain * (out[:, 7 + j] - med)
    for j in HIP_DOFS:
        med = float(np.median(out[:, 7 + j]))
        out[:, 7 + j] = med + hip_gain * (out[:, 7 + j] - med)
    for j, (lo, hi) in enumerate(dof_limits(xml_path)):
        out[:, 7 + j] = np.clip(out[:, 7 + j], lo + 0.02, hi - 0.02)
    return out.astype(np.float32)


def dof_limits(xml_path=None):
    """29 DoF 的 MJCF 限位，顺序与 ref29/actions 列一致。"""
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import dataio
    if xml_path is None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        xml_path = os.path.join(root, "assets", "g1", "g1_29dof.xml")
    bodies = dataio.load_g1_model(xml_path)
    lims = [(b["range"][0], b["range"][1]) for b in bodies if b.get("joint")]
    if len(lims) != 29:
        raise RuntimeError("G1 MJCF 关节数 %d != 29" % len(lims))
    return lims
