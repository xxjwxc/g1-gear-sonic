#!/usr/bin/env python3
"""接触感知脚部锁定 + 腿长比例补偿（目标空间后处理，默认开，可一键回退）。

背景（test001 实测）：
  * G1 实际腿链 hip_roll→ankle_roll = 0.3061 + 0.3176 = 0.6237 m；上游
    scaler 按髋 0.774 / 腿 0.812 缩放人体目标，接近直立的参考帧目标腿长
    超过 G1 可达链长 → IK 只能伸直腿/丢目标，脚底穿地（靶面中位 -2.6cm，
    输出 -3.5cm），支撑段脚底横向漂移 5–8 cm/s。
  * 滑移主要来自重定向后的目标漂移，不是参考本身：SMPL 接触段稳定。

做法（只改 eff 目标，IK 仍由上游 NewtonPipeline / FeetStabilizer 解算）：
  1) 接触检测：用参考 SMPL 的踝/脚尖高度（地面取每帧较低脚的 5% 分位，
     抗少量下探帧）+ 竖直/水平速度阈值（水平门限只锁真正踩住的脚，低空
     拖步/过渡不锁，避免把参考里本来就有的挪步钉死），合并 ≤max_gap 的
     间隙、丢弃 <min_len 的段。不用目标脚高检测，避免穿地偏置误判。
  2) foot-lock：支撑段把 G1 脚目标 xy 锚定在段首几帧中值；z 按 G1 脚底
     四个碰撞球（ankle_roll_link 系，r=0.005，见 assets/g1/g1_29dof.xml）
     最低点落到地面 z=0 —— 这同时完成踝高/腿长比例补偿的第一步（脚底
     贴地而不是随缩放误差沉入地下）。首尾 ramp 帧线性过渡，释放发生在
     抬脚之后。
  3) 根高补偿（每片自适应、带符号）：缩放器按人体身高比例放根，但 G1
     腿链是固定长度，人体偏矮/腿偏短时根高低于 G1 站高，baseline 靠脚
     沉入地下掩盖；反之脚整体悬空。锁定前按该片支撑帧脚底高度的 p5 求
     δ = -p5：p5<0 时 δ>0 整体上移，p5>0 时 δ<0 整体下移（限幅）。
     上移额外限制在「支撑帧中位高度 +3cm」内，少数深踩/下探帧不会把
     整片抬飞；把 pelvis 在内的全部目标整体平移 δ，再锁脚——脚回到
     地面且不用屈膝。
     跳跃/俯冲帧不进支撑集，p5 本身也抗少量异常帧。
  4) 腿长比例补偿：锁定后若 hip→ankle 目标距离超过 G1 实际链长（留
     margin），把除双脚外的所有目标整体下移所需量（9 帧滑动平均、峰值
     限幅），机器人用屈膝换取脚贴地，而不是让 IK 把腿拉直/脚离地。

开关（环境变量）：
  GEAR_RETARGET_FOOTLOCK=0        关闭（默认开启），一键回退原行为。
  GEAR_RETARGET_FOOTLOCK_H=0.025  接触高度阈值（m，SMPL 踝/脚尖，共享地面）
  GEAR_RETARGET_FOOTLOCK_V=0.4    接触竖直速度阈值（m/s）
  GEAR_RETARGET_FOOTLOCK_HV=0.25  接触水平速度阈值（m/s，SMPL 踝）
  GEAR_RETARGET_FOOTLOCK_DROP=0.12 骨盆补偿最大下沉（m）
  GEAR_RETARGET_FOOTLOCK_LIFT=0   关闭根高补偿（默认开启；锁脚仍生效）
  GEAR_RETARGET_FOOTLOCK_LIFT_MAX=0.15 根高补偿幅度上限（m，上/下同限）
  GEAR_RETARGET_FOOTLOCK_LIFT_PCT=5    支撑帧脚底分位（%），δ=-p5（带符号）

失败/无 SMPL 关节时 patch_pipeline 返回 False，主链路按原行为继续。
"""
import math
import os

import numpy as np

# G1 实际腿链（与 retarget_morph._L_THIGH/_L_SHIN、MJCF 零位 FK 一致）
_L_THIGH = 0.3061
_L_SHIN = 0.3176
_CHAIN = _L_THIGH + _L_SHIN

# MJCF ankle_roll_link 的 4 个脚底碰撞球（局部坐标）与半径
_SOLE_OFFSETS = np.array([[-0.05, 0.025, -0.03], [-0.05, -0.025, -0.03],
                          [0.12, 0.03, -0.03], [0.12, -0.03, -0.03]], dtype=np.float64)
_SOLE_R = 0.005

# SMPL-24 关节号（v3 口径：踝 7/8，脚尖 10/11）
SMPL_FOOT = {"Left": (7, 10), "Right": (8, 11)}
SIDE_NAMES = {"Left": ("LeftFoot", "LeftLeg"), "Right": ("RightFoot", "RightLeg")}


def _env_float(name, default):
    try:
        v = os.environ.get(name)
        return float(v) if v not in (None, "") else float(default)
    except (TypeError, ValueError):
        return float(default)


def _qmat(q):
    """四元数 (...,4) xyzw → 旋转矩阵 (...,3,3)。"""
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


def sole_bottom_z(foot_tf):
    """脚目标 (...,7) 的脚底最低点相对踝原点的 z 偏移（含球半径）。"""
    R = _qmat(foot_tf[..., 3:7])
    z = np.einsum("...ij,kj->...ki", R, _SOLE_OFFSETS)[..., 2] - _SOLE_R
    return z.min(axis=-1)


def sole_world_z(foot_tf):
    """脚目标 (...,7) 的脚底最低点世界 z（目标空间，地面 z=0）。"""
    return foot_tf[..., 2] + sole_bottom_z(foot_tf)


def _segments(mask, min_len=4, max_gap=3):
    """布尔序列 → [(a,b)]（闭区间）：先合并 ≤max_gap 的空隙，再丢弃短段。"""
    m = np.asarray(mask, dtype=bool).copy()
    i, n = 0, len(m)
    while i < n:
        if not m[i]:
            j = i
            while j < n and not m[j]:
                j += 1
            if i > 0 and j < n and (j - i) <= max_gap:
                m[i:j] = True
            i = j
        else:
            i += 1
    segs = []
    i = 0
    while i < n:
        if m[i]:
            j = i
            while j < n and m[j]:
                j += 1
            if j - i >= min_len:
                segs.append((i, j - 1))
            i = j
        else:
            i += 1
    kept = np.zeros(n, dtype=bool)
    for a, b in segs:
        kept[a:b + 1] = True
    return segs, kept


def contact_masks(smpl_joints, fps, height=0.025, speed=0.4, h_speed=0.25,
                  min_len=4, max_gap=3):
    """从参考 SMPL 关节检测每只脚的支撑段。

    smpl_joints: (F,24,3)，z-up、根局部坐标系（脚在 z≈-0.9）。
    地面 = 每帧「较低脚」高度的 5% 分位（抗少量下探帧）。支撑判据：
      * 脚（踝/脚尖较低者）离地 < height；
      * 竖直速度 < speed；
      * 踝水平速度 < h_speed —— 真正踩住的行；低空过渡/拖步不锁，
        否则会把参考里本来就有的挪步也钉死。
    合并 ≤max_gap 的间隙、丢弃 <min_len 的段。
    """
    S = np.asarray(smpl_joints, dtype=np.float64)
    if S.ndim != 3 or S.shape[1] < 12 or S.shape[2] != 3:
        raise ValueError("SMPL 关节形状异常：%s（期望 (F,24,3)）" % (S.shape,))
    h = {}
    # 地面 = 每帧「较低那只脚」高度的 5% 分位：比全局最小值稳，
    # 少量跳/落地帧的脚部下探不会把整段接触判据抬高。
    lower = np.full(len(S), np.inf)
    for side, (ank, toe) in SMPL_FOOT.items():
        lower = np.minimum(lower, np.minimum(S[:, ank, 2], S[:, toe, 2]))
    floor = float(np.percentile(lower, 5))
    out, segs = {}, {}
    for side, (ank, toe) in SMPL_FOOT.items():
        hh = np.minimum(S[:, ank, 2], S[:, toe, 2]) - floor
        vh = np.abs(np.gradient(hh)) * float(fps)
        vxy = np.linalg.norm(np.gradient(S[:, ank, :2], axis=0), axis=1) * float(fps)
        mask = (hh < height) & (vh < speed) & (vxy < h_speed) & np.isfinite(hh)
        sg, cleaned = _segments(mask, min_len=min_len, max_gap=max_gap)
        out[side] = cleaned
        segs[side] = sg
        h[side] = hh
    return out, segs


def root_lift(eff, names, masks, offset, pct=5.0, min_d=0.005, max_d=0.15):
    """每片自适应、带符号的根高补偿：把全部目标（含 pelvis）整体平移 δ。

    δ = -p5(每帧较低脚的脚底目标 z)，只统计至少一只脚处于支撑的帧
    （SMPL 接触掩码），跳跃/俯冲等腾空帧不参与。p5<0（脚整体偏低）时
    δ>0 上移；p5>0（脚整体偏高/悬空）时 δ<0 下移。上移再限制在
    「支撑帧中位高度 +3cm」内（med+3cm），防少量深踩帧把整片抬飞。
    |δ| 限幅 max_d；|δ| < min_d 视为无需补偿（不动）。
    返回 (新 eff, δ(m, 未触发为 0), 统计 dict)。
    """
    out = np.array(eff, copy=True)
    F = out.shape[0]
    li, ri = names.index("LeftFoot"), names.index("RightFoot")
    sw = np.minimum(sole_world_z(out[:, li, :]), sole_world_z(out[:, ri, :]))
    n = min(F - offset, len(masks["Left"]), len(masks["Right"]))
    stats = {"p5_cm": 0.0, "median_cm": 0.0, "delta_cm": 0.0,
             "eff_cm": 0.0, "triggered": False, "frames_used": 0,
             "clipped": False, "capped": False}
    if n < 8:
        return out, 0.0, stats
    sel = np.asarray(masks["Left"][:n]) | np.asarray(masks["Right"][:n])
    idx = np.nonzero(sel)[0]
    if len(idx) < 8:  # 支撑帧太少：宁可不补偿，避免被个别帧带飞
        return out, 0.0, stats
    vals = sw[idx + offset]
    p5 = float(np.percentile(vals, float(pct)))
    med = float(np.median(vals))
    delta = -p5
    stats["p5_cm"] = p5 * 100.0
    stats["median_cm"] = med * 100.0
    stats["frames_used"] = int(len(idx))
    # 稳健上限：上移不超过「支撑帧中位 +3cm」，少数深踩帧不把整片抬飞；
    # 负 δ（脚悬空整体下移）天然不超过中位量级，无需额外截断。
    cap = max(0.0, -med + 0.03)
    if delta > cap:
        delta = cap
        stats["capped"] = True
    if abs(delta) > max_d:
        delta = math.copysign(float(max_d), delta)
        stats["clipped"] = True
    stats["eff_cm"] = delta * 100.0
    if abs(delta) < min_d:
        return out, 0.0, stats
    out[..., 2] += delta  # 含 pelvis 与全部非脚目标，上半身相对姿态不变
    stats["delta_cm"] = delta * 100.0
    stats["triggered"] = True
    return out, delta, stats


def foot_lock(eff, names, masks, offset, ramp=4, release=4,
              dz_min=-0.15, dz_max=0.12, max_xy=0.15):
    """支撑段脚目标 xy 锚定 + 脚底落到 z=0；首尾 ramp 过渡。

    eff: (F,J,7) 目标空间；offset: 初始化+稳定帧数（SMPL 第 0 帧在 eff 的
    下标）；masks: {side: (F_smpl,) bool}。返回 (新 eff, 统计 dict)。
    dz_min 与根高补偿上限（0.15m）对齐：抬升后要能把脚压回地面，
    压回造成的腿链超长交给 reach_drop 下放骨盆。
    """
    out = np.array(eff, copy=True)
    F, J = out.shape[0], out.shape[1]
    stats = {"locked_frames": {}, "segments": {}, "xy_mean_cm": {},
             "xy_max_cm": {}, "dz_min_cm": {}, "dz_max_cm": {}}

    def _write(side, t0, t1, anchor, w):
        """把 [t0,t1) 的脚目标向 anchor+贴地目标过渡，权重 w（可广播）。"""
        fi = names.index(SIDE_NAMES[side][0])
        p = out[t0:t1, fi, :3]
        gz = -sole_bottom_z(out[t0:t1, fi, :])
        dz = np.clip(gz - p[:, 2], dz_min, dz_max)
        cx, cy = anchor[0] - p[:, 0], anchor[1] - p[:, 1]
        n = np.maximum(np.hypot(cx, cy), 1e-9)
        cap = np.minimum(1.0, max_xy / n)   # 单帧横向修正上限，防极端漂移
        p[:, 0] += cx * cap * w
        p[:, 1] += cy * cap * w
        p[:, 2] += dz * w
        out[t0:t1, fi, :3] = p
        return np.abs(anchor[0] - p[:, 0]), np.abs(anchor[1] - p[:, 1]), dz

    for side in ("Left", "Right"):
        fi = names.index(SIDE_NAMES[side][0])
        sg = _segments(masks[side], min_len=1, max_gap=0)[0]  # 已清洗，直接用段
        n_locked = 0
        xy = []
        dz = []
        for sa, sb in sg:
            ea, eb = sa + offset, sb + offset
            if ea >= F:
                continue
            eb = min(eb, F - 1)
            m = eb - ea + 1
            if m < 2:
                continue
            p0 = np.array(out[ea:min(ea + 4, eb + 1), fi, :2])
            anchor = np.median(p0, axis=0)
            # 段内：ramp-in（前 ramp 帧权重 k/(ramp+1)，其余 1）
            w = np.ones(m)
            r = min(ramp, m)
            w[:r] = np.arange(1, r + 1) / float(ramp + 1)
            orig = np.array(out[ea:eb + 1, fi, :3])
            _, _, d = _write(side, ea, eb + 1, anchor, w)
            xy.append(np.linalg.norm(orig[:, :2] - anchor, axis=1))
            dz.append(d)
            n_locked += m
            # 释放：段后 release 帧权重递减到 0（此时脚已在抬脚/腾空侧）
            m2 = min(release, F - 1 - eb)
            if m2 > 0:
                wr = 1.0 - np.arange(1, m2 + 1) / float(release + 1)
                _write(side, eb + 1, eb + 1 + m2, anchor, wr)
        stats["locked_frames"][side] = n_locked
        stats["segments"][side] = len(sg)
        if xy:
            a = np.concatenate(xy)
            stats["xy_mean_cm"][side] = float(np.mean(a) * 100)
            stats["xy_max_cm"][side] = float(np.max(a) * 100)
        if dz:
            d = np.concatenate(dz)
            stats["dz_min_cm"][side] = float(np.min(d) * 100)
            stats["dz_max_cm"][side] = float(np.max(d) * 100)
    return out, stats


def floor_clamp(eff, names, tol=-0.01, smooth=3):
    """脚底不得穿地：sole < tol 的帧把脚目标 z 抬到 sole=tol（默认容差 -1cm）。

    锁定段 sole≈0 不受影响；这里主要修腾空/过渡帧里脚掌下压导致的目标穿地
    （test001 有 19–23% 的非接触帧脚底低于 -2cm，最深 -8.3cm）。
    抬升量做 smooth 帧滑动平均，避免脚掌角度噪声造成的 z 抖动。
    """
    out = np.array(eff, copy=True)
    stats = {"frames": 0, "max_cm": 0.0}
    for nm in ("LeftFoot", "RightFoot"):
        fi = names.index(nm)
        sw = sole_world_z(out[:, fi, :])
        lift = np.maximum(tol - sw, 0.0)
        if smooth and smooth > 1:
            k = int(smooth)
            lift = np.convolve(np.pad(lift, k // 2, mode="edge"),
                               np.ones(k) / k, mode="valid")
        out[:, fi, 2] += lift
        n = int(np.sum(lift > 0.001))
        stats["frames"] += n
        stats["max_cm"] = max(stats["max_cm"], float(lift.max() * 100))
    return out, stats


def reach_drop(eff, names, masks, offset, chain=_CHAIN, margin=0.005,
               max_drop=0.12, smooth=9):
    """锁定脚后若 hip→ankle 超过 G1 链长，把除双脚外的目标整体下移。

    返回 (新 eff, delta (F,) 每帧下沉量, 统计 dict)。
    """
    out = np.array(eff, copy=True)
    F = out.shape[0]
    raw = np.zeros(F)
    for side in ("Left", "Right"):
        fi = names.index(SIDE_NAMES[side][0])
        hi = names.index(SIDE_NAMES[side][1])
        m = len(masks[side])
        for t in range(offset, min(F, m + offset)):
            if not masks[side][t - offset]:
                continue
            d = out[t, fi, :3] - out[t, hi, :3]
            dxy = math.hypot(d[0], d[1])
            vgap = abs(d[2])
            lim = chain - margin
            if math.sqrt(dxy * dxy + d[2] * d[2]) <= lim:
                continue
            need = vgap - math.sqrt(max(lim * lim - dxy * dxy, 0.0))
            if need > raw[t]:
                raw[t] = need
    peak = float(raw.max()) if F else 0.0
    stats = {"peak_need_cm": peak * 100, "drop_mean_cm": 0.0, "drop_max_cm": 0.0,
             "drop_frames": 0}
    if peak <= 1e-4:
        return out, raw, stats
    k = max(1, int(smooth))
    pad = k // 2
    delta = np.convolve(np.pad(raw, pad, mode="edge"), np.ones(k) / k, mode="valid")
    delta = np.clip(delta, 0.0, float(max_drop))
    stats["drop_mean_cm"] = float(np.mean(delta) * 100)
    stats["drop_max_cm"] = float(np.max(delta) * 100)
    stats["drop_frames"] = int(np.sum(delta > 0.001))
    feet = {names.index("LeftFoot"), names.index("RightFoot")}
    for j in range(out.shape[1]):
        if j in feet:
            continue
        out[:, j, 2] -= delta
    return out, delta, stats


def patch_pipeline(pipeline, smpl_joints, fps, log=None,
                   height=None, speed=None, max_drop=None):
    """接管 scaler.compute_effectors_from_buffer：morph/debias 之后做脚锁定。

    返回 True 表示已挂上；无 scaler / 无 SMPL 关节时返回 False（主链路继续）。
    """
    scaler = getattr(pipeline, "human_robot_scaler", None)
    if scaler is None or not hasattr(scaler, "compute_effectors_from_buffer"):
        return False
    if smpl_joints is None:
        return False
    try:
        names = scaler.effector_names()
        names.index("LeftFoot")
        names.index("RightFoot")
        names.index("LeftLeg")
        names.index("RightLeg")
    except Exception:
        return False
    S = np.asarray(smpl_joints, dtype=np.float64)
    h_thr = _env_float("GEAR_RETARGET_FOOTLOCK_H", 0.025) if height is None else float(height)
    v_thr = _env_float("GEAR_RETARGET_FOOTLOCK_V", 0.4) if speed is None else float(speed)
    hv_thr = _env_float("GEAR_RETARGET_FOOTLOCK_HV", 0.25)
    d_max = _env_float("GEAR_RETARGET_FOOTLOCK_DROP", 0.12) if max_drop is None else float(max_drop)
    lift_on = os.environ.get("GEAR_RETARGET_FOOTLOCK_LIFT", "1") != "0"  # 默认开
    lift_max = _env_float("GEAR_RETARGET_FOOTLOCK_LIFT_MAX", 0.15)
    lift_pct = _env_float("GEAR_RETARGET_FOOTLOCK_LIFT_PCT", 5.0)
    masks, segs = contact_masks(S, fps, height=h_thr, speed=v_thr, h_speed=hv_thr)
    init = (int(getattr(pipeline, "num_initialization_frames", 0) or 0)
            + int(getattr(pipeline, "num_stabilization_frames", 0) or 0))
    orig = scaler.compute_effectors_from_buffer

    def patched(buffer, scale_animation, xform=None):
        if xform is None:
            import warp as wp
            xform = wp.transform_identity()
        eff = orig(buffer, scale_animation, xform)
        # SMPL 第 0 帧对应 eff 的 init 帧；数量不符时退化为按可用帧对齐
        off = init
        if off >= len(eff):
            return eff
        lifted, d_lift, st0 = (root_lift(eff, names, masks, off, pct=lift_pct, max_d=lift_max)
                               if lift_on else (eff, 0.0, None))
        locked, st = foot_lock(lifted, names, masks, off)
        dropped, delta, st2 = reach_drop(locked, names, masks, off, max_drop=d_max)
        dropped, st3 = floor_clamp(dropped, names)
        if log is not None:
            if st0 is None:
                lift_txt = "根高补偿 关闭"
            elif st0["triggered"]:
                lift_txt = "根高补偿 δ%+.1f cm（支撑帧脚底 p%d %+.1f/中位 %+.1f，%d 帧%s）" % (
                    st0["delta_cm"], int(round(lift_pct)), st0["p5_cm"],
                    st0["median_cm"], st0["frames_used"],
                    "，稳健截断" if st0["capped"] else
                    ("，触上限" if st0["clipped"] else ""))
            else:
                lift_txt = "根高补偿 未触发（等效 δ%+.1f cm 低于阈值，支撑 %d 帧%s）" % (
                    st0["eff_cm"], st0["frames_used"],
                    "，稳健截断" if st0["capped"] else
                    ("，触上限" if st0["clipped"] else ""))
            log("retarget footlock：接触(参考) L %.0f%%/R %.0f%%（%d/%d 段）；%s；"
                "锁定位移均 L%.1f/R%.1f cm、最大 L%.1f/R%.1f cm；"
                "贴地补偿 L%+.1f~%+.1f/R%+.1f~%+.1f cm；"
                "腿长补偿下沉 均 %.1f 峰 %.1f cm（%d 帧）；"
                "防穿地修正 %d 帧 峰 %.1f cm" % (
                    100.0 * float(np.mean(masks["Left"])),
                    100.0 * float(np.mean(masks["Right"])),
                    st["segments"]["Left"], st["segments"]["Right"],
                    lift_txt,
                    st["xy_mean_cm"].get("Left", 0.0), st["xy_mean_cm"].get("Right", 0.0),
                    st["xy_max_cm"].get("Left", 0.0), st["xy_max_cm"].get("Right", 0.0),
                    st["dz_min_cm"].get("Left", 0.0), st["dz_max_cm"].get("Left", 0.0),
                    st["dz_min_cm"].get("Right", 0.0), st["dz_max_cm"].get("Right", 0.0),
                    st2["drop_mean_cm"], st2["drop_max_cm"], st2["drop_frames"],
                    st3["frames"], st3["max_cm"]))
        return dropped

    scaler.compute_effectors_from_buffer = patched
    return True
