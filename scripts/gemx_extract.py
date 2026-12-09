#!/usr/bin/env python3
"""GEM-X（新 main 分支）视频 → SMPL-24 v3 + G1 ref29 适配器。

在 gemx-venv（Python 3.12 + torch 2.10 + py-soma-x 0.3.3）里运行；产物写入 --out：
  smpl_v3.npz   smpl_joints[F,24,3] + smpl_pose[F,21,3] + fps + frame_index
  g1_ref29.npz  actions[F,29] + fps + frame_index

管线全部用官方组件，不自造数值口径：
  1. `gem-infer motion-video` 跑官方 Body Motion（native77 配置）→ motion.pt，
     内含逐帧 SOMA 参数 pred_soma_params_global（body_pose[76,3]/global_orient/
     transl/identity_coeffs/scale_params）。
  2. `gem.motion.geometry.MotionGeometry`（官方 SOMA-X 0.3.3 FK）得到 77 关节，
     Y-up、米、含全局朝向与平移。
  3. 按官方 GR00T gear_sonic/examples/live_camera_teleop/soma_to_smpl.py 的
     v3 口径转 SMPL-24：ytoz_up(+90° about X) → remove_smpl_base_rot →
     去根平移 → apply inv(body_quat) 得根局部坐标；body_quat 同官方。
  4. 按官方 GEM-X legacy scripts/demo/retarget_utils.py 的 SOMA→G1 链路
     （soma-retargeter NewtonPipeline，unitree_g1 29DoF）生成参考动作。

失败时只写可定位的错误，不伪造结果。
"""

import argparse
import glob
import math
import os
import shutil
import subprocess
import sys
import sysconfig
import time

import numpy as np
import torch


def _log(msg):
    print("[gemx] %s" % msg, flush=True)


def _gem_infer_env():
    """ORT-GPU 的 CUDA EP 需要 dlopen 到 venv 里的 cuDNN/cuBLAS：
    把这些 nvidia/*/lib 目录塞进子进程的 LD_LIBRARY_PATH（不影响父进程）。"""
    libs = sorted(glob.glob(os.path.join(
        sysconfig.get_paths()["purelib"], "nvidia", "*", "lib")))
    if not libs:
        return None
    env = dict(os.environ)
    old = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(libs + ([old] if old else []))
    return env


# --------------------------------------------------------------------------- #
# 1) 官方 motion 推理
# --------------------------------------------------------------------------- #
def find_gem_infer():
    exe = shutil.which("gem-infer")
    if exe:
        return exe
    cand = os.path.join(os.path.dirname(sys.executable), "gem-infer")
    if os.path.isfile(cand):
        return cand
    return ""


def run_motion_infer(video, motion_pt, gemx_root, camera_mode, postprocess, device):
    gem_infer = find_gem_infer()
    if not gem_infer:
        raise SystemExit("找不到 gem-infer：确认当前解释器属于 gemx-venv（pip install -e GEM-X）")
    cfg = os.path.join(gemx_root, "docs", "configs", "body_video_native77.yaml")
    assets = os.path.join(gemx_root, "assets", "soma")
    for p in (cfg, assets):
        if not os.path.exists(p):
            raise SystemExit("GEM-X 资源缺失：%s" % p)
    cmd = [gem_infer, "motion-video", "--task", "body",
           "--input", video, "--config", cfg, "--device", device,
           "--camera-mode", camera_mode, "--soma-assets", assets,
           "--output", motion_pt]
    if postprocess:
        cmd.append("--postprocess")
    _log("$ " + " ".join(cmd))
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace",
                            env=_gem_infer_env())
    tail = []
    for line in proc.stdout:
        line = line.rstrip("\n")
        tail.append(line)
        if len(tail) > 40:
            tail.pop(0)
        print("[gem-infer] %s" % line, flush=True)
    rc = proc.wait()
    if rc != 0:
        raise SystemExit("gem-infer 失败 rc=%d，日志尾部：\n%s" % (rc, "\n".join(tail[-15:])))
    _log("gem-infer 完成，用时 %.1fs" % (time.time() - t0))


# --------------------------------------------------------------------------- #
# 2) 载入 motion.pt 并做 SOMA FK
# --------------------------------------------------------------------------- #
def load_motion(motion_pt):
    result = torch.load(motion_pt, map_location="cpu", weights_only=False)
    if "pred_soma_params_global" not in result:
        raise SystemExit("motion.pt 缺少 pred_soma_params_global（不是 motion-video 输出？）")
    params = result["pred_soma_params_global"]
    length = int(torch.as_tensor(result.get("length", 0)).flatten()[0])
    if length <= 0:
        length = int(params["body_pose"].shape[1])
    trimmed = {}
    for k, v in params.items():
        v = torch.as_tensor(v)
        if v.ndim >= 3 and v.shape[1] == length:
            trimmed[k] = v.float()[:, :length].contiguous()
        else:
            trimmed[k] = v.float().contiguous()
    fps = _extract_fps(result)
    _log("motion.pt：%d 帧 @ %.3f Hz" % (length, fps))
    return trimmed, length, fps


def _extract_fps(result):
    try:
        from gem.inference.timing import prediction_fps
        fps = float(prediction_fps(result))
        if fps > 0:
            return fps
    except Exception:
        pass
    for path in (("conditions", "fps"), ("video", "fps"), ("fps",)):
        v = result
        ok = True
        for k in path:
            if isinstance(v, dict) and k in v:
                v = v[k]
            else:
                ok = False
                break
        if ok and v is not None:
            try:
                return float(torch.as_tensor(v).flatten()[0])
            except (TypeError, ValueError):
                pass
    return 30.0


def load_gvhmr_vertices(params_path):
    """读取 gvhmr_extract.py 的 SMPL-X 顶点临时结果。"""
    if not os.path.isfile(params_path):
        raise SystemExit("GVHMR 参数文件不存在：%s" % params_path)
    with np.load(params_path, allow_pickle=False) as data:
        if "vertices" not in data.files:
            raise SystemExit("GVHMR 参数缺少 vertices（需要 SMPL-X 顶点，而不是 SMPL-24）")
        vertices = np.array(data["vertices"], dtype=np.float32)
        if "betas" not in data.files:
            raise SystemExit("GVHMR 参数缺少 betas")
        betas = np.array(data["betas"], dtype=np.float32)
        if "fps" not in data.files:
            raise SystemExit("GVHMR 参数缺少 fps")
        fps_values = np.asarray(data["fps"]).reshape(-1)
        if fps_values.size != 1:
            raise SystemExit("GVHMR fps 必须为标量")
        fps = float(fps_values[0])
        frame_index = None
        if "frame_index" in data.files:
            frame_index = np.asarray(data["frame_index"])

    if vertices.ndim != 3 or vertices.shape[0] < 1 or vertices.shape[2] != 3:
        raise SystemExit("GVHMR vertices 形状应为 [F,V,3]，实际 %s" % (vertices.shape,))
    if not np.isfinite(vertices).all():
        raise SystemExit("GVHMR 顶点含 NaN/Inf")
    if frame_index is not None and (
            len(frame_index) != len(vertices)
            or not np.array_equal(frame_index, np.arange(len(vertices)))):
        raise SystemExit("GVHMR frame_index 与顶点帧不一致或不连续，拒绝静默丢帧")
    if betas.ndim == 1:
        betas = betas[None]
    if betas.ndim != 2 or betas.shape[1] != 10 or betas.shape[0] not in (1, len(vertices)):
        raise SystemExit("GVHMR betas 应为 [F,10] 或 [1,10]，实际 %s" % (betas.shape,))
    if not np.isfinite(betas).all():
        raise SystemExit("GVHMR betas 含 NaN/Inf")
    if abs(fps - 30.0) > 1e-3:
        raise SystemExit("GVHMR 官方模型按 30Hz 运行，临时结果 fps=%s，拒绝继续" % fps)
    _log("GVHMR 顶点：%d 帧，%d 顶点，%.1f Hz"
         % (len(vertices), vertices.shape[1], fps))
    return torch.from_numpy(vertices), torch.from_numpy(betas), fps


def resolve_smplx_model(explicit, gvhmr_root, soma_assets, gear_sonic_root=""):
    candidates = []
    if explicit:
        candidates.append(explicit)
    env_model = os.environ.get("SMPLX_MODEL_PATH", "")
    if env_model:
        candidates.append(env_model)
    script_models = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
    central_dirs = [
        os.environ.get("GEAR_SONIC_MODELS", ""),
        script_models,
        os.path.join(gear_sonic_root, "models") if gear_sonic_root else "",
    ]
    for directory in central_dirs:
        if directory:
            candidates.extend([
                os.path.join(directory, "SMPLX_NEUTRAL.npz"),
                os.path.join(directory, "SMPLX_NEUTRAL.pkl"),
            ])
    model_dir = os.path.join(gvhmr_root, "inputs", "checkpoints", "body_models", "smplx")
    candidates.extend([
        os.path.join(model_dir, "SMPLX_NEUTRAL.npz"),
        os.path.join(model_dir, "SMPLX_NEUTRAL.pkl"),
        os.path.join(soma_assets, "SMPLX", "SMPLX_NEUTRAL.npz"),
        os.path.join(soma_assets, "SMPLX", "SMPLX_NEUTRAL.pkl"),
    ])
    for path in candidates:
        if path and os.path.isfile(path):
            return os.path.abspath(path)
    raise SystemExit(
        "GVHMR→SOMA 需要合法授权的 SMPL-X neutral 模型。请通过 --smplx-model 指定 "
        "SMPLX_NEUTRAL.npz，或放到项目 models/ 目录、%s"
        % os.path.join(model_dir, "SMPLX_NEUTRAL.npz"))


def convert_gvhmr_to_soma(vertices, betas, soma_assets, smplx_model, device,
                          batch_size=16):
    """SMPL-X 网格 → SOMA absolute local rotations → GEM-X 的相对轴角参数。

    GVHMR betas 只用于拟合目标体型；最终 FK/retarget 仍使用中性 SOMA identity，
    避免把 SMPL-X 体型参数误当成 SOMA 的 128 维 identity。
    """
    from soma.body import SOMALayer
    from soma.pose_inversion import PoseInversion
    from soma.geometry.rig_utils import precompute_joint_orient, remove_joint_orient_local
    from gem.common.geometry.rotations import matrix_to_axis_angle

    if batch_size <= 0:
        raise SystemExit("--inversion-batch-size 必须大于 0")
    for name in ("base_body.obj", "SOMA_wrap.obj"):
        path = os.path.join(soma_assets, "SMPLX", name)
        if not os.path.isfile(path):
            raise SystemExit(
                "缺少 SOMA-X v0.3.3 的 SMPL-X 拓扑：%s。请从 nvidia/soma-x 的 "
                "v0.3.3 修订下载 SMPLX/base_body.obj 与 SMPLX/SOMA_wrap.obj" % path)

    _log("初始化 SMPL-X PoseInversion：%s" % smplx_model)
    layer = SOMALayer(
        data_root=soma_assets,
        lod="low",
        device=device,
        identity_model_type="smplx",
        identity_model_kwargs={"model_path": smplx_model},
        reference_pose={"version": "0.2.0"},
        correctives_model_path=None,
    )
    inversion = PoseInversion(layer)

    # 人体体型应在整段视频中保持一致；中位数可抑制逐帧 betas 抖动。
    beta = np.median(betas.numpy(), axis=0, keepdims=True).astype(np.float32)
    beta = torch.from_numpy(beta).to(device)
    inversion.prepare_identity(beta)
    _log("PoseInversion 使用序列中位 SMPL-X betas；最终 SOMA FK 使用中性 identity")

    orient = torch.as_tensor(
        layer.get_reference_pose(version="0.2.0"), dtype=torch.float32, device=device)
    parents = torch.as_tensor(layer.public_joint_parent_ids, dtype=torch.long, device=device)
    orient, orient_parent_t = precompute_joint_orient(orient, parents)

    global_chunks, body_chunks, transl_chunks = [], [], []
    total = len(vertices)
    for start in range(0, total, batch_size):
        end = min(total, start + batch_size)
        result = inversion.fit(vertices[start:end].to(device))
        rotations = result["rotations"] if isinstance(result, dict) else result.rotations
        root_translation = (result["root_translation"] if isinstance(result, dict)
                            else result.root_translation)
        if rotations.ndim != 4 or rotations.shape[1] != 78 or rotations.shape[2:] != (3, 3):
            raise SystemExit("PoseInversion rotations 应为 [B,78,3,3]，实际 %s"
                             % (tuple(rotations.shape),))
        if root_translation.shape != (end - start, 3):
            raise SystemExit("PoseInversion root_translation 形状异常：%s"
                             % (tuple(root_translation.shape),))

        # PoseInversion 输出 absolute local R；GEM-X 使用 T-pose-relative 轴角。
        relative = remove_joint_orient_local(rotations, orient, orient_parent_t)
        axis_angle = matrix_to_axis_angle(relative)
        global_chunks.append(axis_angle[:, 1].detach().cpu())
        body_chunks.append(axis_angle[:, 2:78].reshape(end - start, 76, 3).detach().cpu())
        transl_chunks.append(root_translation.detach().cpu())

        error = (result.get("per_vertex_error") if isinstance(result, dict)
                 else getattr(result, "per_vertex_error", None))
        if error is not None:
            _log("SOMA 反解 %d/%d，平均顶点误差 %.4f m"
                 % (end, total, float(torch.as_tensor(error).float().mean())))
        else:
            _log("SOMA 反解 %d/%d" % (end, total))

    params = {
        "global_orient": torch.cat(global_chunks, dim=0)[None].float(),
        "body_pose": torch.cat(body_chunks, dim=0)[None].float(),
        "transl": torch.cat(transl_chunks, dim=0)[None].float(),
    }
    for key, value in params.items():
        if not bool(torch.isfinite(value).all()):
            raise SystemExit("转换后的 SOMA 参数 %s 含 NaN/Inf" % key)

    del inversion, layer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return params


def fk_joints(params, soma_assets, device):
    from gem.motion.geometry import MotionGeometry

    geo = MotionGeometry(soma_assets=soma_assets, device=device, lod="mid",
                         apply_correctives=False)
    # GVHMR 分支没有 GEM-X 的 SOMA identity：使用中性体型与全 1 骨长比例。
    if "identity_coeffs" not in params:
        shape_spec = geo.body_model.shape_spec
        identity_dim = int(shape_spec.identity_dim)
        params["identity_coeffs"] = torch.zeros(1, identity_dim, dtype=torch.float32)
        _log("中性 SOMA identity：%d 维零向量" % identity_dim)
    if "scale_params" not in params:
        shape_spec = geo.body_model.shape_spec
        scale_dim = int(shape_spec.external_scale_dim)
        params["scale_params"] = torch.ones(1, scale_dim, dtype=torch.float32)
        _log("中性 SOMA 外部 scale_params：%d 维全 1" % scale_dim)
    chunks = []
    for _, chunk in geo.iter_chunks(params):
        chunks.append(chunk["joints"])
    joints = torch.cat(chunks, dim=1)  # (1,T,77,3) CPU
    return geo, joints[0]


def soma_joint_names(geo, soma_assets):
    # py-soma-x 0.3.3 的 runtime.rig_data["joint_names"] 是全量绑定（110 个，含手指/末端），
    # 而 MotionGeometry FK 只输出 77 个公开关节。官方顺序以 SOMA_neutral.npz 的
    # t_pose_world__v0.2.0__joint_names（78 个，首关节 Root）为准，去掉 Root 即 77。
    npz_path = os.path.join(soma_assets, "SOMA_neutral.npz")
    npz = np.load(npz_path, allow_pickle=False)
    for key in ("t_pose_world__v0.2.0__joint_names",
                "t_pose_world__sha256_f95daf63a6638b0a890ddb5d646d96da17497f1d8bf3d651bd55c0513671419e__joint_names",
                "joint_names"):
        if key in npz.files:
            names = [str(x) for x in npz[key]]
            if len(names) == 78 and names[0].strip().lower() == "root":
                names = names[1:]
            if len(names) == 77:
                return names
    runtime = geo.body_model.runtime
    for attr in ("public_joint_names", "joint_names"):
        names = getattr(runtime, attr, None)
        if names is not None and len(names) == 77:
            return [str(x) for x in names]
    public = getattr(runtime, "public_rig_view", None)
    if public is not None:
        names = getattr(public, "joint_names", None)
        if names is not None and len(names) == 77:
            return [str(x) for x in names]
    raise SystemExit("取不到 77 个 SOMA 公开关节名（SOMA_neutral.npz / runtime 均不符合）")


# --------------------------------------------------------------------------- #
# 3) 官方 v3 口径：SOMA 77 → SMPL-24（根局部，Z-up）
#    以下 SMPL_24_NAMES / _ALIASES / build_soma_to_smpl_index 复制自官方
#    gear_sonic/examples/live_camera_teleop/soma_to_smpl.py（Apache-2.0）。
# --------------------------------------------------------------------------- #
SMPL_24_NAMES = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hand", "right_hand",
]

_ALIASES = {
    "pelvis": ["hips", "pelvis", "root"],
    "left_hip": ["leftleg", "left_hip", "l_hip", "left_upleg"],
    "right_hip": ["rightleg", "right_hip", "r_hip", "right_upleg"],
    "spine1": ["spine1", "spine_1", "spine"],
    "left_knee": ["leftshin", "left_knee", "l_knee"],
    "right_knee": ["rightshin", "right_knee", "r_knee"],
    "spine2": ["spine2", "spine_2"],
    "left_ankle": ["leftfoot", "left_ankle", "l_ankle"],
    "right_ankle": ["rightfoot", "right_ankle", "r_ankle"],
    "spine3": ["chest", "spine3", "spine_3"],
    "left_foot": ["lefttoebase", "left_foot", "l_foot", "left_toe"],
    "right_foot": ["righttoebase", "right_foot", "r_foot", "right_toe"],
    "neck": ["neck1", "neck"],
    "left_collar": ["leftshoulder", "left_collar", "l_collar", "left_clavicle"],
    "right_collar": ["rightshoulder", "right_collar", "r_collar", "right_clavicle"],
    "head": ["head"],
    "left_shoulder": ["leftarm", "left_shoulder", "l_shoulder", "left_upperarm"],
    "right_shoulder": ["rightarm", "right_shoulder", "r_shoulder", "right_upperarm"],
    "left_elbow": ["leftforearm", "left_elbow", "l_elbow", "left_lowerarm"],
    "right_elbow": ["rightforearm", "right_elbow", "r_elbow"],
    "left_wrist": ["lefthand", "left_wrist", "l_wrist"],
    "right_wrist": ["righthand", "right_wrist", "r_wrist"],
    "left_hand": ["lefthandmiddle1", "left_hand", "l_hand", "left_middle1"],
    "right_hand": ["righthandmiddle1", "right_hand", "r_hand", "right_middle1"],
}


def _norm_name(name):
    return name.lower().replace("-", "_").replace(" ", "_")


def build_soma_to_smpl_index(soma_names):
    norm = [_norm_name(n) for n in soma_names]
    name_to_idx = {n: i for i, n in enumerate(norm)}
    idx, unmatched = [], []
    for smpl_name in SMPL_24_NAMES:
        found = None
        for alias in _ALIASES[smpl_name]:
            if _norm_name(alias) in name_to_idx:
                found = name_to_idx[_norm_name(alias)]
                break
        if found is None:
            unmatched.append(smpl_name)
            found = 0
        idx.append(found)
    if unmatched:
        raise SystemExit("SMPL 关节 %s 在 SOMA 关节名里找不到：%s" % (unmatched, soma_names))
    return idx


def _import_gear_sonic(gear_sonic_root):
    if gear_sonic_root and gear_sonic_root not in sys.path:
        sys.path.insert(0, gear_sonic_root)
    from gear_sonic.isaac_utils.rotations import (
        remove_smpl_base_rot,
        smpl_root_ytoz_up,
    )
    from gear_sonic.trl.utils.torch_transform import (
        angle_axis_to_quaternion,
        quat_apply,
        quat_inv,
    )
    return remove_smpl_base_rot, smpl_root_ytoz_up, angle_axis_to_quaternion, quat_apply, quat_inv


_YUP_TO_ZUP = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=torch.float32)


def convert_to_smpl24(joints77, global_orient, smpl_idx, gear_sonic_root):
    (remove_base_rot, ytoz_up, aa2quat,
     quat_apply, quat_inv) = _import_gear_sonic(gear_sonic_root)

    joints24 = joints77[:, smpl_idx]  # (T,24,3) y-up 世界系
    g_quat = aa2quat(global_orient.reshape(-1, 3))          # (T,4) wxyz, y-up
    g_quat_z = ytoz_up(g_quat)                               # (T,4) z-up
    g_quat_nobase = remove_base_rot(g_quat_z, w_last=False)  # (T,4) xyzw

    n_frames = joints24.shape[0]
    joints0 = joints24 - joints24[:, :1]
    joints_z = joints0 @ _YUP_TO_ZUP.T                       # (T,24,3) z-up
    inv = quat_inv(g_quat_nobase).repeat_interleave(24, dim=0)  # (T*24,4)
    smpl_local = quat_apply(inv, joints_z.reshape(-1, 3))    # (T*24,3)
    body_quat = g_quat_nobase
    return smpl_local.reshape(n_frames, 24, 3), body_quat


# --------------------------------------------------------------------------- #
# 4) 官方 SOMA→G1 链路（移植自 GEM-X legacy scripts/demo/retarget_utils.py，
#    只保留需要的函数；Skeleton 参照改从 soma-retargeter 自带 BVH 取，
#    模型 A-pose 骨架优先用运行时 get_skeleton，取不到则退回 BVH 参照。）
# --------------------------------------------------------------------------- #
def build_skeleton_and_buffer(params, fps, soma_assets):
    import warp as wp
    import torch as _t
    from scipy.spatial.transform import Rotation

    import soma_retargeter.utils.io_utils as retargeter_io
    from soma_retargeter.assets.bvh import BVHImporter
    from soma_retargeter.animation.animation_buffer import AnimationBuffer
    from soma_retargeter.animation.skeleton import Skeleton

    # --- 78 关节骨架（名字/父子/参照来自官方 soma_zero_frame0.bvh） ---
    bvh_path = retargeter_io.get_config_file("soma", "soma_zero_frame0.bvh")
    bvh_skeleton, _ = BVHImporter().create_skeleton(str(bvh_path))
    joint_names = bvh_skeleton.joint_names
    parent_indices = bvh_skeleton.parent_indices
    num_joints = bvh_skeleton.num_joints

    # --- 坐标准换缓存：SOMA 权威 T-pose 朝向 ---
    rig_data = np.load(os.path.join(soma_assets, "SOMA_neutral.npz"), allow_pickle=False)
    t_pose_world = None
    for key in ("t_pose_world__v0.2.0", "t_pose_world__v0.1.0",
                "t_pose_world__sha256_f95daf63a6638b0a890ddb5d646d96da17497f1d8bf3d651bd55c0513671419e",
                "t_pose_world"):
        if key in rig_data.files:
            t_pose_world = rig_data[key]
            break
    if t_pose_world is None:
        raise SystemExit("SOMA_neutral.npz 缺少 t_pose_world（已知键：%s）" % ", ".join(rig_data.files[:8]))
    soma_orient = Rotation.from_matrix(t_pose_world[..., :3, :3])

    # --- 模型 A-pose 关节位置（可选增强；失败退回 BVH 参照） ---
    positions_77 = None
    try:
        from soma import SOMALayer, Unit
        layer = SOMALayer(data_root=str(soma_assets), identity_model_type="soma",
                          lod="low", mode="warp", device="cpu",
                          output_unit=Unit.METERS, enable_procedural_transforms=False)
        ident = torch.as_tensor(params["identity_coeffs"]).float()[:1]
        scale = torch.as_tensor(params["scale_params"]).float()[:1]
        with torch.no_grad():
            positions_77 = layer.get_skeleton(ident, scale)[0].cpu().numpy()
        _log("A-pose 骨架：运行时 get_skeleton")
    except Exception as exc:
        _log("WARN get_skeleton 不可用（%s），退回 BVH 参照骨架" % exc)

    ref = bvh_skeleton.reference_local_transforms  # (78,7)
    if positions_77 is not None and len(positions_77) == num_joints - 1:
        positions = np.concatenate([np.zeros((1, 3), dtype=np.float32), positions_77], axis=0)
        offsets = np.zeros_like(positions)
        for j in range(num_joints):
            p = parent_indices[j]
            if p < 0:
                offsets[j] = positions[j]
            else:
                offsets[j] = soma_orient[p].inv().apply(positions[j] - positions[p])
        local = np.zeros((num_joints, 7), dtype=np.float32)
        local[:, :3] = offsets
        for j in range(num_joints):
            p = parent_indices[j]
            if p < 0:
                rest = Rotation.identity()
            else:
                rest = soma_orient[p].inv() * soma_orient[j]
            local[j, 3:7] = rest.as_quat().astype(np.float32)
        skeleton = Skeleton(num_joints, joint_names, parent_indices, local)
    else:
        skeleton = bvh_skeleton

    # --- SOMA 参数 → AnimationBuffer（与 legacy 逐行一致） ---
    def _np(x):
        return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)

    global_orient = _np(params["global_orient"])[0]  # (1,L,3) -> (L,3)
    body_pose = _np(params["body_pose"])[0]          # (1,L,76,3) -> (L,76,3)
    transl = _np(params["transl"])[0]                # (1,L,3) -> (L,3)
    L = global_orient.shape[0]
    body_pose = body_pose.reshape(L, 76, 3)

    local = np.zeros((L, num_joints), dtype=wp.transform)
    local[:] = ref[None, :, :]
    if positions_77 is not None:
        local[:] = skeleton.reference_local_transforms[None, :, :]

    rotvecs = np.concatenate([global_orient[:, None, :], body_pose], axis=1)  # (L,77,3)
    quats = Rotation.from_rotvec(rotvecs.reshape(-1, 3)).as_quat().reshape(L, 77, 4)
    for j in range(num_joints):
        p = parent_indices[j]
        if p < 0:
            quat = np.tile(Rotation.identity().as_quat(), (L, 1))
        else:
            bp_j = Rotation.from_quat(quats[:, j - 1])
            quat = (soma_orient[p].inv() * bp_j * soma_orient[j]).as_quat()
        local[:, j, 3:7] = quat.astype(np.float32)
    local[:, 1, :3] = transl.astype(np.float32)

    return skeleton, AnimationBuffer(skeleton, L, float(fps), local)


def _patch_newton_g1_asset():
    # NewtonPipeline 内部调 newton.utils.download_asset("unitree_g1") 从 GitHub
    # 拉取模型；训练机网络不通。指向本地 MJCF/网格（GR00T robot_description）
    # 的同构目录（unitree_g1/mjcf + unitree_g1/meshes）。
    asset_dir = os.environ.get("GEAR_SONIC_G1_ASSET") or "/root/xxj/newton_assets/unitree_g1"
    mjcf = os.path.join(asset_dir, "mjcf", "g1_29dof_rev_1_0.xml")
    if not os.path.isfile(mjcf):
        _log("WARN 本地 G1 资产不存在（%s），回退 newton 在线下载" % mjcf)
        return
    import newton.utils as newton_utils

    newton_utils.download_asset = lambda asset_folder, *a, **k: __import__("pathlib").Path(asset_dir)
    _log("newton G1 资产：本地 %s" % asset_dir)


def _patch_g1_knee_limits():
    """禁止 G1 膝部进入完全伸直/反弓的 IK 奇异区。

    MJCF 原下限为 -0.0873 rad；近伸直时二骨 IK 对目标噪声极敏感，会在
    相邻帧切换髋/膝解算分支。默认下限为 0.18 rad（约 10.3° 屈曲），
    设 GEAR_RETARGET_KNEE_MIN=0 可恢复原限位。
    """
    try:
        min_knee = float(os.environ.get("GEAR_RETARGET_KNEE_MIN", "0.18"))
    except ValueError:
        min_knee = 0.18
    if min_knee <= 0.0:
        return
    import newton

    if getattr(newton.ModelBuilder, "_gear_knee_limit_patched", False):
        return
    orig_add_mjcf = newton.ModelBuilder.add_mjcf

    def patched_add_mjcf(self, *args, **kwargs):
        result = orig_add_mjcf(self, *args, **kwargs)
        offsets = np.cumsum([sum(d) for d in self.joint_dof_dim])
        changed = []
        for j, label in enumerate(self.joint_label):
            if not str(label).endswith(("left_knee_joint", "right_knee_joint")):
                continue
            dof = int(offsets[j - 1]) if j > 0 else 0
            old = float(self.joint_limit_lower[dof])
            self.joint_limit_lower[dof] = max(old, min_knee)
            changed.append((str(label), old, min_knee))
        if changed:
            _log("G1 膝部软下限：%s" % ", ".join(
                "%s %.1f→%.1f°" % (label, math.degrees(old), math.degrees(lower))
                for label, old, lower in changed))
        return result

    newton.ModelBuilder.add_mjcf = patched_add_mjcf
    newton.ModelBuilder._gear_knee_limit_patched = True


def run_retarget(params, fps, soma_assets, smpl_joints=None):
    import warp as wp
    from soma_retargeter.pipelines.newton_pipeline import NewtonPipeline
    from soma_retargeter.utils.space_conversion_utils import (
        FacingDirectionType,
        SpaceConverter,
    )

    skeleton, anim = build_skeleton_and_buffer(params, fps, soma_assets)
    converter = SpaceConverter(FacingDirectionType.MUJOCO)
    offset = converter.transform(wp.transform_identity())
    _patch_newton_g1_asset()
    _patch_g1_knee_limits()
    pipeline = NewtonPipeline(skeleton, "soma", "unitree_g1")
    morph = False
    if os.environ.get("GEAR_RETARGET_MORPH", "1") != "0":  # 默认开启；=0 回退原行为
        try:
            import retarget_morph
            morph = retarget_morph.patch_pipeline(pipeline)
            _log("retarget morph：%s" % ("已启用（目标骨长匹配，默认）" if morph else "不可用，回退原行为"))
        except Exception as e:  # 附加能力，失败不影响主链路
            _log("WARN retarget morph 启用失败，回退原行为：%s" % e)
    if os.environ.get("GEAR_RETARGET_DEBIAS", "1") != "0":  # 默认开启；=0 回退
        try:
            import retarget_morph
            ok = retarget_morph.patch_debias(pipeline, log=_log)
            _log("retarget debias：%s" % ("已启用（Chest 目标逐片段 pitch 去中位数，默认）"
                                          if ok else "不可用，忽略"))
        except Exception as e:
            _log("WARN retarget debias 启用失败：%s" % e)
    if os.environ.get("GEAR_RETARGET_FOOTLOCK", "1") != "0":  # 默认开启；=0 回退
        try:
            import retarget_footlock
            ok = retarget_footlock.patch_pipeline(pipeline, smpl_joints, fps, log=_log)
            _log("retarget footlock：%s" % (
                "已启用（接触感知脚锁定 + 根高/腿长补偿，默认）" if ok
                else "不可用（缺 SMPL 关节/effector），跳过"))
        except Exception as e:
            _log("WARN retarget footlock 启用失败，回退原行为：%s" % e)
    pipeline.add_input_motions([anim], [offset], scale_animation=True)
    buffers = pipeline.execute()
    raw = list(buffers[0].data)
    if len(raw) < 1:
        raise SystemExit("retarget 输出为空")
    rows = []
    for k, r in enumerate(raw):
        arr = np.asarray(r, dtype=np.float32).ravel()
        if arr.size < 36:
            raise SystemExit("retarget 第 %d 帧只有 %d 列（期望 ≥36）" % (k, arr.size))
        rows.append(arr)
    data = np.stack(rows)  # (F, 7+29)：根 pos xyz + 根 quat xyzw + 29 dof
    if os.environ.get("GEAR_RETARGET_AMP", "1") != "0":  # 默认开启；=0 回退
        try:
            import retarget_morph
            waist = float(os.environ.get("GEAR_RETARGET_AMP_WAIST") or "1.15")
            hip = float(os.environ.get("GEAR_RETARGET_AMP_HIP") or "1.00")
            data = retarget_morph.amp_post(data, waist_gain=waist, hip_gain=hip)
            _log("retarget amp：已启用（waist ×%.2f, hip ×%.2f，默认；GEAR_RETARGET_AMP=0 关闭）"
                 % (waist, hip))
        except Exception as e:
            _log("WARN retarget amp 启用失败，回退原行为：%s" % e)
    return data


# --------------------------------------------------------------------------- #
# 5) 产物
# --------------------------------------------------------------------------- #
def write_outputs(out_dir, smpl_joints, fps, actions36):
    n_smpl = smpl_joints.shape[0]
    n_act = actions36.shape[0]
    if n_smpl != n_act:
        raise SystemExit("SMPL %d 帧 vs ref29 %d 帧，不能继续" % (n_smpl, n_act))
    os.makedirs(out_dir, exist_ok=True)
    smpl_path = os.path.join(out_dir, "smpl_v3.npz")
    act_path = os.path.join(out_dir, "g1_ref29.npz")
    np.savez(smpl_path,
             smpl_joints=smpl_joints.astype(np.float32),
             smpl_pose=np.zeros((n_smpl, 21, 3), dtype=np.float32),
             fps=np.array([fps], dtype=np.float32),
             frame_index=np.arange(n_smpl, dtype=np.int64))
    # root 列 = 根 pos(3) + 根 quat xyzw(4)，供 36 列口径（带位移/朝向）使用
    np.savez(act_path,
             actions=actions36[:, 7:36].astype(np.float32),
             root=actions36[:, :7].astype(np.float32),
             fps=np.array([fps], dtype=np.float32),
             frame_index=np.arange(n_act, dtype=np.int64))
    _log("写出 %s（%d 帧）" % (smpl_path, n_smpl))
    _log("写出 %s（%d 帧，含根轨迹）" % (act_path, n_act))
    return smpl_path, act_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--gemx-root", default=os.environ.get("GEMX_ROOT") or "/root/xxj/GEM-X")
    ap.add_argument("--gear-sonic-root",
                    default=os.environ.get("GEAR_SONIC_ROOT") or "/root/xxj/GR00T-WholeBodyControl")
    ap.add_argument("--soma-assets", default="")
    ap.add_argument("--motion-pt", default="", help="跳过 gem-infer，直接用已有 motion.pt")
    ap.add_argument("--gvhmr-params", default="", help="使用 gvhmr_extract.py 的 SMPL-X 顶点 NPZ")
    ap.add_argument("--gvhmr-root", default=os.environ.get("GVHMR_ROOT") or "/root/xxj/GVHMR")
    ap.add_argument("--smplx-model", default="", help="SMPLX_NEUTRAL.npz/.pkl，供 PoseInversion 使用")
    ap.add_argument("--inversion-batch-size", type=int, default=16)
    ap.add_argument("--camera-mode", default="static", choices=("static", "vipe", "background"))
    ap.add_argument("--no-postprocess", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    if not os.path.isfile(a.video):
        raise SystemExit("视频不存在：%s" % a.video)
    if a.motion_pt and a.gvhmr_params:
        raise SystemExit("--motion-pt 与 --gvhmr-params 只能二选一")
    soma_assets = a.soma_assets or os.path.join(a.gemx_root, "assets", "soma")
    os.makedirs(a.out, exist_ok=True)

    motion_pt = a.motion_pt
    if a.gvhmr_params:
        vertices, betas, fps = load_gvhmr_vertices(a.gvhmr_params)
        smplx_model = resolve_smplx_model(
            a.smplx_model, a.gvhmr_root, soma_assets, a.gear_sonic_root)
        params = convert_gvhmr_to_soma(
            vertices, betas, soma_assets, smplx_model, a.device,
            batch_size=a.inversion_batch_size)
        length = len(vertices)
    else:
        if not motion_pt:
            motion_pt = os.path.join(a.out, "motion.pt")
            run_motion_infer(a.video, motion_pt, a.gemx_root, a.camera_mode,
                             not a.no_postprocess, a.device)
        if not os.path.isfile(motion_pt):
            raise SystemExit("motion.pt 不存在：%s" % motion_pt)
        params, length, fps = load_motion(motion_pt)
    _log("SOMA FK（MotionGeometry, lod=mid, correctives=off）")
    geo, joints77 = fk_joints(params, soma_assets, a.device)
    names = soma_joint_names(geo, soma_assets)
    if len(names) == 78 and _norm_name(names[0]) == "root":
        names = names[1:]
    if len(names) != joints77.shape[1]:
        raise SystemExit("SOMA 关节名数 %d != FK 输出 %d" % (len(names), joints77.shape[1]))
    smpl_idx = build_soma_to_smpl_index(names)

    smpl_joints, body_quat = convert_to_smpl24(
        joints77, params["global_orient"], smpl_idx, a.gear_sonic_root)

    _log("SOMA→G1 retarget（soma-retargeter NewtonPipeline）")
    actions = run_retarget(params, fps, soma_assets, smpl_joints.numpy())  # (F,36) 含根轨迹

    write_outputs(a.out, smpl_joints.numpy(), fps, actions)
    _log("完成：SMPL v3 + G1 ref36（含根），共 %d 帧 @ %.3f Hz" % (length, fps))


if __name__ == "__main__":
    main()
