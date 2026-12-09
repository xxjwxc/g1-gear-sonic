#!/usr/bin/env python3
"""GVHMR 官方推理 → SMPL-X 全局网格顶点（供 gemx-venv 反解 SOMA）。

在独立的 gvhmr-venv 中运行。这里只执行官方预处理、模型预测和 SMPL-X 前向，
不渲染视频，也不做 SMPL-X→SOMA 转换。输出临时 NPZ：
  vertices[F,10475,3]  米、GVHMR 全局坐标
  betas[F,10]
  global_orient/body_pose/transl/fps/frame_index

GVHMR 官方模型按 30 Hz 训练，因此先用 ffmpeg 的 fps=30 滤镜真正重采样，
不能只在 NPZ 里改写帧率。
"""

import argparse
import os
import shutil
import subprocess
import sys

import numpy as np


def _log(msg):
    print("[gvhmr] %s" % msg, flush=True)


def _hydra_quote(value):
    """官方 demo 直接拼接 override，中文/空格路径必须作为引号字符串传入。"""
    return "'" + value.replace("'", "\\'") + "'"


def _resample_30fps(src, dst, ffmpeg):
    if not shutil.which(ffmpeg):
        raise SystemExit("找不到 ffmpeg：请安装 ffmpeg 或通过 --ffmpeg 指定可执行文件")
    cmd = [ffmpeg, "-y", "-i", src, "-vf", "fps=30", "-an",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
           "-pix_fmt", "yuv420p", dst]
    _log("$ " + " ".join(cmd))
    rc = subprocess.run(cmd).returncode
    if rc != 0 or not os.path.isfile(dst):
        raise SystemExit("ffmpeg 30fps 重采样失败 rc=%d" % rc)


def _load_demo_module(gvhmr_root):
    """按文件加载官方 tools/demo/demo.py，避免 tools 不是 Python 包的问题。"""
    import importlib.util

    demo_path = os.path.join(gvhmr_root, "tools", "demo", "demo.py")
    if not os.path.isfile(demo_path):
        raise SystemExit("GVHMR demo 不存在：%s（检查 --gvhmr-root）" % demo_path)
    if gvhmr_root not in sys.path:
        sys.path.insert(0, gvhmr_root)
    spec = importlib.util.spec_from_file_location("gear_gvhmr_demo", demo_path)
    if spec is None or spec.loader is None:
        raise SystemExit("无法加载 %s" % demo_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _install_vo_pose_fallback():
    """COLMAP 在转场、模糊结尾或纯固定机位帧对上可能返回空相对位姿。"""
    from hmr4d.utils.preproc.relpose.solver_two_view import (
        PycolmapRansacTwoViewGeometrySolver,
    )

    original_solve = PycolmapRansacTwoViewGeometrySolver.solve

    def solve(self, pts0, pts1):
        try:
            return original_solve(self, pts0, pts1)
        except AttributeError as exc:
            message = str(exc)
            if "NoneType" not in message or "matrix" not in message:
                raise
            count = getattr(PycolmapRansacTwoViewGeometrySolver,
                            "_gear_pose_fallback_count", 0) + 1
            PycolmapRansacTwoViewGeometrySolver._gear_pose_fallback_count = count
            if count <= 3:
                _log("WARN SimpleVO 第 %d 个无有效位姿的帧对，使用单位相机变换继续；"
                     "运动相机若频繁出现应改用 --use-dpvo" % count)
            return np.eye(4, dtype=np.float32)

    PycolmapRansacTwoViewGeometrySolver.solve = solve


def _person_valid_from_pose(pose, frame_count):
    """ViTPose 低置信度帧视为无人；bbox 插值不会把这些帧标成无效。"""
    pose = np.asarray(pose)
    if pose.ndim != 3 or pose.shape[0] != frame_count or pose.shape[2] < 3:
        raise RuntimeError("ViTPose 结果形状异常：%s，期望 [%d, J, 3]"
                           % (pose.shape, frame_count))
    scores = pose[..., 2].astype(np.float32)
    good = (scores >= 0.3).sum(axis=1)
    valid = (good >= 8) & (scores.mean(axis=1) >= 0.2)
    return valid.astype(np.uint8), scores.mean(axis=1)


def _read_person_valid(vitpose_path, frame_count):
    import torch

    pose = torch.load(vitpose_path, map_location="cpu", weights_only=False)
    if isinstance(pose, dict):
        for key in ("vitpose", "keypoints", "pred_keypoints"):
            if key in pose:
                pose = pose[key]
                break
    if torch.is_tensor(pose):
        pose = pose.detach().cpu().numpy()
    return _person_valid_from_pose(pose, frame_count)


def _detect_person_valid(video, model_dir, gvhmr_root):
    """GEMX 等链路共用的主目标跟踪 + 骨架置信度检测。

    只用 YOLO 会把结尾头像、海报里的人当成真人；ViTPose 在这些帧上
    得不到足够的有效关键点，因此可以正确判为无人。
    """
    if gvhmr_root not in sys.path:
        sys.path.insert(0, gvhmr_root)
    _link_central_models(model_dir, gvhmr_root)
    old_cwd = os.getcwd()
    os.chdir(gvhmr_root)
    try:
        import torch
        from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy
        from hmr4d.utils.preproc.tracker import Tracker
        from hmr4d.utils.preproc.vitpose import VitPoseExtractor
        from hmr4d.utils.video_io_utils import get_video_lwh

        frame_count, _, _ = get_video_lwh(video)
        _log("YOLO 主目标跟踪：%s" % video)
        tracker = Tracker()
        try:
            bbx_xyxy = tracker.get_one_track(video).float()
        except IndexError:
            _log("WARN 整段未跟踪到人员，全部标记为无人")
            return (np.zeros(frame_count, dtype=np.uint8),
                    np.zeros(frame_count, dtype=np.float32))
        del tracker
        torch.cuda.empty_cache()

        _log("ViTPose 人体有效性检测")
        bbx_xys = get_bbx_xys_from_xyxy(bbx_xyxy, base_enlarge=1.2).float()
        extractor = VitPoseExtractor(tqdm_leave=False)
        pose = extractor.extract(video, bbx_xys)
        valid, scores = _person_valid_from_pose(pose, frame_count)
        _log("人体有效帧 %d/%d，无人 %d 帧"
             % (int(valid.sum()), frame_count, int((valid == 0).sum())))
        return valid, scores
    finally:
        os.chdir(old_cwd)


def _as_frame_tensor(value, name):
    """官方 pred 通常是 [F,...]；兼容偶然保留的 batch 或长度为 1 的维。"""
    import torch

    t = torch.as_tensor(value).detach().cpu().float()
    if t.ndim >= 3:
        if t.shape[0] == 1:
            t = t[0]
        elif t.shape[1] == 1:
            t = t[:, 0]
    if t.ndim < 2 or t.shape[0] < 1:
        raise SystemExit("GVHMR 参数 %s 形状非法：%s" % (name, tuple(t.shape)))
    if not bool(torch.isfinite(t).all()):
        raise SystemExit("GVHMR 参数 %s 含 NaN/Inf" % name)
    return t


def _central_model_dir():
    return (os.environ.get("GEAR_SONIC_MODELS")
            or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "models"))


def _link_central_models(model_dir, gvhmr_root):
    """把项目 models/ 作为模型实际存储目录，GVHMR 官方目录只建软链接。"""
    checkpoint_root = os.path.join(gvhmr_root, "inputs", "checkpoints")
    entries = [
        (("SMPLX_NEUTRAL.npz",), "body_models/smplx/SMPLX_NEUTRAL.npz"),
        (("SMPLX_NEUTRAL.pkl",), "body_models/smplx/SMPLX_NEUTRAL.pkl"),
        (("gvhmr_siga24_release.ckpt",), "gvhmr/gvhmr_siga24_release.ckpt"),
        (("epoch=10-step=25000.ckpt", "epoch%3D10-step%3D25000.ckpt"),
         "hmr2/epoch=10-step=25000.ckpt"),
        (("vitpose-h-multi-coco.pth",), "vitpose/vitpose-h-multi-coco.pth"),
        (("yolov8x.pt",), "yolo/yolov8x.pt"),
        (("dpvo.pth",), "dpvo/dpvo.pth"),
    ]
    for source_names, relative_dst in entries:
        source = next((os.path.join(model_dir, name) for name in source_names
                       if os.path.isfile(os.path.join(model_dir, name))), "")
        dst = os.path.join(checkpoint_root, *relative_dst.split("/"))
        if not source:
            continue
        source = os.path.abspath(source)
        if os.path.islink(dst):
            if os.path.realpath(dst) == os.path.realpath(source):
                continue
            os.unlink(dst)
        elif os.path.exists(dst):
            _log("沿用 GVHMR 目录中已有模型：%s" % dst)
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            os.symlink(source, dst)
        except OSError as exc:
            raise SystemExit(
                "无法把中央模型链接到 %s：%s。请检查文件系统是否支持软链接"
                % (dst, exc))
        _log("模型链接：%s -> %s" % (dst, source))


def _check_smplx_model(gvhmr_root):
    model_dir = os.path.join(gvhmr_root, "inputs", "checkpoints", "body_models", "smplx")
    candidates = [os.path.join(model_dir, "SMPLX_NEUTRAL.npz"),
                  os.path.join(model_dir, "SMPLX_NEUTRAL.pkl")]
    if not any(os.path.isfile(p) for p in candidates):
        raise SystemExit(
            "缺少 GVHMR/SMPL-X neutral 模型。请把合法授权的 SMPLX_NEUTRAL.npz "
            "放到项目 models/ 目录，或链接到 %s" % model_dir)


def main():
    ap = argparse.ArgumentParser(description="GVHMR 视频推理并导出 SMPL-X 顶点")
    ap.add_argument("--video", required=True)
    ap.add_argument("--params", default="", help="输出 NPZ 路径")
    ap.add_argument("--detect-only", action="store_true",
                    help="只运行 YOLO 主目标跟踪和 ViTPose 有效性检测，不执行 GVHMR")
    ap.add_argument("--source-fps", type=float, default=30.0,
                    help="detect-only 模式写入 mask 的源视频帧率")
    ap.add_argument("--gvhmr-root", default=os.environ.get("GVHMR_ROOT") or "/root/xxj/GVHMR")
    ap.add_argument("--model-dir", default=_central_model_dir(),
                    help="中央模型目录，默认项目根目录/models")
    ap.add_argument("--ffmpeg", default=os.environ.get("FFMPEG") or "ffmpeg")
    ap.add_argument("--static-cam", action="store_true", help="固定相机；跳过 SimpleVO/DPVO")
    ap.add_argument("--use-dpvo", action="store_true", help="动态相机时使用 DPVO（默认 SimpleVO）")
    ap.add_argument("--f-mm", type=int, default=None, help="可选：相机焦距（35mm 等效毫米）")
    ap.add_argument("--batch-size", type=int, default=256, help="SMPL-X 顶点导出批大小")
    a = ap.parse_args()

    video = os.path.abspath(a.video)
    if not a.params:
        ap.error("--params 不能为空")
    params_path = os.path.abspath(a.params)
    model_dir = os.path.abspath(a.model_dir)
    if not os.path.isfile(video):
        raise SystemExit("视频不存在：%s" % video)
    if a.source_fps <= 0:
        ap.error("--source-fps 必须大于 0")
    os.makedirs(os.path.dirname(params_path), exist_ok=True)

    if a.detect_only:
        gvhmr_root = os.path.abspath(a.gvhmr_root)
        person_valid, person_score = _detect_person_valid(
            video, model_dir, gvhmr_root)
        np.savez(params_path,
                 person_valid=person_valid,
                 person_score=person_score,
                 fps=np.array([a.source_fps], dtype=np.float32),
                 frame_index=np.arange(len(person_valid), dtype=np.int64))
        _log("写出人体检测标记：%s" % params_path)
        return

    gvhmr_root = os.path.abspath(a.gvhmr_root)
    if not os.path.isdir(gvhmr_root):
        raise SystemExit("GVHMR 根目录不存在：%s" % gvhmr_root)
    if a.batch_size <= 0:
        raise SystemExit("--batch-size 必须大于 0")
    _link_central_models(model_dir, gvhmr_root)
    _check_smplx_model(gvhmr_root)

    work_dir = os.path.splitext(params_path)[0] + "_work"
    output_root = os.path.join(work_dir, "outputs")
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(os.path.dirname(params_path), exist_ok=True)
    video30 = os.path.join(work_dir, "input30.mp4")
    _resample_30fps(video, video30, a.ffmpeg)

    old_cwd = os.getcwd()
    os.chdir(gvhmr_root)
    try:
        import hydra
        import torch
        from hmr4d.utils.net_utils import detach_to_cpu

        _install_vo_pose_fallback()
        demo = _load_demo_module(gvhmr_root)
        # 先解析本脚本参数，再把官方 demo 所需参数交给它自己的 argparse。
        demo_argv = ["gvhmr_extract.py", "--video", video30,
                     "--output_root", _hydra_quote(output_root)]
        if a.static_cam:
            demo_argv.append("--static_cam")
        if a.use_dpvo:
            demo_argv.append("--use_dpvo")
        if a.f_mm is not None:
            demo_argv.extend(["--f_mm", str(a.f_mm)])
        sys.argv = demo_argv
        cfg = demo.parse_args_to_cfg()

        ckpt_path = str(cfg.ckpt_path)
        if not os.path.isfile(ckpt_path):
            raise SystemExit(
                "缺少 GVHMR 预训练权重：%s。请按 GVHMR 官方 README 下载并放置权重"
                % ckpt_path)

        demo.run_preprocess(cfg)
        data = demo.load_data_dict(cfg)
        expected = int(torch.as_tensor(data["length"]).reshape(-1)[0])

        pred_path = str(cfg.paths.hmr4d_results)
        if os.path.isfile(pred_path):
            _log("复用已有 GVHMR 预测：%s" % pred_path)
            pred = torch.load(pred_path, map_location="cpu", weights_only=False)
        else:
            _log("GVHMR 模型推理（不渲染）")
            model = hydra.utils.instantiate(cfg.model, _recursive_=False)
            model.load_pretrained_model(cfg.ckpt_path)
            model = model.eval().cuda()
            with torch.no_grad():
                pred = model.predict(data, static_cam=cfg.static_cam)
            pred = detach_to_cpu(pred)
            torch.save(pred, pred_path)

        params = pred["smpl_params_global"]
        arrays = {k: _as_frame_tensor(params[k], k)
                  for k in ("global_orient", "body_pose", "transl", "betas")}
        frame_count = int(arrays["transl"].shape[0])
        if frame_count != expected:
            raise SystemExit("GVHMR 预测 %d 帧，但视频重采样后为 %d 帧"
                             % (frame_count, expected))
        for k, t in arrays.items():
            if int(t.shape[0]) != frame_count:
                raise SystemExit("GVHMR 参数 %s 帧数 %d != %d"
                                 % (k, int(t.shape[0]), frame_count))

        _log("SMPL-X 前向导出顶点：%d 帧" % frame_count)
        smplx = demo.make_smplx("supermotion").eval().cuda()
        vert_chunks = []
        with torch.no_grad():
            for start in range(0, frame_count, a.batch_size):
                end = min(frame_count, start + a.batch_size)
                batch = {k: t[start:end].cuda() for k, t in arrays.items()}
                out = smplx(**batch)
                verts = out.vertices.detach().cpu().numpy().astype(np.float32)
                if verts.ndim != 3 or verts.shape[0] != end - start or verts.shape[2] != 3:
                    raise SystemExit("SMPL-X 顶点形状异常：%s" % (verts.shape,))
                if not np.isfinite(verts).all():
                    raise SystemExit("SMPL-X 顶点含 NaN/Inf")
                vert_chunks.append(verts)
                if start == 0 or end == frame_count or end % (a.batch_size * 10) == 0:
                    _log("顶点导出 %d/%d" % (end, frame_count))
        vertices = np.concatenate(vert_chunks, axis=0)

        vitpose_path = os.path.join(os.path.dirname(pred_path), "preprocess", "vitpose.pt")
        person_valid, person_score = _read_person_valid(vitpose_path, frame_count)
        invalid = int((person_valid == 0).sum())
        _log("人体检测：有效 %d/%d 帧，无人 %d 帧（无人帧将保持上一有效姿态）"
             % (frame_count - invalid, frame_count, invalid))

        tmp_path = params_path + ".tmp.npz"
        np.savez(tmp_path,
                 vertices=vertices,
                 betas=arrays["betas"].numpy().astype(np.float32),
                 global_orient=arrays["global_orient"].numpy().astype(np.float32),
                 body_pose=arrays["body_pose"].numpy().astype(np.float32),
                 transl=arrays["transl"].numpy().astype(np.float32),
                 person_valid=person_valid,
                 person_score=person_score,
                 fps=np.array([30.0], dtype=np.float32),
                 frame_index=np.arange(frame_count, dtype=np.int64))
        os.replace(tmp_path, params_path)
        _log("写出 %s：vertices%s，betas%s"
             % (params_path, vertices.shape, tuple(arrays["betas"].shape)))
    finally:
        os.chdir(old_cwd)


if __name__ == "__main__":
    main()
