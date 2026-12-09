# g1-gear-sonic

从一段抖音视频到宇树 G1 跳舞。这套工程不训练策略，只做一件事：把单目视频变成 SONIC 部署认识的参考动作，再按 50 Hz 按时发给机器人。

网页只有四步：传一个视频、解析成 ref29、网页里放一遍、让 G1 跳。动作编辑、自检页、批量任务、旧版薄桥路线都没带，那些跟主线无关。

## 链路

```
浏览器上传 mp4
  │
  ├─ 本机    ffmpeg 抽音轨 → timebase.json
  │
  ├─ .15     GEM-X / GVHMR 提人体 → SOMA / Newton 重定向
  │          → retarget/<clip>_ref29.csv（30 Hz，36 列）
  │
  ├─ 本机    sonic_stream_pub.py 重采样到 50 Hz，ZMQ XPUB :5556 发出
  │          topic pose / command / planner，1280 B JSON 头 + 小端二进制
  │
  └─ .46     g1_deploy_onnx_ref --input-type zmq_manager 订阅
             → SONIC encoder/decoder 推理 → action[29] → unitree_sdk2 DDS → G1
```

三台机器分工是死的：.15 只在解析时跑一次，本机只发参考流、不写 DDS，唯一写关节指令的是 .46 上的部署进程。哪一段不对，单独跑那一段的命令行就能定位。

| 机器 | 跑什么 | 需要 |
|---|---|---|
| 本机（控制台） | `web/server.py`、抽音轨、50 Hz 发流 | Python 3.9+、paramiko、numpy、pyzmq、ffmpeg |
| .15（RTX 3090） | 一次性视频→动作转换 | GEM-X / GVHMR / SOMA Retargeter / Newton / GR00T-WholeBodyControl |
| .46（G1，Ubuntu 20.04） | 订阅参考流、SONIC 推理、写 DDS | 编译好的 `g1_deploy_onnx_ref`、ONNX/TRT、unitree_sdk2 |

## 目录

```
configs/console.json        两台远端机器的地址、账号、命令路径
web/server.py               HTTP 服务 + 解析/演出编排（Python 标准库）
web/static/                 单页，原生 HTML/CSS/JS，2D canvas 画骨架
assets/g1/g1_29dof.xml      G1 MJCF，正运动学算骨架用（36 KB，不是权重）
scripts/
  audio_extract.py          抽 48 kHz 音轨，写 timebase.json
  video2motion_entry.py     视频 → SMPL npz + ref29 csv 的总入口（跑在 .15）
  gvhmr_extract.py          GVHMR 提 SMPL-X 顶点
  gemx_extract.py           GEM-X → SOMA，含 Newton 重定向到 G1
  retarget_morph.py         骨长匹配 / 腰部去偏置 / 幅值增益
  retarget_footlock.py      脚锁定
  dataio.py                 ref29 读取、G1 FK、npz 读取（纯标准库）
  ref_to_skeleton.py        ref29 → 网页骨架载荷
  sonic_stream_pub.py       50 Hz ZMQ 发流 + :8781 控制口（跑在本机）
  g1_mode_switch.py         读运控模式、演出后 SelectMode('ai') 交还
models/                     空目录，权重自己下，见下一节
data/uploads/               上传的视频和全部产物
```

脚本取自已有的 gear-sonic 工程，只留了这条主线；`configs/console.json` 去掉了编辑器、一键安装、批量任务那堆配置。

## 跑起来

### 1. 本机

```bash
pip install paramiko numpy pyzmq
# ffmpeg / ffprobe 放进 PATH，抽音轨用
python web/server.py --port 8780
```

打开 `http://127.0.0.1:8780`。点右上角「连接配置」填 .15 和 .46 的 IP、账号、密码，保存后写进 `configs/console.json`。密码默认留空，别把填好的配置提交到仓库。

`configs/console.json` 里几个容易填错的：

| 键 | 含义 |
|---|---|
| `hosts.train.python` | .15 上跑 `video2motion_entry.py` 的解释器，标准库就够，一般 `python3` |
| `hosts.train.gemx_python` | 装了 GEM-X / torch 的那个 venv 的 python，例如 `/root/xxj/gemx-venv/bin/python` |
| `hosts.train.gemx_root` / `gvhmr_root` / `gear_root` | 三个仓库的绝对路径 |
| `hosts.train.dest` | 本项目同步到 .15 的位置，脚本会推到 `<dest>/scripts/`，视频推到 `<dest>/data/uploads/<clip>/` |
| `hosts.robot.deploy_dir` | .46 上编好部署程序的目录 |
| `hosts.robot.iface` | 写 DDS 的网卡，联调填 `lo` 静默跑 |
| `deploy.stream_host` | .46 回连的发流地址；留空时控制台自动取本机网卡 IP |
| `extract.adapter` | `gvhmr`（默认）/ `gemx` / `auto`；`gvhmr` 配 `static_cam: true` 跳过视觉里程计 |

### 2. .15 转换机

按各仓库自己的 INSTALL 装，需要 NVIDIA GPU、Python 3.12、torch 2.10 + cu128、`ffmpeg`：

- GEM-X：https://github.com/NVlabs/GEM-X （`main` 和 `legacy` 两个分支都要，`legacy` 提供 soma-retargeter）
- soma-retargeter：https://github.com/NVIDIA/soma-retargeter
- GVHMR：https://github.com/zju3dv/GVHMR ，安装说明 https://github.com/zju3dv/GVHMR/blob/main/docs/INSTALL.md
- GR00T-WholeBodyControl：https://github.com/NVlabs/GR00T-WholeBodyControl

G1 的 mjcf / meshes 软链到 `$GEAR/gear_sonic/data/assets/robot_description/`。参考工程里有个一键安装脚本 `env_setup_15.sh`，这里没带，按上面仓库装一遍即可。

### 3. .46 机器人

编译 GR00T-WholeBodyControl 的 C++ 部署栈，产物是 `<deploy_dir>/target/release/g1_deploy_onnx_ref`。运行时：

```bash
./target/release/g1_deploy_onnx_ref eth0 \
  policy/release/model_decoder.onnx reference/only_stand \
  --obs-config policy/release/observation_config.yaml \
  --encoder-file policy/release/model_encoder.onnx \
  --input-type zmq_manager --output-type zmq \
  --zmq-host <本机 IP> --zmq-port 5556
```

控制台点「在 G1 上演出」会自动 SSH 拉起这条命令，不用手写。需要打两个补丁（见「已知坑」）。

## 模型和大文件：仓库里没有，自己下

`models/` 只有 `.gitkeep`，`assets/g1/lib.glb`（79 MB）和 G1 网格也没带——网页用 2D canvas 画骨架，用不上。下面所有权重都不进 git，按表下载后放到指定目录。

### A. 放本项目 `models/`

GVHMR 官方要求 `inputs/checkpoints/gvhmr/`、`hmr2/` 这种分层目录；本项目 `scripts/gvhmr_extract.py` 的 `_link_central_models()` 会把 `models/` 下的文件软链过去，所以**平铺放在 `models/` 就行**。想放到别处，设环境变量 `GEAR_SONIC_MODELS`。

| 文件 | 大小 | 下载地址 | 放到 |
|---|---|---|---|
| `SMPLX_NEUTRAL.npz` | 109 MB | https://smpl-x.is.tue.mpg.de/ （需注册并同意许可） | `models/` |
| `gvhmr_siga24_release.ckpt` | 164 MB | GVHMR 官方 Drive 整包：https://drive.google.com/drive/folders/1eebJ13FUEXrKBawHpJroW0sNSxLjh9xD?usp=drive_link | `models/` |
| `epoch=10-step=25000.ckpt` | 2.7 GB | 同上（整包里的 `hmr2/`） | `models/` |
| `vitpose-h-multi-coco.pth` | 2.5 GB | 同上（整包里的 `vitpose/`） | `models/` |
| `yolov8x.pt` | 137 MB | 同上（整包里的 `yolo/`），或 ultralytics 首次运行自动下载 | `models/` |
| `dpvo.pth` | 14 MB | 同上（可选；`static_cam: true` 时不跑 DPVO） | `models/` |

Drive 整包下下来是分目录的，把里面的文件拷到 `models/` 根目录即可。SMPL-X 是授权模型，别拿别的 `.npz` 顶替。

### B. 放 .15 的 GEM-X 目录（`<gemx_root>/...`）

国内访问把 `huggingface.co` 换成 `hf-mirror.com`，下面给的是直链形式。

| 文件 | 下载地址 | 放到 |
|---|---|---|
| `body_s240000.ckpt` | https://huggingface.co/nvidia/GEM-X/resolve/main/body_s240000.ckpt | `<GEM-X>/weights/` |
| `vitpose.pth` | https://huggingface.co/nvidia/GEM-X/resolve/main/vitpose.pth | `<GEM-X>/weights/` |
| `motion_native77_e774_s292175.ckpt` | https://huggingface.co/nvidia/GEM-X/resolve/main/motion_native77_e774_s292175.ckpt | `<GEM-X>/weights/` |
| `motion_stats_raw.npz` | https://huggingface.co/nvidia/GEM-X/resolve/main/motion_stats_raw.npz | `<GEM-X>/weights/` |
| `yolox_humanart.onnx` | https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_x_8xb8-300e_humanart-a39d44ed.zip （解压取 `.onnx`） | `<GEM-X>/weights/` |
| `SOMA_neutral.npz` | https://huggingface.co/nvidia/SOMA-X/resolve/v0.3.3/SOMA_neutral.npz | `<GEM-X>/assets/soma/` |
| `SOMA_template_rig.usda` | https://huggingface.co/nvidia/SOMA-X/resolve/v0.3.3/SOMA_template_rig.usda | `<GEM-X>/assets/soma/` |
| `SOMA_procedural_transforms.json` | https://huggingface.co/nvidia/SOMA-X/resolve/v0.3.3/SOMA_procedural_transforms.json | `<GEM-X>/assets/soma/` |

SOMA-X v0.3.3 里还带 `SMPLX/base_body.obj` 和 `SMPLX/SOMA_wrap.obj`，`gemx_extract.py` 的 PoseInversion 要读，放到 `<GEM-X>/assets/soma/SMPLX/`。仓库页：https://huggingface.co/nvidia/SOMA-X/tree/v0.3.3

### C. 放 .46 的部署目录（`<deploy_dir>/policy/release/`）

SONIC 策略在 HuggingFace `nvidia/GEAR-SONIC`：https://huggingface.co/nvidia/GEAR-SONIC

```bash
pip install huggingface_hub
# GR00T-WholeBodyControl 仓库根目录自带下载脚本，会自动放到 policy/release/
python download_from_hf.py --output-dir <deploy_dir>
# 或者手动：
hf download nvidia/GEAR-SONIC model_encoder.onnx model_decoder.onnx observation_config.yaml \
  --local-dir <deploy_dir>/policy/release
```

三个文件必须同属一个变体：`model_encoder.onnx`、`model_decoder.onnx`、`observation_config.yaml`。TRT engine 首次运行自动构建（FP16），不用提前准备。

### D. 可选的 3D 模型

网页不需要。要自己接 3D 视图再去下：https://unistore.unitree.com/models/g1_description/g1_29dof.urdf 和同目录的 `lib.glb`。本项目带的是 `assets/g1/g1_29dof.xml`（MJCF，36 KB）。

## 网页四步

1. **上传**：拖一个视频进去，点「上传并开始解析」。片段名按时间自动生成，原文件名存在 `meta.json`。建议 ≤60 秒、单人、全身入镜、固定机位。
2. **解析**：本机抽音轨写 `timebase.json`；把 `scripts/` 和视频同步到 .15；跑 `video2motion_entry.py`；把 `ref29.csv` / `smpl.npz` / `timebase.json` 拉回。日志逐行刷在页面上，失败直接看日志。
3. **演示**：左边原视频，右边 ref29 经 G1 FK 算出的 2D 骨架，同一条播放轴。蓝=左，红=右。动作和视频对不上，这一步就能看出来，不用上机器人。
4. **演出**：先点「刷新预检」，五项里除「音轨」外都要绿；勾安全确认，点「在 G1 上演出」。控制台起发流、等 .46 订阅、必要时自动拉起部署、`/play` 预载整段，网页按 `content_epoch` 同步视频与骨架。「急停」和自然播完都会发 `/stop`、等部署退出、`SelectMode('ai')` 交还运控。

不想走网页，也能命令行单跑每一段：

```bash
# 本机：抽音轨
python scripts/audio_extract.py --clip-dir data/uploads/<clip> --force

# .15：视频 → ref29
GEMX_PYTHON=/root/xxj/gemx-venv/bin/python GEMX_ROOT=/root/xxj/GEM-X \
GVHMR_PYTHON=/root/xxj/gvhmr-venv/bin/python GVHMR_ROOT=/root/xxj/GVHMR \
GEAR_SONIC_ROOT=/root/xxj/GR00T-WholeBodyControl \
python3 scripts/video2motion_entry.py --clip-dir data/uploads/<clip> \
  --fps 30 --adapter gvhmr --gvhmr-static-cam

# 本机：起 50 Hz 发流
python scripts/sonic_stream_pub.py --clip-dir data/uploads/<clip> \
  --port 5556 --http-port 8781
curl http://127.0.0.1:8781/status          # 看 robot_connected
curl "http://127.0.0.1:8781/play?start_in=3"
curl http://127.0.0.1:8781/stop

# .46：交还运控
python3 scripts/g1_mode_switch.py restore --apply --iface eth0
```

## 产物

```
data/uploads/<clip>/
  capture/<clip>.mp4          原视频
  audio/<clip>.wav            48 kHz 单声道
  audio/audio.json
  timebase.json               fps / n_frames / duration_s / audio / offset_s
  motion/<clip>_smpl.npz      SMPL 关节序列，提取附带产物，部署不读
  retarget/<clip>_ref29.csv   部署只读这一份
  meta.json
```

`ref29.csv` 36 列 = `root_xyz(3) + root_quat_xyzw(4) + dof(29)`，30 Hz。发流端读第 7~36 列的 29 个关节角，按 `MUJOCO_TO_ISAACLAB` 置换成部署存储序后重采样到 50 Hz。

## 已知坑

1. **obs 配置必须配对**：`observation_config.yaml` 的 encoder 输入是 1762 维 / 14 项观测。官方 `sonic_release` 那份是 1751 维，配错启动就报维度错。
2. **zmq_manager 要打补丁**：无 planner 时不能停下，得回落到 `STREAMED_MOTION`；`command` 的 `pause` 字段也要 .46 部署支持，否则真机暂停无效。换机重装时补丁要同步打。
3. **停部署别用 `pkill -f`**：相对路径匹配不到。按 `/proc/*/exe` 扫 `g1_deploy_onnx_ref` 精确 kill，`web/server.py` 里已经这么写。
4. **只支持原地跳**：参考流没有显式根平移。想要走位得另做。
5. **脚会穿地、会打滑**：ref29 是重定向产物不是仿真真值，没有足端接触约束和限位优化；单目重建对脚部信号最弱，下半身误差本来就偏大。
6. **交还运控会让机器人重新站立**：`SelectMode('ai')` 之后 FSM 应回到 501。急停和播完自动收尾都做了这步，失败会在页面上写明，需要手动补跑 `g1_mode_switch.py restore --apply`。
7. **ffmpeg 没装也能跑**：网页里 `<video>` 用视频自带音轨出声，只是 `timebase.json` 的音轨字段为空，严格的音画对齐无从校验。
8. **联调先 `iface lo`**：静默跑、不下关节指令。吊装后 3~5 秒短窗口验收之前，一切结论只能叫 sim2sim 复现，别说真机验证通过。
9. **视频格式**：浏览器预览建议 mp4（H.264）；mkv/avi 能上传、能提取，但网页里可能放不出来。

## 边界

不训练策略，不解析 BVH / pkl / 训练 npz，不做动作编辑和版本，不做离线仿真对比，不管理数据集。本机不跑 GEM-X 也不跑 SONIC。控制台只认 `retarget/<clip>_ref29.csv`，这条约束看着死板，其实是整条链能保持简单的原因。
