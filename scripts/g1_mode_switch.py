#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G1 控制权切换助手（在机器人主机 .46 上运行，只用 unitree_sdk2py）。

2026-12-04 起 g1_deploy_onnx_ref 与 GR00T-wbc 走同一条接管路线：

  * 预加载完成后 7101(FSM1) -> 7110(FSM1000)，命令走 rt/user_lowcmd；
  * 收尾 7111 -> 200 ms -> 501，期间持续发布 stance，不再 ReleaseMode /
    不再发 kp=0 阻尼；
  * 本脚本保留为只读状态检查与兜底交还（例如部署被 SIGKILL 后，
    官方服务处于释放态、GetFsmId 无响应时强制 SelectMode('ai')）。

用法：
  python3 scripts/g1_mode_switch.py status            # 只读
  python3 scripts/g1_mode_switch.py restore           # 只打印计划（dry-run）
  python3 scripts/g1_mode_switch.py restore --apply   # 真正交还官方运控

输出全部是 KEY=VALUE，控制台用 _kv() 解析；最后一行 RESULT=... 给人看。
restore 会让机器人重新站立，执行前必须吊装/有人扶稳、急停可触达。
"""
import argparse
import glob
import json
import os
import sys
import time

SDK_DIR = "/home/unitree/.local/lib/python3.8/site-packages"
if os.path.isdir(SDK_DIR) and SDK_DIR not in sys.path:
    sys.path.insert(0, SDK_DIR)

HEALTHY = (4, 500, 501, 802, 1000)
FSM_LABELS = {
    0: "零力矩", 1: "阻尼(软急停)", 2: "蹲下", 3: "落座", 4: "预备站立",
    500: "Start 平衡主控", 501: "常规运控", 706: "蹲起", 802: "走跑",
    1000: "用户接管(自定义运控)",
}


def kv(k, v):
    print("%s=%s" % (k, v))


def count_proc(needle):
    n = 0
    for p in glob.glob("/proc/[0-9]*"):
        try:
            exe = os.readlink(p + "/exe")
        except OSError:
            continue
        if needle in exe:
            n += 1
    return n


def mode_name(sw):
    """官方运动服务当前模式名；'' 表示已释放（无官方运控在跑）。"""
    try:
        code, data = sw.CheckMode()
    except Exception as e:  # noqa: BLE001
        return None, "%s: %s" % (type(e).__name__, e)
    if code != 0:
        return None, "CheckMode code=%s" % code
    if isinstance(data, dict):
        return data.get("name") or "", ""
    return "", ""


def get_fsm(loco):
    """FSM 读取：优先用方法，回退到底层 RPC 7001（部分 Python SDK 只有 SetFsmId）。"""
    try:
        code, val = loco.GetFsmId()
        if code == 0:
            return val
    except Exception:  # noqa: BLE001
        pass
    try:
        code, data = loco._Call(7001, "{}")
        if code != 0:
            return None
        return int(json.loads(data).get("data"))
    except Exception:  # noqa: BLE001
        return None


def switch_internal(loco, mode=2):
    """7111 SwitchToInternalCtrl(WALKRUN=2)：新 SDK 用方法，老 SDK 直接发 RPC。"""
    for modname in ("unitree_sdk2py.g1.loco.g1_loco_client",
                    "unitree_sdk2py.g1.loco.g1_loco_api"):
        try:
            mod = __import__(modname, fromlist=["InternalFsmMode"])
            return loco.SwitchToInternalCtrl(getattr(mod, "InternalFsmMode").WALKRUN)
        except (ImportError, AttributeError):
            continue
    try:
        return loco._Call(7111, json.dumps({"data": int(mode)}))[0]
    except Exception:  # noqa: BLE001
        return -1


def read_robot(iface):
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
    from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient

    ChannelFactoryInitialize(0, iface)
    sw = MotionSwitcherClient()
    sw.Init()
    loco = LocoClient()
    loco.Init()
    loco.SetTimeout(2.0)

    seen = {"n": 0}

    def on_state(_msg):
        seen["n"] += 1

    ChannelSubscriber("rt/lowstate", LowState_).Init(on_state, 1)
    t0 = time.time()
    while time.time() - t0 < 2.0 and seen["n"] == 0:
        time.sleep(0.05)
    return sw, loco, seen["n"]


def do_status(iface):
    sw, loco, low = read_robot(iface)
    name, err = mode_name(sw)
    fsm = get_fsm(loco)
    kv("OK", 1 if name is not None and fsm is not None else 0)
    kv("ACTION", "status")
    kv("MODE", "" if name is None else name)
    kv("MODE_LABEL", "已释放(自定义接管中)" if name == "" else (name or "未知"))
    kv("FSM", "" if fsm is None else fsm)
    kv("FSM_LABEL", FSM_LABELS.get(fsm, "未知"))
    kv("LOWSTATE", "ok" if low else "none")
    kv("DEPLOY_PROCS", count_proc("g1_deploy_onnx_ref"))
    kv("GWBC_PROCS", count_proc("gwbc_robot"))
    if err:
        kv("ERROR", err)
    kv("RESULT", "mode=%r fsm=%r lowstate=%d" % (name, fsm, low))
    return 0 if (name is not None and fsm is not None) else 2


def wait_mode(sw, want, timeout_s):
    t0 = time.time()
    name = None
    while time.time() - t0 < timeout_s:
        name, _err = mode_name(sw)
        if name == want:
            return name
        time.sleep(0.2)
    return name


def wait_fsm(loco, accept, timeout_s):
    t0 = time.time()
    fsm = None
    while time.time() - t0 < timeout_s:
        fsm = get_fsm(loco)
        if fsm in accept:
            return fsm
        time.sleep(0.2)
    return fsm


def do_restore(iface, apply):
    sw, loco, low = read_robot(iface)
    name, _err = mode_name(sw)
    fsm = get_fsm(loco)
    kv("ACTION", "restore")
    kv("BEFORE_MODE", "" if name is None else name)
    kv("BEFORE_FSM", "" if fsm is None else fsm)
    kv("DEPLOY_PROCS", count_proc("g1_deploy_onnx_ref"))
    kv("GWBC_PROCS", count_proc("gwbc_robot"))

    if count_proc("g1_deploy_onnx_ref") or count_proc("gwbc_robot"):
        kv("OK", 0)
        kv("ERROR", "还有自定义运控进程在跑：先停止部署 / gwbc_robot")
        kv("RESULT", "refused: writer still alive")
        return 3
    if not apply:
        kv("OK", 1)
        kv("DRYRUN", 1)
        kv("RESULT", "would SelectMode('ai') -> SwitchToInternalCtrl(WALKRUN) 7111 -> SetFsmId(501)")
        return 0

    # 1) 官方运动服务若被放掉（旧 deploy 的 ReleaseMode / 现存释放态），
    #    名字可能仍显示 'ai' 但 GetFsmId 已无响应，必须强制 SelectMode('ai')
    #    把服务拉回来。刚拉回时 Loco RPC 会短暂无响应，留 1 s 让服务就绪。
    if name != "ai" or fsm is None:
        code = None
        for _ in range(3):
            code, _ = sw.SelectMode("ai")
            if code == 0:
                break
            time.sleep(1.0)
        kv("SELECT_MODE_CODE", code)
        name = wait_mode(sw, "ai", 6.0)
        kv("AFTER_MODE", "" if name is None else name)
        if name != "ai":
            kv("OK", 0)
            kv("ERROR", "SelectMode('ai') 后 CheckMode 仍为 %r" % (name,))
            kv("RESULT", "restore failed: mode not ai")
            return 4
        time.sleep(1.0)

    fsm = get_fsm(loco)
    kv("FSM_AFTER_SELECT", "" if fsm is None else fsm)
    if fsm is None:
        t0 = time.time()
        while fsm is None and time.time() - t0 < 5.0:
            time.sleep(0.5)
            fsm = get_fsm(loco)
        kv("FSM_WAITED", "" if fsm is None else fsm)
    if fsm in (500, 501, 802):
        kv("AFTER_FSM", fsm)
        kv("AFTER_FSM_LABEL", FSM_LABELS.get(fsm, "未知"))
        kv("OK", 1)
        kv("RESULT", "restored: mode=ai fsm=%r (already healthy)" % (fsm,))
        return 0

    # 2) GR00T-wbc 已验证的收尾口径（robot_main.cpp Request::Release）：
    #    SwitchToInternalCtrl(WALKRUN) 发 7111，200 ms 后 SetFsmId(501)。
    code = switch_internal(loco)
    kv("SWITCH_INTERNAL_CODE", code)
    time.sleep(0.2)
    code = loco.SetFsmId(501)
    kv("SET_FSM_CODE", code)
    fsm = wait_fsm(loco, (500, 501, 802), 8.0)

    # 3) 未生效时只用 GR00T-wbc 同一序列重试（7111 -> 0.2s -> 501）。
    #    绝不发 SetFsmId(1) 阻尼/4 预备站立：阻尼=app 调试模式，机器人会失去支撑（用户明令禁止）。
    for attempt in (2, 3):
        if fsm in (500, 501, 802):
            break
        kv("RETRY", attempt)
        try:
            kv("SWITCH_INTERNAL_CODE_%d" % attempt, switch_internal(loco))
        except Exception as e:
            kv("SWITCH_INTERNAL_ERR_%d" % attempt, repr(e))
        time.sleep(0.25)
        try:
            kv("SET_FSM_CODE_%d" % attempt, loco.SetFsmId(501))
        except Exception as e:
            kv("SET_FSM_ERR_%d" % attempt, repr(e))
        fsm = wait_fsm(loco, (500, 501, 802), 5.0)

    kv("AFTER_FSM", "" if fsm is None else fsm)
    kv("AFTER_FSM_LABEL", FSM_LABELS.get(fsm, "未知"))
    ok = fsm in (500, 501, 802)
    kv("OK", 1 if ok else 0)
    if not ok:
        kv("ERROR", "官方模式已恢复但 FSM 未到 501（%r），现场用 App/遥控确认" % (fsm,))
    kv("RESULT", "restored: mode=ai fsm=%r" % (fsm,))
    return 0 if ok else 4


def main():
    ap = argparse.ArgumentParser(description="G1 control ownership helper (deploy route)")
    ap.add_argument("action", choices=["status", "restore"])
    ap.add_argument("--apply", action="store_true", help="restore 真正下发（默认 dry-run）")
    ap.add_argument("--iface", default=os.environ.get("DDS_IFACE", "eth0"))
    args = ap.parse_args()
    if args.action == "status":
        return do_status(args.iface)
    return do_restore(args.iface, args.apply)


if __name__ == "__main__":
    sys.exit(main())
