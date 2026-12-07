# -*- coding: utf-8 -*-
"""arm_look.py —— 把臂挪到一个位姿并抓图（真实的硬件操作）

安全设计：
  - 只走一段，越界直接拒绝，不裁剪
  - 移动前打印当前位置与目标位移，便于判断风险
  - 到位后等 settle 秒再抓图，避免运动模糊

用法:
    python arm_look.py --pose 154 0 182 -40 0 --snap view1.jpg
    python arm_look.py --only-pitch -40
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))

from he_capture import Arm, find_arm_port, find_k230_port  # noqa: E402

LIM = dict(x=(100, 400), y=(-450, 450), z=(20, 500),
           pitch=(-95, 5), roll=(-60, 60))

_CAM = {}


def cam_open():
    if _CAM.get("sp"):
        return _CAM["sp"]
    from pull_file import open_serial, to_repl
    import live_view as LV
    kp = find_k230_port()
    if not kp:
        print("    [X] 没找到 K230")
        return None
    sp = open_serial(kp, wait_s=15)
    if sp is None:
        print("    [X] K230 串口被占用（先在 IDE 点断开连接）")
        return None
    if not to_repl(sp):
        print("    [X] REPL 无响应（main.py 还在跑？先 Ctrl-C）")
        sp.close()
        return None
    LV.send_exec(sp, LV.INIT_CODE)
    t0, buf = time.time(), bytearray()
    while time.time() - t0 < 25:
        c = sp.read(4096)
        if c:
            buf.extend(c)
            if b"INIT_OK" in bytes(buf):
                _CAM["sp"] = sp
                _CAM["LV"] = LV
                return sp
    print("    [X] 相机初始化失败")
    print(buf.decode("ascii", "replace")[-300:])
    sp.close()
    return None


def cam_close():
    sp = _CAM.get("sp")
    if not sp:
        return
    LV = _CAM.get("LV")
    try:
        LV.send_exec(sp, LV.CLEAN_CODE)
        time.sleep(0.8)
        sp.read(4000)
    except Exception:
        pass
    try:
        sp.write(b"\r\n")
        sp.close()
    except Exception:
        pass
    _CAM.clear()


def snap(path):
    sp = cam_open()
    if sp is None:
        return False
    LV = _CAM["LV"]
    img = None
    for _ in range(4):
        img = LV.grab_frame(sp)
        if img is not None:
            break
        time.sleep(0.3)
    if img is None:
        print("    [X] 抓图失败")
        return False
    cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"    [v] {path}  {img.shape[1]}x{img.shape[0]}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", nargs=5, type=float, default=None,
                    metavar=("X", "Y", "Z", "PITCH", "ROLL"))
    ap.add_argument("--only-pitch", type=float, default=None)
    ap.add_argument("--ms", type=int, default=2500)
    ap.add_argument("--settle", type=float, default=2.0)
    ap.add_argument("--snap", default="")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()

    port = find_arm_port()
    if not port:
        print("[X] 没找到机械臂")
        return 1
    arm = Arm(port)
    cur = arm.pose(1.5)
    if not cur:
        print("[X] 读不到位姿")
        arm.close()
        return 1
    print(f"当前: x={cur['x']} y={cur['y']} z={cur['z']} "
          f"pitch={cur['pitch']} roll={cur['roll']} claw={cur['claw']}")

    if args.only_pitch is not None:
        tgt = dict(x=cur["x"], y=cur["y"], z=cur["z"],
                   pitch=args.only_pitch, roll=cur["roll"])
    elif args.pose:
        tgt = dict(x=args.pose[0], y=args.pose[1], z=args.pose[2],
                   pitch=args.pose[3], roll=args.pose[4])
    else:
        print("（没给目标位姿，只读）")
        arm.close()
        return 0

    bad = []
    for k, (lo, hi) in LIM.items():
        if not (lo <= tgt[k] <= hi):
            bad.append(f"{k}={tgt[k]:.0f} 超出 [{lo},{hi}]")
    if bad:
        print("[X] 目标越界，拒绝执行: " + "; ".join(bad))
        arm.close()
        return 1

    print(f"目标: x={tgt['x']:.0f} y={tgt['y']:.0f} z={tgt['z']:.0f} "
          f"pitch={tgt['pitch']:.1f} roll={tgt['roll']:.0f}")
    print(f"位移: dx={tgt['x']-cur['x']:+.0f} dz={tgt['z']-cur['z']:+.0f} "
          f"dpitch={tgt['pitch']-cur['pitch']:+.1f}")

    if args.dry:
        print("（dry run，不执行）")
        arm.close()
        return 0

    arm.move(int(round(tgt["x"])), int(round(tgt["y"])),
             int(round(tgt["z"])), float(tgt["pitch"]),
             int(round(tgt["roll"])), cur["claw"], args.ms)
    time.sleep(args.ms / 1000.0 + args.settle)
    after = arm.pose(1.5)
    if after:
        print(f"到位: x={after['x']} y={after['y']} z={after['z']} "
              f"pitch={after['pitch']} roll={after['roll']}")
    arm.close()

    if args.snap:
        snap(args.snap)
        cam_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
