# -*- coding: utf-8 -*-
"""he_capture.py —— 手眼标定数据采集（眼在手上）

一次跑完：移动机械臂 -> 等稳定 -> 读【实际】位姿 -> 抓一张 K230 图 -> 存图+记一行 CSV

为什么必须读实际位姿：
    你们自己测过 IK 会静默少走 15~20mm（说明.md 3.2）。
    手眼标定的输入就是位姿，用命令值等于把误差直接灌进矩阵。

用法:
    # 1) 先干跑看位姿表（不动机械臂、不拍照）
    python he_capture.py --dry --poses poses_plan.csv

    # 2) 正式采集（推荐 640x480）
    python he_capture.py --poses poses_plan.csv --w 640 --h 480

    # 3) 如果串口抓图不稳，退回"按键拍照"模式
    python he_capture.py --poses poses_plan.csv --snap-method button

依赖: pyserial, opencv-python, numpy
输出: data/he/handeye_XX.jpg + data/he/poses.csv
"""
from __future__ import annotations

import argparse
import base64
import re
import io
import csv
import os
import statistics
import struct
import sys
import time

import cv2
import numpy as np
import serial
from serial.tools import list_ports

# ---------------- 机械臂协议（照抄你们跑通的 handle_grab.py） ----------------
HOST = 0xFF
CMD_SET_POSE = 0x08
CMD_GET_COORDS = 0x0B
CMD_ARM_RESET = 0x36          # = 54，你们文档里说的"上电必须 CMD 54"
SERVO_CLAW = 6


def frame(cmd, payload=b""):
    body = bytes([cmd]) + payload
    ln = len(body) + 1
    chk = (~(HOST + ln + sum(body))) & 0xFF
    return bytes([0xFF, 0xFF, HOST, ln]) + body + bytes([chk])


def find_arm_port():
    for p in list_ports.comports():
        desc = ((p.description or "") + " " + (p.hwid or "")).upper()
        if "CH340" in desc or p.vid == 0x1A86:
            return p.device
    return None


def find_k230_port():
    for p in list_ports.comports():
        if p.vid == 0x1209:
            return p.device
    for p in list_ports.comports():
        d = (p.description or "") + (p.hwid or "")
        if "USB 串行设备" in d or "USB Serial Device" in d:
            return p.device
    return None


class Arm:
    def __init__(self, port):
        self.ser = serial.Serial(port, 1_000_000, timeout=0.1)
        time.sleep(0.3)
        self.ser.reset_input_buffer()

    def pose(self, timeout=0.8):
        self.ser.write(frame(CMD_GET_COORDS))
        self.ser.flush()
        t0 = time.time()
        buf = bytearray()
        last = None
        while time.time() - t0 < timeout:
            buf.extend(self.ser.read(256))
            while True:
                i = buf.find(b"\xff\xff")
                if i < 0 or len(buf) - i < 5:
                    break
                ln = buf[i + 3]
                if ln == 0 or ln > 64:
                    buf = buf[i + 2:]
                    continue
                if len(buf) - i < 4 + ln:
                    break
                if buf[i + 4] == CMD_GET_COORDS:
                    pl = bytes(buf[i + 5:i + 3 + ln])
                    if len(pl) >= 12:
                        v = struct.unpack("<6h", pl[:12])
                        last = dict(x=v[0], y=v[1], z=v[2],
                                    pitch=v[3] / 10.0, roll=v[4], claw=v[5])
                buf = buf[i + 4 + ln:]
        return last

    def joints(self, timeout=0.8):
        """读取控制器报告的六个真实关节角（度）。

        0x41 的响应依次包含 6 组 ``(servo_value, angle_x10)``。
        手眼模型必须使用这里的真实关节角，不能用笛卡尔命令值代替。
        """
        cmd = 0x41
        self.ser.write(frame(cmd))
        self.ser.flush()
        t0 = time.time()
        buf = bytearray()
        last = None
        while time.time() - t0 < timeout:
            buf.extend(self.ser.read(256))
            while True:
                i = buf.find(b"\xff\xff")
                if i < 0 or len(buf) - i < 5:
                    break
                ln = buf[i + 3]
                if ln == 0 or ln > 64:
                    buf = buf[i + 2:]
                    continue
                if len(buf) - i < 4 + ln:
                    break
                if buf[i + 4] == cmd:
                    pl = bytes(buf[i + 5:i + 3 + ln])
                    if len(pl) >= 24:
                        v = struct.unpack("<12h", pl[:24])
                        last = [v[2 * k + 1] / 10.0 for k in range(6)]
                buf = buf[i + 4 + ln:]
        return last

    def move(self, x, y, z, pitch, roll, claw, ms=1200):
        pl = struct.pack("<7h", int(pitch * 10), int(x), int(y), int(z),
                         int(roll), int(claw), int(ms))
        self.ser.write(frame(CMD_SET_POSE, pl))
        self.ser.flush()

    def reset(self):
        self.ser.write(frame(CMD_ARM_RESET))
        self.ser.flush()
        time.sleep(2.5)

    def close(self):
        try:
            self.ser.close()
        except Exception:
            pass


# ---------------- K230 抓图（照抄你们跑通的 board_snap.py 的 base64 通道） ----------------
SNAP_CODE = r'''
import gc, time, ubinascii
from media.sensor import *
from media.media import *
s = None
try:
    s = Sensor(fps=30); s.reset()
    s.set_framesize(w={W}, h={H}, chn=CAM_CHN_ID_0)
    s.set_pixformat(Sensor.RGB888, chn=CAM_CHN_ID_0)
    MediaManager.init(); s.run(); time.sleep_ms(2200)
    img = s.snapshot(chn=CAM_CHN_ID_0)
    jpg = img.compress(quality={Q})
    b64 = ubinascii.b2a_base64(jpg).decode()
    print("B%d" % len(b64))
    i = 0
    while i < len(b64):
        print("J"+b64[i:i+200]); i += 200
    print("E")
except BaseException as e:
    print("SNAPFAIL", e)
finally:
    try:
        if s is not None:
            s.stop(); print("SENSOR_STOP")
    except Exception as e:
        print("stop fail", e)
    try:
        MediaManager.deinit(); print("MEDIA_DEINIT")
    except Exception as e:
        print("media deinit fail", e)
    gc.collect()
    print("SNAP_CLEAN")
'''


def k230_snap(port, out_path, w, h, quality, timeout=90.0):
    """从 K230 抓一帧存 out_path。成功返回 True。"""
    # 先删旧文件：失败了必须暴露，不能留旧图（你们踩过这个坑）
    if os.path.exists(out_path):
        os.remove(out_path)
    code = SNAP_CODE.format(W=w, H=h, Q=quality)
    try:
        sp = serial.Serial(port, 115200, timeout=0.4)
    except Exception as e:
        print(f"    串口打不开: {e}")
        return False
    time.sleep(0.5)
    sp.write(b"\x03")
    time.sleep(2.5)
    sp.read(8000)
    sp.reset_input_buffer()
    sp.write(b"\r\x05"); time.sleep(0.4)
    for line in code.split("\n"):
        sp.write((line + "\n").encode()); time.sleep(0.012)
    time.sleep(0.3); sp.write(b"\r\x04")

    buf = bytearray()
    parts = None
    ok = False
    t0 = time.time()
    while time.time() - t0 < timeout:
        c = sp.read(8192)
        if not c:
            continue
        buf.extend(c)
        while b"\n" in buf:
            line, _, rest = bytes(buf).partition(b"\n")
            buf = bytearray(rest)
            s = line.decode("ascii", "replace").strip()
            if not s:
                continue
            if s[0] == "B":
                parts = []
            elif s[0] == "J" and parts is not None:
                parts.append(s[1:])
            elif s[0] == "E" and parts is not None:
                with open(out_path, "wb") as fp:
                    fp.write(base64.b64decode("".join(parts)))
                ok = True
                parts = None
            elif s.startswith("SNAPFAIL"):
                print("    " + s)
            elif s.startswith("SNAP_CLEAN"):
                pass
    try:
        sp.write(b"\r\n")
        sp.close()
    except Exception:
        pass
    if not ok or not os.path.exists(out_path):
        print("    !! 抓图失败（没有生成新图）")
        return False
    return True


# ---------------- K230 YOLO 探针（判断瓶子/袋子） ----------------
# 用途：抓取前判断"当前视野中心有没有瓶子"，用来决定抓取类型（bottle / bag）
#
# ★ 实现要点（都是踩坑换来的）：
#   1. 注入方式必须用【文件上传 + exec(open(...).read())】，
#      不要用 \x05/\x04 粘贴模式 —— 长脚本会卡死在 snapshot()
#   2. 板端必须用 PipeLine + YOLOv8（objdet_app.py 验证过 1453 帧），
#      裸 Sensor + snapshot() 会永久阻塞，只能断电恢复
#   3. 板端脚本必须纯 ASCII
#
# 板端脚本: scripts/k230/K230端/nexarm_probe.py → /sdcard/nexarm_probe.py
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROBE_CANDIDATES = [
    # Workstation runtime: D:\AI\DSH\_merged_src
    os.path.join(_HERE, "..", "nexarm", "scripts", "k230", "K230端",
                 "nexarm_probe.py"),
    # Repository mirror / packaged layout.
    os.path.join(_HERE, "..", "scripts", "k230", "K230端",
                 "nexarm_probe.py"),
]
PROBE_BOARD_SRC = next(
    (os.path.normpath(p) for p in _PROBE_CANDIDATES if os.path.exists(p)),
    os.path.normpath(_PROBE_CANDIDATES[0]),
)
PROBE_BOARD_DST = "/sdcard/nexarm_probe.py"

COCO_NAMES = {0: "person", 24: "backpack", 26: "handbag", 27: "tie",
              28: "suitcase", 39: "bottle", 41: "cup", 45: "bowl",
              62: "tv", 63: "laptop", 73: "book"}


def _prb_cmd(sp, s, wait=0.4, n=3000):
    sp.reset_input_buffer()
    sp.write((s + "\r\n").encode("utf-8"))
    time.sleep(wait)
    try:
        return sp.read(n).decode("ascii", "replace")
    except Exception:
        return ""


def _prb_run_block(sp, src, wait=0.8, n=4000):
    return _prb_cmd(sp, "exec(%r)" % src, wait=wait, n=n)


def _prb_enter_repl(sp, tries=4):
    for i in range(tries):
        sp.reset_input_buffer()
        sp.write(b"\x03")
        time.sleep(0.6)
        sp.read(6000)
        sp.reset_input_buffer()
        sp.write(("\r\nprint('R%d')\r\n" % i).encode())
        time.sleep(0.8)
        if ("R%d" % i) in sp.read(6000).decode("ascii", "replace"):
            return True
    return False


def _prb_ck(sp, dst):
    src = ("try:\n"
           "    _h = open(%r,'rb')\n"
           "    try:\n"
           "        _d = _h.read()\n"
           "    finally:\n"
           "        _h.close()\n"
           "    print('CK ' + str(sum(_d)) + ' ' + str(len(_d)))\n"
           "except Exception as e:\n"
           "    print('CK none ' + repr(e))" % dst)
    r = _prb_run_block(sp, src, wait=1.0)
    for ln in r.splitlines():
        m = re.match(r"^CK (\d+) (\d+)$", ln.strip())
        if m:
            return (int(m.group(1)), int(m.group(2)))
    return None


def _prb_upload(sp, path, dst, per_line=0.12):
    lines = io.open(path, encoding="utf-8").read().splitlines()
    body = ("\n".join(lines) + "\n").encode("utf-8")
    host_ck = (sum(body), len(body))
    if _prb_ck(sp, dst) == host_ck:
        return True
    _prb_cmd(sp, "_w = open(%r, 'w')" % dst, wait=0.5)
    for ln in lines:
        r = _prb_cmd(sp, "_w.write(%r + '\\n')" % (ln,), wait=per_line, n=500)
        if "Traceback" in r:
            return False
    _prb_cmd(sp, "_w.close()", wait=0.5)
    return _prb_ck(sp, dst) == host_ck


def k230_probe_yolo(port, w=640, h=480, conf=0.30, frames=6,
                    timeout=60.0, verbose=True):
    """让 K230 抓几帧跑 YOLO，返回检测列表。

    返回 list[dict]（跨 frames 帧的所有检出，可能重复）:
        {"cid","name","conf","x","y","w","h","cx","cy","nx","ny"}
    失败返回 None。空列表 = 跑通了但什么都没检出。
    """
    if not os.path.exists(PROBE_BOARD_SRC):
        if verbose:
            print("    [probe] 板端脚本不存在:", PROBE_BOARD_SRC)
        return None
    try:
        sp = serial.Serial(port, 115200, timeout=0.3)
    except Exception as e:
        if verbose:
            print("    [probe] 串口打不开:", e)
        return None
    try:
        sp.dtr = True
        sp.rts = False
    except Exception:
        pass
    time.sleep(0.4)

    dets = []
    buf = bytearray()
    done = False
    try:
        if not _prb_enter_repl(sp):
            if verbose:
                print("    [probe] 进不了 REPL")
            return None
        if not _prb_upload(sp, PROBE_BOARD_SRC, PROBE_BOARD_DST):
            if verbose:
                print("    [probe] 上传失败")
            return None

        cfg = {"w": w, "h": h, "conf": conf, "frames": frames}
        sp.write(("PROBE_CFG=%r\r\n" % cfg).encode("utf-8"))
        time.sleep(0.3)
        sp.reset_input_buffer()
        sp.write(b"exec(open('%s').read())\r\n" % PROBE_BOARD_DST.encode())
        time.sleep(0.2)

        t0 = time.time()
        while time.time() - t0 < timeout:
            c = sp.read(8192)
            if not c:
                if done:
                    break
                continue
            buf.extend(c)
            while b"\n" in buf:
                line, _, rest = bytes(buf).partition(b"\n")
                buf = bytearray(rest)
                s = line.decode("ascii", "replace").strip()
                if not s:
                    continue
                if s.startswith("YOK,"):
                    try:
                        _, cid, cf, x, y, bw, bh = s.split(",")[:7]
                        cid = int(cid)
                        cf = float(cf)
                        x, y, bw, bh = int(x), int(y), int(bw), int(bh)
                        cx, cy = x + bw // 2, y + bh // 2
                        dets.append({
                            "cid": cid,
                            "name": COCO_NAMES.get(cid, "c%d" % cid),
                            "conf": cf, "x": x, "y": y, "w": bw, "h": bh,
                            "cx": cx, "cy": cy,
                            "nx": (cx / float(w)) if w else 0.0,
                            "ny": (cy / float(h)) if h else 0.0,
                        })
                    except Exception:
                        pass
                elif s.startswith("YOK_NONE"):
                    pass
                elif s.startswith("PROBE_FAIL"):
                    if verbose:
                        print("    [probe] 板端:", s)
                elif s.startswith("PROBE_INFER_OK"):
                    if verbose:
                        print("    [probe]", s)
                elif s.startswith("PROBE_DONE"):
                    done = True
        try:
            sp.write(b"\r\n")
        except Exception:
            pass
    except Exception as e:
        if verbose:
            print("    [probe] 异常:", repr(e))
        return None
    finally:
        try:
            sp.close()
        except Exception:
            pass

    if not done:
        if verbose:
            print("    [probe] 超时，没等到 PROBE_DONE")
        return None
    return dets


def probe_has_bottle(dets, conf=0.45, center_tol=0.48):
    """判断探针结果里有没有"可信的、位于画面中心的瓶子"。

    center_tol: 只接受中心点落在画面中间 ±tol 的瓶子，
                避免把背景里的瓶子当成目标。
    返回 (bool, 最佳瓶子检测 or None)
    """
    if not dets:
        return False, None
    best = None
    for d in dets:
        if d["cid"] != 39:          # 39 = bottle
            continue
        if d["conf"] < conf:
            continue
        if abs(d["nx"] - 0.5) > center_tol:
            continue
        if abs(d["ny"] - 0.5) > center_tol:
            continue
        if best is None or d["conf"] > best["conf"]:
            best = d
    return (best is not None), best

# ---------------- 位姿表 ----------------
def load_plan(path):
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as fp:
        rd = csv.DictReader(fp)
        for r in rd:
            rows.append(dict(
                idx=int(r["idx"]),
                x=float(r["x"]), y=float(r["y"]), z=float(r["z"]),
                pitch=float(r["pitch"]), roll=float(r.get("roll") or 0.0)))
    return rows


def board_ok_in_image(path, cols, rows):
    img = cv2.imread(path)
    if img is None:
        return False, None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if hasattr(cv2, "findChessboardCornersSB"):
        flags = (cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
                 | cv2.CALIB_CB_NORMALIZE_IMAGE)
        ok, _ = cv2.findChessboardCornersSB(gray, (cols, rows), flags=flags)
        if ok:
            return True, img.shape
    flags = (cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
    ok, _ = cv2.findChessboardCorners(gray, (cols, rows), flags=flags)
    return bool(ok), img.shape


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poses", default="poses_plan.csv")
    ap.add_argument("--out-dir", default="../data/he")
    ap.add_argument("--arm-port", default="auto")
    ap.add_argument("--k230-port", default="auto")
    ap.add_argument("--w", type=int, default=640)
    ap.add_argument("--h", type=int, default=480)
    ap.add_argument("--quality", type=int, default=85)
    ap.add_argument("--cols", type=int, default=6, help="棋盘格内角点列数")
    ap.add_argument("--rows", type=int, default=8, help="棋盘格内角点行数")
    ap.add_argument("--claw", type=float, default=-95, help="采集时夹爪固定位置")
    ap.add_argument("--settle", type=float, default=1.8, help="移动后等待秒数")
    ap.add_argument("--snap-method", choices=["repl", "button"], default="repl")
    ap.add_argument("--start", type=int, default=0, help="从第几个位姿开始")
    ap.add_argument("--dry", action="store_true", help="只打印位姿表，不动")
    ap.add_argument("--reset", action="store_true", help="开始前发 CMD 54 复位")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()

    plan = load_plan(args.poses)
    print(f"位姿表: {args.poses}  共 {len(plan)} 个")
    print(f"{'idx':>4} {'x':>6} {'y':>6} {'z':>6} {'pitch':>7} {'roll':>6}")
    for p in plan:
        print(f"{p['idx']:>4} {p['x']:>6.0f} {p['y']:>6.0f} {p['z']:>6.0f} "
              f"{p['pitch']:>7.1f} {p['roll']:>6.1f}")

    if args.dry:
        print("\n--dry：不动机械臂。确认这张表能覆盖住棋盘格再正式跑。")
        return 0

    arm_port = args.arm_port if args.arm_port != "auto" else find_arm_port()
    k230_port = None
    if args.snap_method == "repl":
        k230_port = args.k230_port if args.k230_port != "auto" else find_k230_port()
        if not k230_port:
            print("[X] 找不到 K230 串口。改用 --snap-method button，"
                  "或在 CanMV IDE 里跑 01_capture_chess.py 手动按键")
            return 1
    if not arm_port:
        print("[X] 找不到机械臂串口（CH340）")
        return 1
    print(f"\n机械臂={arm_port}  K230={k230_port}")

    if not args.yes:
        print("\n! 确认：棋盘格已经固定好、采集过程中不会碰它、"
              "手在旁边随时能断电。")
        if input("继续？(y/n) ").strip().lower() != "y":
            return 0

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "poses.csv")
    new_file = not os.path.exists(csv_path)

    arm = Arm(arm_port)
    if args.reset:
        print("\n[0] CMD 54 复位 ...")
        arm.reset()

    p0 = arm.pose()
    if not p0:
        print("[X] 读不到位姿 —— 机械臂没上电/串口不对/需要先复位")
        arm.close()
        return 1
    print(f"当前位姿 x={p0['x']} y={p0['y']} z={p0['z']} "
          f"pitch={p0['pitch']:.1f} roll={p0['roll']}")

    csv_fp = open(csv_path, "a", newline="", encoding="utf-8")
    writer = csv.writer(csv_fp)
    if new_file:
        writer.writerow(["idx", "img", "x", "y", "z", "pitch", "roll",
                         "spread_mm", "board_ok"])

    n_ok = 0
    n_bad = 0
    try:
        for k, p in enumerate(plan):
            if p["idx"] < args.start:
                continue
            name = f"handeye_{p['idx']:02d}.jpg"
            img_path = os.path.join(args.out_dir, name)
            print(f"\n[{p['idx']:02d}] -> ({p['x']:.0f},{p['y']:.0f},"
                  f"{p['z']:.0f}) pitch={p['pitch']:.1f} roll={p['roll']:.1f}")

            arm.move(p["x"], p["y"], p["z"], p["pitch"], p["roll"],
                     args.claw, ms=1400)
            time.sleep(args.settle)

            # 读三次实际位姿取中位数，并检查抖动
            ps = []
            for _ in range(3):
                q = arm.pose()
                if q:
                    ps.append(q)
                time.sleep(0.25)
            if not ps:
                print("    读不到位姿，跳过")
                n_bad += 1
                continue
            act = dict(
                x=statistics.median([q["x"] for q in ps]),
                y=statistics.median([q["y"] for q in ps]),
                z=statistics.median([q["z"] for q in ps]),
                pitch=statistics.median([q["pitch"] for q in ps]),
                roll=statistics.median([q["roll"] for q in ps]))
            spread = max(
                max(q["x"] for q in ps) - min(q["x"] for q in ps),
                max(q["z"] for q in ps) - min(q["z"] for q in ps))
            print(f"    实际 ({act['x']:.0f},{act['y']:.0f},{act['z']:.0f}) "
                  f"pitch={act['pitch']:.1f} roll={act['roll']:.0f}  "
                  f"抖动={spread:.1f}mm")
            if spread > 3.0:
                print("    [!] 抖动 > 3mm，机械臂还没停稳 —— "
                      "加大 --settle 或降低速度")

            # 抓图
            if args.snap_method == "repl":
                print("    抓图中（3~10 秒）...")
                got = k230_snap(k230_port, img_path, args.w, args.h,
                                args.quality)
            else:
                print(f"    请按 K230 板载按键拍照，然后把它拷成 "
                      f"{img_path}，完成后回车")
                input("    好了按回车：")
                got = os.path.exists(img_path)

            if not got:
                print("    抓图失败，跳过这个位姿")
                n_bad += 1
                continue

            ok, shape = board_ok_in_image(img_path, args.cols, args.rows)
            if shape:
                print(f"    图像 {shape[1]}x{shape[0]}")
            if ok:
                print("    棋盘格角点 OK")
                n_ok += 1
            else:
                print("    !! 这张里没检出棋盘格 —— 别用它，"
                      "调整位姿后重跑这一个")
                n_bad += 1

            writer.writerow([p["idx"], name, act["x"], act["y"], act["z"],
                             f"{act['pitch']:.1f}", act["roll"],
                             f"{spread:.1f}", int(ok)])
            csv_fp.flush()

    except KeyboardInterrupt:
        print("\n中断（已采到的都写进 CSV 了）")
    finally:
        csv_fp.close()
        arm.close()

    print(f"\n完成：可用 {n_ok} 张，有问题 {n_bad} 张")
    print(f"CSV: {csv_path}")
    if n_ok < 12:
        print("[!] 少于 12 个位姿，手眼解算不稳。建议 15~20 个")
    print("\n下一步: python he_solve.py --poses ..\\data\\he\\poses.csv "
          "--images ..\\data\\he --intrinsics camera_intrinsics.npz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
