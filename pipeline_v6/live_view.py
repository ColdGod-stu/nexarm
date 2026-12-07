# -*- coding: utf-8 -*-
"""live_view.py —— 电脑上开一个实时取景窗口（不用拔卡、不用 IDE 预览）

原理：
    通过串口让板子抓一帧 -> base64 传回电脑 -> 电脑显示
    每帧约 1 秒，够你摆位置用。

    关键：电脑端会用 OpenCV 实时检测 6x8 角点，
    并且在窗口上直接告诉你"这张能不能用于标定"：
        绿字 OK   -> 板子完整、大小合适，可以拍
        红字 未检出 -> 板子出界 / 太远 / 太歪，调整

用法（先在 IDE 点「断开连接」）：
    python live_view.py --wait 60
    python live_view.py --square 26.35 --cols 6 --rows 8

按 q 退出。
"""
from __future__ import annotations

import argparse
import base64
import math
import os
import sys
import time

import cv2
import numpy as np
import serial
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pull_file import open_serial, to_repl, find_k230  # noqa: E402

cv2.ocl.setUseOpenCL(False)

# 标定用内参（用来把"棋盘格看起来多歪"换算成真实的相对倾角）
_KNPZ = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "..", "pc", "camera_intrinsics.npz")
try:
    _z = np.load(_KNPZ)
    K_INTR, D_INTR = _z["K"], _z["D"]
except Exception:
    K_INTR = D_INTR = None

TILT_MIN, TILT_MAX = 18.0, 50.0   # 相对相机光轴的倾角，低于18°焦距定不下来


def tilt_of(corners, cols, rows, square):
    """棋盘格相对【相机光轴】的倾角（度）

    内参标定要求每张倾斜 20~40°，低于 20° 时焦距和距离可互相抵消，
    标出来的 fx 会乱跳（上一轮 fx 在 206~651 之间跳就是这个原因）。
    """
    if K_INTR is None or corners is None:
        return None
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square)
    ip = corners.reshape(-1, 1, 2).astype(np.float32)
    try:
        ok, rvec, tvec = cv2.solvePnP(objp, ip, K_INTR, D_INTR,
                                      flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None
        R, _ = cv2.Rodrigues(rvec)
        n = R[:, 2]                      # 板面法向（相机系）
        c = min(1.0, abs(float(n[2])))
        return math.degrees(math.acos(c))
    except cv2.error:
        return None

INIT_CODE = ("import time, gc, ubinascii\n"
             "from media.sensor import *\n"
             "from media.media import *\n"
             "s = Sensor(fps=30)\n"
             "s.reset()\n"
             "s.set_framesize(w=640, h=480, chn=CAM_CHN_ID_0)\n"
             "s.set_pixformat(Sensor.RGB565, chn=CAM_CHN_ID_0)\n"
             "MediaManager.init()\n"
             "s.run()\n"
             "for _ in range(15):\n"
             "    time.sleep_ms(100)\n"
             "print('INIT_OK')\n"
             "print('CMD_DONE_Z')\n")

FRAME_CODE = ("im = s.snapshot(chn=CAM_CHN_ID_0)\n"
              "jpg = im.compress(quality=88)\n"
              "b = ubinascii.b2a_base64(jpg).decode()\n"
              "print('B%d' % len(b))\n"
              "i = 0\n"
              "while i < len(b):\n"
              "    print('J' + b[i:i+180])\n"
              "    i += 180\n"
              "print('E')\n"
              "print('CMD_DONE_Z')\n")

CLEAN_CODE = ("try:\n"
              "    s.stop()\n"
              "except Exception:\n"
              "    pass\n"
              "try:\n"
              "    MediaManager.deinit()\n"
              "except Exception:\n"
              "    pass\n"
              "print('CLEAN_Z')\n")


def send_exec(sp, code):
    sp.reset_input_buffer()
    sp.write(("exec(" + repr(code) + ")\r\n").encode())


def grab_frame(sp, timeout=8.0):
    """让板子抓一帧并传回来，返回 BGR 图或 None"""
    send_exec(sp, FRAME_CODE)
    buf = bytearray()
    parts = None
    t0 = time.time()
    while time.time() - t0 < timeout:
        c = sp.read(8192)
        if not c:
            if b"CMD_DONE_Z" in bytes(buf) and parts is None:
                break
            time.sleep(0.02)
            continue
        buf.extend(c)
        while b"\n" in buf:
            line, _, rest = bytes(buf).partition(b"\n")
            buf = bytearray(rest)
            s = line.decode("ascii", "replace").strip()
            if not s:
                continue
            if s[0] == "J" and (s[1:2].isalnum() or s[1:2] in "+/="):
                if parts is None:
                    parts = []
                parts.append(s[1:])
            elif s == "E" and parts is not None:
                raw = base64.b64decode("".join(parts))
                parts = None
                arr = np.frombuffer(raw, np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                return img
    return None


FONT = None
for _fp in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\simsun.ttc"):
    if os.path.exists(_fp):
        try:
            FONT = ImageFont.truetype(_fp, 24)
            break
        except BaseException:
            pass


def zone_of(corners, W, H):
    """板子中心落在九宫格的哪一格 -> (col, row)，左上为 (0,0)"""
    cx, cy = float(corners[:, 0].mean()), float(corners[:, 1].mean())
    c = min(2, max(0, int(cx / W * 3)))
    r = min(2, max(0, int(cy / H * 3)))
    return (c, r)


def _draw_zone_map(d, W, zones, cur):
    """右上角画九宫格覆盖进度：绿=已拍，灰=还没拍，黄框=当前所在格"""
    s, g = 16, 4
    x0 = W - (3 * s + 2 * g) - 10
    y0 = 54
    for r in range(3):
        for c in range(3):
            x = x0 + c * (s + g)
            y = y0 + r * (s + g)
            fill = (0, 190, 0) if (c, r) in zones else (80, 80, 80)
            d.rectangle([x, y, x + s, y + s], fill=fill)
            if cur == (c, r):
                d.rectangle([x - 2, y - 2, x + s + 2, y + s + 2],
                            outline=(255, 220, 0))


def draw_hud(img, msg, ok, n_all, n_ok, n_saved, zones=None, cur=None):
    """用 PIL 画中文（cv2.putText 不支持中文，会变方块）"""
    if FONT is None:
        vis = img.copy()
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 40), (0, 0, 0), -1)
        cv2.putText(vis, ("OK" if ok else "NO"), (8, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 255, 0) if ok else (0, 0, 255), 2)
        return vis
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    d = ImageDraw.Draw(pil)
    d.rectangle([0, 0, pil.width, 44], fill=(0, 0, 0))
    col = (0, 255, 0) if ok else (255, 80, 80)
    d.text((10, 8), msg, font=FONT, fill=col)
    nzone = len(zones) if zones is not None else 0
    foot = ("帧 %d  合格 %d  已存 %d  覆盖 %d/9    [s]保存  [q]退出"
            % (n_all, n_ok, n_saved, nzone))
    d.rectangle([0, pil.height - 36, pil.width, pil.height], fill=(0, 0, 0))
    d.text((10, pil.height - 33), foot, font=FONT, fill=(200, 200, 200))
    if zones is not None:
        _draw_zone_map(d, pil.width, zones, cur)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def status_of(img, cols, rows):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = g.shape
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    corners = None
    ok, c = cv2.findChessboardCorners(g, (cols, rows), flags=flags)
    if ok:
        corners = c.reshape(-1, 2)
    else:
        if hasattr(cv2, "findChessboardCornersSB"):
            fl = (cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
                  | cv2.CALIB_CB_NORMALIZE_IMAGE)
            ok2, c2 = cv2.findChessboardCornersSB(g, (cols, rows), flags=fl)
            if ok2:
                corners = c2.reshape(-1, 2)
    if corners is None:
        return False, "未检出：板子不完整 / 太远 / 太歪", None, None
    x0, y0 = corners.min(axis=0)
    x1, y1 = corners.max(axis=0)
    margin = min(x0, y0, W - 1 - x1, H - 1 - y1)
    bh = y1 - y0
    if margin < 6:
        return False, "检出但不完整（贴边 %dpx）" % margin, corners, bh
    if bh < 120:
        return False, "太远（板高 %dpx < 120）" % bh, corners, bh
    if bh > 340:
        return False, "太近（板高 %dpx > 340）" % bh, corners, bh
    return True, "OK  板高 %dpx  边距 %dpx" % (bh, margin), corners, bh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="auto")
    ap.add_argument("--wait", type=float, default=60.0)
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--out", default="../data/intr6",
                    help="按 s 时保存到哪个目录")
    ap.add_argument("--square", type=float, default=26.35,
                    help="方格边长 mm（只用于算倾角，不影响成像）")
    args = ap.parse_args()

    port = args.port if args.port != "auto" else find_k230()
    if not port:
        print("[X] 找不到 K230（VID 0x1209）")
        return 1
    print("端口:", port)
    sp = open_serial(port, wait_s=args.wait)
    if sp is None:
        print("[X] 端口被占用：请先在 IDE 点「断开连接」")
        return 1
    if not to_repl(sp):
        print("[X] REPL 无响应")
        sp.close()
        return 1
    print("REPL OK，初始化相机 ...")

    send_exec(sp, INIT_CODE)
    t0 = time.time()
    ok = False
    buf = bytearray()
    while time.time() - t0 < 25:
        c = sp.read(4096)
        if not c:
            continue
        buf.extend(c)
        if b"INIT_OK" in bytes(buf):
            ok = True
            break
    if not ok:
        print("[X] 相机初始化失败。可能传感器被占着，先复位板子")
        print(buf.decode("ascii", "replace")[-500:])
        sp.close()
        return 1
    print("相机就绪。窗口里看画面，按 q 退出。")

    win = "K230 Live  (q = quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 640, 560)
    n_ok = 0
    n_all = 0
    n_saved = 0
    zones = set()          # 已拍到的九宫格
    try:
        while True:
            img = grab_frame(sp)
            n_all += 1
            if img is None:
                print("  [!] 这一帧没拿到，重试")
                continue
            good, msg, corners, bh = status_of(img, args.cols, args.rows)
            tilt = tilt_of(corners, args.cols, args.rows, args.square)
            if tilt is not None:
                msg += "  倾角 %.0f°" % tilt
                if good and not (TILT_MIN <= tilt <= TILT_MAX):
                    good = False
                    msg += "  <- 倾角要在 %d~%d°" % (TILT_MIN, TILT_MAX)
            cur = None
            if corners is not None:
                cur = zone_of(corners, img.shape[1], img.shape[0])
            vis = img.copy()
            if corners is not None:
                for p in corners.astype(int):
                    cv2.circle(vis, tuple(p), 3, (0, 255, 255), -1)
            if good:
                n_ok += 1
            vis = draw_hud(vis, msg, good, n_all, n_ok, n_saved, zones, cur)
            cv2.imshow(win, vis)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("s"):
                if not good:
                    print("  [x] 当前画面不合格，不能存：%s" % msg)
                else:
                    os.makedirs(args.out, exist_ok=True)
                    fn = os.path.join(args.out,
                                      "intr_%02d.jpg" % n_saved)
                    cv2.imwrite(fn, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    n_saved += 1
                    if cur is not None:
                        zones.add(cur)
                    print("  [v] 已保存 %s   (%s)  覆盖 %d/9"
                          % (fn, msg, len(zones)))
    except KeyboardInterrupt:
        pass
    finally:
        try:
            send_exec(sp, CLEAN_CODE)
            time.sleep(0.8)
            sp.read(4000)
        except Exception:
            pass
        try:
            sp.write(b"\r\n")
            sp.close()
        except Exception:
            pass
        cv2.destroyAllWindows()
        print("结束。共 %d 帧，可用 %d 帧，已保存 %d 张到 %s"
              % (n_all, n_ok, n_saved, args.out))
        allz = {(c, r) for r in range(3) for c in range(3)}
        miss = sorted(allz - zones)
        if miss:
            names = {(0, 0): "左上", (1, 0): "上中", (2, 0): "右上",
                     (0, 1): "左中", (1, 1): "正中", (2, 1): "右中",
                     (0, 2): "左下", (1, 2): "下中", (2, 2): "右下"}
            print("  [!] 九宫格还缺: %s —— 补拍完再标定"
                  % "、".join(names[z] for z in miss))
        else:
            print("  [v] 九宫格 9/9 全覆盖，可以标定了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
