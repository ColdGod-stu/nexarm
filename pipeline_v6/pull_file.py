# -*- coding: utf-8 -*-
"""pull_file.py —— 通过串口把板子上的文件拉到电脑（不用拔卡）

用法（先在 IDE 点「断开连接」放开 COM14）：
    python pull_file.py --list
    python pull_file.py aim_03.jpg
    python pull_file.py aim_03.jpg -o ..\\data\\aim\\aim_03.jpg

注意：这块板子的 MicroPython 没有 os.path，只有 os.stat，
所以文件存在性检查必须用 try/os.stat，否则会一直报"文件不存在"。
整个过程对板子只读，不写不改。
"""
from __future__ import annotations

import argparse
import base64
import os
import sys
import time

import serial
from serial.tools import list_ports


def find_k230():
    for p in list_ports.comports():
        if p.vid == 0x1209:
            return p.device
    return None


def open_serial(port, wait_s=15.0):
    """等端口释放并打开（IDE 连着时会报 PermissionError）"""
    t0 = time.time()
    last_note = -1
    while time.time() - t0 < wait_s:
        try:
            return serial.Serial(port, 115200, timeout=0.4)
        except serial.SerialException:
            sec = int(time.time() - t0)
            if sec // 5 != last_note:
                last_note = sec // 5
                print("   等 COM 端口释放（请在 IDE 点「断开连接」）... %ds" % sec)
            time.sleep(0.5)
    return None


def to_repl(sp, tries=3):
    """打断正在跑的程序，确认进到 REPL"""
    for i in range(tries):
        sp.reset_input_buffer()
        sp.write(b"\x03")
        time.sleep(1.0)
        sp.read(8000)
        sp.reset_input_buffer()
        sp.write(b"\r\nprint('REPL_PING_%d')\r\n" % i)
        time.sleep(1.0)
        r = sp.read(6000).decode("ascii", "replace")
        if "REPL_PING_%d" % i in r:
            return True
    return False


def run_cmd(sp, code, timeout=15):
    sp.reset_input_buffer()
    sp.write(("exec(" + repr(code) + ")\r\n").encode())
    buf = bytearray()
    t0 = time.time()
    while time.time() - t0 < timeout:
        c = sp.read(4096)
        if c:
            buf.extend(c)
            if b"CMD_DONE_Z" in bytes(buf):
                break
        else:
            time.sleep(0.05)
    return buf.decode("ascii", "replace")


def board_exists(sp, path):
    code = ("import os\n"
            "try:\n"
            "    os.stat('__P__')\n"
            "    print('EXISTZ True')\n"
            "except BaseException:\n"
            "    print('EXISTZ False')\n"
            "print('CMD_DONE_Z')\n").replace("__P__", path)
    return "EXISTZ True" in run_cmd(sp, code, timeout=8)


def list_files(sp):
    code = ("import os\n"
            "fs = sorted(os.listdir('/sdcard'))\n"
            "print('NJPG', len([f for f in fs if f.endswith('.jpg')]))\n"
            "print('JPG', [f for f in fs if f.endswith('.jpg')])\n"
            "print('CMD_DONE_Z')\n")
    out = run_cmd(sp, code, timeout=15)
    for line in out.split("\n"):
        s = line.strip()
        if s.startswith(("NJPG", "JPG")):
            print(s)


def pull(sp, remote, local, timeout=60):
    name = remote if remote.startswith("/") else "/sdcard/" + remote
    if not board_exists(sp, name):
        print("   板子上没有 %s" % name)
        return False
    code = ("import ubinascii\n"
            "d = open('__P__','rb').read()\n"
            "b = ubinascii.b2a_base64(d).decode()\n"
            "print('B%d' % len(b))\n"
            "i = 0\n"
            "while i < len(b):\n"
            "    print('J' + b[i:i+180])\n"
            "    i += 180\n"
            "print('E')\n"
            "print('CMD_DONE_Z')\n").replace("__P__", name)
    sp.reset_input_buffer()
    sp.write(("exec(" + repr(code) + ")\r\n").encode())
    buf = bytearray()
    parts = None
    ok = False
    t0 = time.time()
    while time.time() - t0 < timeout:
        c = sp.read(8192)
        if not c:
            if b"CMD_DONE_Z" in bytes(buf) and parts is None:
                break
            time.sleep(0.05)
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
                data = base64.b64decode("".join(parts))
                d = os.path.dirname(os.path.abspath(local))
                if d:
                    os.makedirs(d, exist_ok=True)
                with open(local, "wb") as fp:
                    fp.write(data)
                ok = True
                parts = None
                break
        if ok:
            break
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?", help="板子上的文件名，如 aim_03.jpg")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--port", default="auto")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--wait", type=float, default=15.0,
                    help="等端口释放的秒数")
    args = ap.parse_args()

    port = args.port if args.port != "auto" else find_k230()
    if not port:
        print("[X] 找不到 K230 串口（VID 0x1209）")
        return 1
    print("端口:", port)

    sp = open_serial(port, wait_s=args.wait)
    if sp is None:
        print("[X] 端口一直被占用：请在 IDE 点「断开连接」")
        return 1
    try:
        if not to_repl(sp):
            print("[X] REPL 没响应")
            return 1
        print("REPL OK")

        if args.list or not args.file:
            list_files(sp)
            return 0

        out = args.out or os.path.basename(args.file)
        print("拉取 %s -> %s ..." % (args.file, out))
        t0 = time.time()
        if not pull(sp, args.file, out):
            print("[X] 拉取失败")
            return 2
        sz = os.path.getsize(out)
        print("[OK] %d 字节, 耗时 %.1f 秒" % (sz, time.time() - t0))
        try:
            from PIL import Image
            print("     图像尺寸:", Image.open(out).size)
        except Exception:
            pass
        return 0
    finally:
        try:
            sp.write(b"\r\n")
            sp.close()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
