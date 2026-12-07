# -*- coding: utf-8 -*-
"""pipeline5.py —— 正确的流程：在 8cm 以外就确定好最终抓取点位与姿态，然后一次走到

和 pipeline4 的本质区别
----------------------
    pipeline4（错误）:
        对准到 78mm（相机对准） -> 转 roll -> 再抬 z 补偿 -> 闭合
        夹爪是从下往上"扫"过提手的，能抓到是碰巧

    pipeline5（正确）:
        对准到 ~110mm（安全、可观测）
        -> 在这一步【同时算好】夹爪最终的落点和姿态
        -> 转好 roll
        -> 【一次走完】
        -> 闭合

    这样末端是直接落到提手上的，不是从下面扫上去。

为什么对准停在 110mm 而不是 80mm
--------------------------------
    夹爪伸出 68.6mm。若停在 80mm，夹爪已经快贴到提手，
    后面再走会蹭到袋子。停在 110mm 更安全，最后一次走完 40mm 左右。

用法: python pipeline5.py
      python pipeline5.py --dry     # 只算不走
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import struct
import sys
import time

import cv2
import numpy as np
import serial

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from he_capture import (find_arm_port, find_k230_port, frame,
                          CMD_SET_POSE, CMD_ARM_RESET)  # noqa: E402
from arm_look import cam_open, cam_close  # noqa: E402
from tag_detect import detect_tag  # noqa: E402

G_CAM = np.array([0.0, 67.0, 74.2])
G_CAM_CALIB = np.array([0.0, 67.0, 74.2])
G_DIR = np.array([0.0, 67.0, 74.2])          # 夹爪接近方向(相机系, 未归一化)
POLL_ARRIVE = True                            # 位姿到位轮询（提速开关）   # 标定用的偏移（对应 ROLL_CALIB_DEG）
ROLL_CALIB_DEG = 90.0                       # g_cam 是在这个 roll 下标出来的


def g_cam_at_roll(roll_deg, calib_deg=ROLL_CALIB_DEG, sign=1.0):
    """把标定用的 g_cam 绕光轴(Z)旋转到当前 roll

    物理依据（实测）：
        roll 变化【不动相机】，但【带动夹爪】绕光轴画圆。
        所以「夹爪在相机系中的位置」这个向量要跟着转。
    不转的话：roll 从 90 改到 0，横向会差 38.7mm（dy 约差 26mm）。
    """
    import math
    d = math.radians(sign * (roll_deg - calib_deg))
    c, s = math.cos(d), math.sin(d)
    x, y, z = G_CAM_CALIB
    return np.array([c * x - s * y, s * x + c * y, z])
Z_COEFF = 1.0     # ★1:1（原0.57在补偿错误的g_cam）
X_COEFF = 1.0     # ★1:1
PITCH_LIM = (-85.0, 8.0)
SCAN_POSES = [
    # 默认演示搜索：三组纯几何命名的观测层 × 0/±15°。
    # 2026-11-16 当前三目标均在第一姿态稳定检出；保留三层以覆盖高度差。
    (200, 0, 150, -15),
    (193, -52, 150, -15), (193, 52, 150, -15),
    (200, 0, 175, -15),
    (193, -52, 175, -15), (193, 52, 175, -15),
    (200, 0, 200, -30),
    (193, -52, 200, -30), (193, 52, 200, -30),
]
SCAN_POSES_WIDE = [
    # 显式 --wide-scan 才启用的 ±30°边界后备位姿。
    (173, -100, 150, -15), (173, 100, 150, -15),
    (173, -100, 175, -15), (173, 100, 175, -15),
    (173, -100, 200, -30), (173, 100, 200, -30),
]

ALIGN_DIST = 110.0          # 对准阶段停在这个距离（安全、可观测）
MIN_DIST = 80.0             # 相机绝不低于这个距离
SINK_RATIO = 0.25            # 前进 dx 时末端下沉比例（7次实测统计：0.23~0.63，均值0.40）

# 夹爪开口标定（2026-11-11 用户用卡尺实测，7 个点）
#
#   claw   -95   -50   -20     0    +20   +40   +80
#   j6     970  1477  1817  2045   2272  2498  2839
#   开口mm  53    38    27    23     17     9     0
#
# ★ 重要：claw=0 时开口是 23mm，不是全闭！
#   文档 docs/05-faq.md 1.5 明确写：闭合方向是正值，开→-95，闭→+80。
#   j6=2046 只是舵机中点，不是"合拢"。
#
# 最小二乘拟合（误差 ≤2mm）：
#   gap(mm) = 22.77 - 0.3053 * claw
#   claw    = (22.77 - gap) / 0.3053
CLAW_OPEN_MM = 53.0          # claw=-95 时的最大开口（卡尺实测）
CLAW_GAP_AT_ZERO = 22.77     # claw=0 时的开口
CLAW_GAP_PER_UNIT = 0.3053   # 每 1 单位 claw 改变多少 mm
J6_FULL_OPEN = 970           # clamp -95 时的 j6
J6_AT_CLAW_ZERO = 2045       # claw=0 时的 j6


def gap_to_claw(gap_mm):
    """目标开口(mm) -> claw 命令值（负=张，正=闭）。钳到 [-95, +80]"""
    v = (CLAW_GAP_AT_ZERO - float(gap_mm)) / CLAW_GAP_PER_UNIT
    return max(-95.0, min(80.0, v))


def claw_to_gap(claw):
    """claw 命令值 -> 开口(mm)，钳到 0..53"""
    g = CLAW_GAP_AT_ZERO - CLAW_GAP_PER_UNIT * float(claw)
    return max(0.0, min(CLAW_OPEN_MM, g))


def tag_normal_angle(det, g_dir):
    """返回 (光轴与法向夹角, 夹爪接近方向与法向夹角)，单位度"""
    import math
    import numpy as _np
    R = _np.array(det["R"], float).reshape(3, 3)
    n = R[:, 2]
    nn = _np.linalg.norm(n)
    if nn < 1e-9:
        return None, None
    n = n / nn
    if n[2] < 0:            # 让法向朝向相机
        n = -n
    a_axis = math.degrees(math.acos(max(-1.0, min(1.0, float(n @ _np.array([0, 0, 1.0]))))))
    a_grip = math.degrees(math.acos(max(-1.0, min(1.0, float(n @ g_dir)))))
    return a_axis, a_grip


def refine_pitch_by_normal(look, reach, cur, g_dir, coarse=8.0, fine=3.0, tol=6.0):
    """粗-细两级扫 pitch，最小化「光轴 vs 标签法向」夹角

    look()  -> (det, im) 或 (None, im)
    reach(tgt) -> 实际位姿 或 None
    返回 (最佳位姿, 最佳光轴夹角)
    """
    import math

    def eval_at(p):
        tgt = [cur[0], cur[1], cur[2], float(p)]
        got = reach(tgt)
        if got is None:
            return None
        # ★ 多帧取中位数，抑制单帧 rvec 噪声（实测同一姿态两次能差 30°）
        aa, ag, dets = [], [], []
        for _ in range(5):
            d, _im = look()
            if d is None:
                continue
            a1, a2 = tag_normal_angle(d, g_dir)
            if a1 is None:
                continue
            aa.append(a1)
            ag.append(a2)
            dets.append(d)
        if not aa:
            return None
        import statistics as _st
        return (got, float(_st.median(aa)), float(_st.median(ag)), dets[-1])

    # 粗扫：以当前 pitch 为中心，上下各扫
    best = eval_at(cur[3])
    if best is not None:
        print("   [normal] 起始 pitch=%.0f° 光轴夹角=%.1f°(越小越平行) 夹爪夹角=%.1f°"
              % (cur[3], best[1], best[2]))
    cand = []
    p = cur[3]
    for k in range(-3, 4):
        cand.append(max(-95.0, min(10.0, p + k * coarse)))
    for pp in sorted(set(cand)):
        if abs(pp - cur[3]) < 1e-6:
            continue
        r = eval_at(pp)
        if r is not None:
            cand_ok = r
            print("   [normal] 试 pitch=%.0f° -> 光轴夹角=%.1f° 夹爪夹角=%.1f°"
                  % (pp, r[1], r[2]))
            if best is None or r[1] < best[1]:
                best = r
    if best is None:
        return cur, None

    # 细扫：在最佳点附近再收一轮
    bp = best[0][3]
    for k in (-1, 1):
        pp = max(-95.0, min(10.0, bp + k * fine))
        r = eval_at(pp)
        if r is not None and r[1] < best[1]:
            best = r

    # 回到最佳
    got = reach([best[0][0], best[0][1], best[0][2], best[0][3]])
    return (got or best[0]), best[1]


def resolve_roll(mode, roll_arg, det):
    """决定腕部 roll 角度

    物理含义（平行二指夹爪）：
        roll=0   -> 两指左右闭合，适合夹竖立圆柱/瓶子
        roll=90  -> 两指上下闭合，适合夹水平薄提手
        tag      -> 让两指与码的边平行（按码在图像里的角度）
    """
    import math
    if mode == "fixed":
        return roll_arg
    if mode == "cylinder":
        return 0.0
    if mode == "handle":
        return 90.0
    if mode == "tag":
        if not det:
            return roll_arg
        c = det["corners"]
        ang = math.degrees(math.atan2(c[1][1] - c[0][1], c[1][0] - c[0][0]))
        # 折叠到 [-45, 45]，再映射成两指方向
        a = ang % 90.0
        if a > 45.0:
            a -= 90.0
        return a
    return roll_arg


# =====================================================================
# 自动类型判断（--target-type auto）
# =====================================================================
# 两个预设都来自 2026-11-12 三目标 3/3 那轮验证过的参数
AUTO_PRESETS = {
    "bottle": dict(align_dist=110.0, roll_mode="cylinder", roll_offset=0.0,
                   claw_gap_mm=None, fwd_extra=20.0, fix_z=True),
    "bag": dict(align_dist=140.0, roll_mode="tag", roll_offset=90.0,
                claw_gap_mm=21.0, fwd_extra=0.0, fix_z=False),
}


def _apply_type_preset(args, ttype):
    """把某个类型的预设写进 args 和全局 ALIGN_DIST。"""
    p = AUTO_PRESETS[ttype]
    globals()["ALIGN_DIST"] = p["align_dist"]
    args.roll_mode = p["roll_mode"]
    args.roll_offset = p["roll_offset"]
    args.claw_gap_mm = p["claw_gap_mm"]
    args.fwd_extra = p["fwd_extra"]
    args.fix_z = p["fix_z"]
    print("   [auto] 套用 %s 参数: 对准%.0fmm roll=%s%+.0f 夹爪间隙=%s "
          "fwd_extra=%.0f fix_z=%s"
          % (ttype, p["align_dist"], p["roll_mode"], p["roll_offset"],
             p["claw_gap_mm"], p["fwd_extra"], p["fix_z"]))


def _probe_and_apply_type(sp, args):
    """关掉相机串口 -> 跑 YOLO 探针 -> 重开相机 -> 按类型设参数。

    返回新的相机串口（或 None 表示相机重开失败）。
    """
    import he_capture as _hc

    port = find_k230_port()
    print("\n⓪.6 YOLO 探针：判断目标是瓶子还是袋子")
    print("     端口 %s，阈值 %.2f，抓 %d 帧"
          % (port, args.probe_conf, args.probe_frames))

    # ★ 必须用 cam_close()，不能只 sp.close()：
    #   cam_close 会先给板子发 CLEAN_CODE 释放摄像头；否则板子还在连续取流，
    #   探针的 exec 根本执行不了（实测会超时 54 秒）。
    try:
        cam_close()
    except Exception:
        pass
    time.sleep(0.6)

    _t0 = time.time()
    dets = _hc.k230_probe_yolo(port, conf=args.probe_conf,
                               frames=args.probe_frames, verbose=True)
    _dt = time.time() - _t0

    # 重开相机并预热（探针把它关了）
    sp2 = cam_open()
    if sp2 is None:
        print("[X] 探针后相机打不开")
        return None
    _LV = __import__("arm_look")._CAM["LV"]
    for _ in range(12):
        try:
            _LV.grab_frame(sp2)
        except Exception:
            pass
        time.sleep(0.05)

    if dets is None:
        print("   [!] 探针失败（%.1f 秒）-> 保守按【袋子】处理" % _dt)
        _apply_type_preset(args, "bag")
        args.target_type = "bag"
        return sp2

    # 类别汇总，便于事后核对
    _agg = {}
    for d in dets:
        a = _agg.setdefault(d["name"], [0, 0.0])
        a[0] += 1
        a[1] = max(a[1], d["conf"])
    if _agg:
        print("   探针结果（%.1f 秒，%d 条）:" % (_dt, len(dets)))
        for nm, (cnt, mx) in sorted(_agg.items(), key=lambda kv: -kv[1][1]):
            print("      %-10s %2d 条  最高 conf %.2f" % (nm, cnt, mx))
    else:
        print("   探针结果：什么都没检出（%.1f 秒）" % _dt)

    ok, best = _hc.probe_has_bottle(dets, conf=args.probe_conf_bottle,
                                    center_tol=args.probe_center_tol)
    if ok:
        print("   ✓ 判定【瓶子】 conf=%.2f 位置(%.2f,%.2f)"
              % (best["conf"], best["nx"], best["ny"]))
        _apply_type_preset(args, "bottle")
        args.target_type = "bottle"
    else:
        print("   ○ 判定【非瓶子】-> 按袋子处理")
        _apply_type_preset(args, "bag")
        args.target_type = "bag"
    return sp2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag-mm", type=float, default=23.0)
    ap.add_argument("--open-claw", type=float, default=-95)
    ap.add_argument("--close-claw", type=float, default=80)
    ap.add_argument("--roll", type=float, default=90.0,
                    help="fixed 模式下的腕部角度")
    ap.add_argument("--align-normal", action="store_true",
                    help="先用标签法向优化俯仰，让相机尽量正对标签平面")
    ap.add_argument("--roll-mode", default="handle",
                    choices=["handle", "cylinder", "tag", "fixed"],
                    help="腕部旋转决策：handle=薄提手90° / cylinder=竖立圆柱0° / tag=对齐码边 / fixed=用--roll")
    ap.add_argument("--pose-align", action="store_true",
                    help="用标签法向主动调整俯仰，实现两平面平行")
    ap.add_argument("--plan-rot", dest="plan_rot", action="store_true",
                    default=True,
                    help="规划时用旋转矩阵把相机系位移转到臂系（修复俯仰下的 dz 错误）")
    ap.add_argument("--no-plan-rot", dest="plan_rot", action="store_false",
                    help="回退到旧行为（把相机系分量直接当臂系）")
    ap.add_argument("--place", default="150,300,320",
                    help="放置点 x,y,z（mm）。默认基座左侧偏前约 38cm")
    ap.add_argument("--no-place", dest="do_place", action="store_false",
                    default=True, help="跳过放置步骤")
    ap.add_argument("--place-safe-z", type=float, default=320.0,
                    help="搬运时保持的安全高度（mm）")
    ap.add_argument("--target-type", default=None,
                    choices=["bottle", "bag", "auto"],
                    help="目标类型，自动决定 roll：bottle->cylinder/0，bag->tag/90")
    ap.add_argument("--cache-max-off", type=float, default=90.0,
                    help="缓存位姿命中要求的最大像素偏移（超过则重新扫描）")
    ap.add_argument("--scan-early-off", type=float, default=150.0,
                    help="扫描时标签偏离画面中心小于此值(px)就提前结束")
    ap.add_argument("--wide-scan", action="store_true",
                    help="搜索失败诊断用：在默认0/±15°九位姿后追加±30°六位姿")
    ap.add_argument("--use-cache", action="store_true", default=True,
                    help="扫描前先试 tag_cache.json 里记录的位姿（默认开）")
    ap.add_argument("--no-cache", dest="use_cache", action="store_false",
                    help="不使用缓存")
    ap.add_argument("--skip-detect", action="store_true",
                    help="跳过 ⓪~④ 识别/对准/接近，直接去 --fixed-grasp 指定点位。"
                         "用于无实物测试运输与释放逻辑")
    ap.add_argument("--fixed-grasp", default="300,0,160,-30",
                    help='--skip-detect 时的抓取位姿 "x,y,z,pitch"')
    ap.add_argument("--roll-offset", type=float, default=0.0,
                    help="在检测到的平面内旋转上加这个偏移量（度）。"
                         "AT 码有 90 度固有歧义，扁平提手可能需要 +90/-90")
    ap.add_argument("--target-id", type=int, default=None,
                    help="只认这个 id 的标签；多目标场景必须指定")
    ap.add_argument("--target-size", type=float, default=None,
                    help="目标标签的黑方块边长 mm（覆盖 --tag-mm）")
    ap.add_argument("--claw-gap-mm", type=float, default=None,
                    help="软抓取：夹爪合到约这么多 mm 开口就停。"
                         "claw 负=张开 正=闭合；claw=-95 全开(53mm)，claw=+80 全闭(0mm)")
    ap.add_argument("--align-dist", type=float, default=None,
                    help="覆盖对准距离 ALIGN_DIST（默认 110mm）。太近时标签可能检不出，可调大到 130~150")
    ap.add_argument("--claw-torque", type=int, default=None,
                    help="夹爪最大力矩 0~1000（不填则不改）。"
                         "实测 500~600 已能夹住瓶子，默认满值 1000 有烧电机风险")
    ap.add_argument("--gravity-comp", action="store_true",
                    help="开启重力模型补偿（与 place-z-comp 互斥，二者只能开一个）")
    ap.add_argument("--place-e-tol", type=float, default=40.0,
                    help="放置容错：水平(x/y)最大允许误差 mm（严格，偏了会掉到袋子外）")
    ap.add_argument("--place-ez-low", type=float, default=200.0,
                    help="放置容错：允许偏低多少 mm（带载易偏低，偏低仍能落进目标）")
    ap.add_argument("--place-ez-high", type=float, default=20.0,
                    help="放置容错：允许偏高多少 mm（偏高会砸，要严）")
    ap.add_argument("--place-seg", type=int, default=1,
                    help="放置段方位角拆成几步（方案B）。1=单航点，4=每步约10度")
    ap.add_argument("--place-z-comp", type=float, default=42.0,
                    help="放置点 z 补偿，mm。默认 42 = 2026-11-12 三目标 3/3 "
                         "全部成功那轮验证过的值。设 0 关闭")
    ap.add_argument("--place-z-comp-load", type=float, default=0.0,
                    help="带载时的额外 z 补偿（在 place-z-comp 之上再加），mm。"
                         "实测 260g 在放置点下沉更多（均值 -135），但同时存在"
                         "静摩擦导致同位置两次差 55mm，盲目加大会过补偿。"
                         "默认 0 = 关闭，仅作实验用")
    ap.add_argument("--place-mode", choices=["corner", "point"],
                    default="corner",
                    help="放置模式。corner=四角俯视(2026-11-15 验证)；"
                         "point=老的单点放置")
    ap.add_argument("--place-corner",
                    choices=["左后", "右后", "左前", "右前"],
                    default="左后",
                    help="corner 模式放哪个角。方位: 左后+138.7 右后-138.7 "
                         "左前+41.3 右前-41.3")
    ap.add_argument("--place-r-release", type=float, default=168.0,
                    help="corner 模式俯视释放半径 mm（实测 167~171）")
    ap.add_argument("--place-z-high", type=float, default=473.0,
                    help="corner 模式抬高位高度 mm（实测可达最高 473）")
    ap.add_argument("--place-z-release", type=float, default=206.0,
                    help="corner 模式俯视释放高度 mm（框沿 100，留 106 净空）")
    ap.add_argument("--place-yaw-step", type=float, default=28.0,
                    help="corner 模式转 yaw 的航点角度间隔（度）")
    ap.add_argument("--place-iters", type=int, default=2,
                    help="⑦-2b 最终放置点的 reach 迭代次数。默认 2 = 验证值；"
                         "增大可对抗静摩擦，但会在最终点多次抬头")
    ap.add_argument("--payload-g", type=float, default=0.0,
                    help="载荷质量（克）。>100 时放置补偿改用 place-z-comp-load，"
                         "同时作为 --gravity-comp 的载荷输入")
    ap.add_argument("--retract-mm", type=float, default=120.0,
                    help="释放后沿远离放置点的方向退开多少毫米（默认120）")
    ap.add_argument("--lift", type=float, default=100.0)
    ap.add_argument("--tactile", type=float, default=0.0,
                    help="触觉找高：向下探查的总深度(mm)，0=关闭")
    ap.add_argument("--tactile-step", type=float, default=10.0,
                    help="触觉探查步长(mm)")
    ap.add_argument("--contact-pos", type=float, default=1960.0,
                    help="夹爪位置低于此值判定为被挡住")
    ap.add_argument("--contact-load", type=float, default=150.0,
                    help="夹爪负载绝对值大于此值判定为被挡住")
    ap.add_argument("--dz-trim", type=float, default=0.0,
                    help="规划后 z 的额外修正（mm，负=往下压）")
    ap.add_argument("--pause-before-close", type=float, default=0.0,
                    help="闭合前暂停的秒数（方便人工观察手指位置）")
    ap.add_argument("--roll-calib", type=float, default=90.0,
                    help="g_cam 标定时的 roll 角（默认 90）")
    ap.add_argument("--gcam-sign", type=float, default=1.0,
                    help="g_cam 绕光轴旋转方向 +1/-1（不确定就两种都试）")
    ap.add_argument("--fix-z", action="store_true",
                    help="前进后按规划值纠正 z（抵消下沉补偿误差）")
    ap.add_argument("--fwd-extra", type=float, default=0.0,
                    help="规划后再额外前进的毫米数（瓶子等有体积的目标用）")
    ap.add_argument("--probe-conf", type=float, default=0.30,
                    help="YOLO 探针的检出阈值（板端）。默认 0.30")
    ap.add_argument("--probe-conf-bottle", type=float, default=0.45,
                    help="判定为瓶子所需的置信度。默认 0.45")
    ap.add_argument("--probe-center-tol", type=float, default=0.48,
                    help="瓶子中心允许偏离画面中心的比例（0.3=±30%%）。"
                         "避免把背景瓶子当成目标")
    ap.add_argument("--probe-frames", type=int, default=6,
                    help="探针抓几帧做判断。默认 6")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--out", default="_P5B")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--no-autoscan", dest="autoscan",
                    action="store_false", default=True,
                    help="跳过自选起点的扫描")
    ap.add_argument("--no-reset", action="store_true")
    ap.add_argument("--verdict", default="", help="成功/失败（人工判定）")
    ap.add_argument("--note", default="", help="备注")
    args = ap.parse_args()
    if args.align_dist:
        globals()["ALIGN_DIST"] = float(args.align_dist)
        print(f"[对准] ALIGN_DIST 覆盖为 {args.align_dist:.0f} mm")

    z = np.load("camera_intrinsics.npz")
    K, D = z["K"], z["D"]
    ser = serial.Serial(find_arm_port(), 1_000_000, timeout=0.15)
    time.sleep(0.3)
    sp = cam_open()
    if sp is None:
        ser.close()
        return 1
    LV = __import__("arm_look")._CAM["LV"]
    # 预热：相机刚打开时曝光/白平衡未稳定，前十几帧不可用于检测
    for _ in range(18):
        LV.grab_frame(sp)
        time.sleep(0.05)
    time.sleep(0.3)

    def ask(cmd, n=0.6):
        """发命令并等一帧应答；读到完整帧立刻返回（不再傻等到 n 秒）"""
        ser.reset_input_buffer()
        ser.write(frame(cmd))
        ser.flush()
        t0 = time.time()
        buf = bytearray()
        while time.time() - t0 < n:
            c = ser.read(256)
            if c:
                buf.extend(c)
                b = bytes(buf)
                i = b.find(b"\xff\xff\xff")
                if i >= 0 and len(b) - i >= 5:
                    ln = b[i + 3]
                    if ln and len(b) - i >= 4 + ln:
                        return bytes(b[i + 4:i + 3 + ln])
        return None

    def _get_torque(sid):
        r = ask(0x4B, 0.45)
        return None

    def _read_max_torque(sid):
        """读 0x4B，应答 payload = [servo_id, lo, hi]"""
        import struct as _s
        ser.reset_input_buffer()
        ser.write(frame(0x4B, bytes([sid])))
        ser.flush()
        time.sleep(0.3)
        r = ser.read(256)
        i = r.find(b"\xff\xff\xff")
        if i < 0 or len(r) - i < 8:
            return None
        ln = r[i + 3]
        pl = r[i + 5:i + 3 + ln]
        if len(pl) >= 3:
            return _s.unpack("<H", pl[1:3])[0]
        return None

    def _write_max_torque(sid, val):
        """写 0x4C: payload = [servo_id, lo, hi]"""
        ser.reset_input_buffer()
        ser.write(frame(0x4C, bytes([sid, val & 0xFF, (val >> 8) & 0xFF])))
        ser.flush()
        time.sleep(0.35)
        return _read_max_torque(sid)

    def pose():
        p = ask(11)
        if not p or len(p) < 13:
            return None
        v = struct.unpack("<12h", p[1:25])
        return [float(v[0]), float(v[1]), float(v[2]), v[3] / 10.0]

    def pose_full():
        """返回 (x, y, z, pitch, claw) —— 夹爪回读也必须用，不能只看位置"""
        p = ask(11)
        if not p or len(p) < 13:
            return None
        v = struct.unpack("<12h", p[1:25])
        return [float(v[0]), float(v[1]), float(v[2]), v[3] / 10.0, float(v[5])]

    # 夹爪伺服位置常量（2026-11-11 卡尺标定修正）
    #   claw=+80 -> j6=2839（真正完全合拢）
    #   claw=-95 -> j6=970 （真正完全张开，开口 53mm）
    #   j6=2046 只是舵机中点，此时开口还有 23mm —— 原先把 2046 当"全闭"是错的
    J6_CLOSED = 2839      # 真正的完全合拢
    J6_OPEN = 970         # 真正的完全张开
    GRASP_GAP_THR = 200   # 离"完全合拢"超过这么多伺服单位，判为夹到东西
                          # (200 单位 ≈ 17.7 claw ≈ 5.4mm 开口)

    def j6_position(n=0.5):
        """读夹爪伺服位置（0x41 的第 11 个 int16）"""
        import struct as _s
        resp = ask(0x41, n)
        if not resp or len(resp) < 25 or resp[0] != 0x41:
            return None
        v = _s.unpack("<12h", resp[1:25])
        return int(v[10])

    def joint_angles(n=0.5):
        """读 6 个关节角（0x41 的偶数位，单位 0.1°）

        返回 list[6] 或 None
        """
        import struct as _s
        resp = ask(0x41, n)
        if not resp or len(resp) < 25 or resp[0] != 0x41:
            return None
        v = _s.unpack("<12h", resp[1:25])
        return [v[1], v[3], v[5], v[7], v[9], v[11]]

    # ---------- 重力补偿（2026-11-12） ----------
    _GM = None
    _SAG = None
    _ZO = None

    def _grav_init():
        """懒加载重力模型与标定参数"""
        nonlocal _GM, _SAG, _ZO
        if _GM is not None:
            return True
        try:
            import gravity_model as _gm
            import json as _json
            import numpy as _np
            _GM = _gm.ArmModel()
            _SAG = _json.load(open(os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "sag_model.json"),
                encoding="utf-8"))
            _ZO = _json.load(open(os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "zero_offset.json"), encoding="utf-8"))
            return True
        except Exception as _e:
            print(f"   [重力补偿] 加载失败: {_e}")
            return False

    def gravity_sag_dz(payload_kg=0.0):
        """用重力模型预测当前姿态下的末端竖直下沉量 Δz（mm，负=偏低）

        模型（2026-11-12 标定）：
            Δz = a2·G2(q) + a3·G3(q) + 载荷项
        标定数据：8 个位姿，RMS 4.5mm；260g 载荷外推误差 3.5mm。
        依据：舵机 P=32/I=0 纯比例，稳态误差 ∝ 重力力矩。
        """
        if not _grav_init():
            return 0.0
        import numpy as _np
        ang = joint_angles()
        if ang is None:
            return 0.0
        S = _np.array(_ZO["signs"])
        B = _np.array(_ZO["offset_rad"])
        q = S * _np.radians(_np.array(ang[:5], float) / 10.0) + B
        G0 = _GM.gravity(q, 0.0)
        dz = _SAG["a2"] * G0[1] + _SAG["a3"] * G0[2]
        if payload_kg > 0:
            Gp = _GM.gravity(q, payload_kg)
            dz += _SAG["a2"] * (Gp[1] - G0[1]) + _SAG["a3"] * (Gp[2] - G0[2])
        return float(dz)

    def grasp_ok():
        """闭合后调用：用 j6 伺服位置判断是否夹到物体

        返回 (ok, gap, pos) -- ok=True 表示夹到了东西
        gap = 距离"完全合拢"还有多少伺服单位；夹到东西时被挡住，gap 会很大
        换算开口mm: j6 -> claw = (j6-2045)/11.3 -> gap_mm = 22.77-0.3053*claw
        """
        pos = j6_position()
        if pos is None:
            return None, None, None
        # ★ 若夹爪根本没合上（还停在接近全开的位置），判据无效，返回 None
        if pos < J6_OPEN + 200:
            return None, J6_CLOSED - pos, pos
        gap = J6_CLOSED - pos
        return (gap > GRASP_GAP_THR), gap, pos

    def j6_to_gap_mm(pos):
        """j6 伺服位置 -> 实际开口(mm)，用 2026-11-11 的标定"""
        if pos is None:
            return None
        claw = (float(pos) - 2045.0) / 11.3
        return max(0.0, min(CLAW_OPEN_MM, CLAW_GAP_AT_ZERO - CLAW_GAP_PER_UNIT * claw))

    def cmd(p4, cw, roll, ms=1400, wait=1.4, poll_tol=6.0):
        """发位姿命令；进入容差就立刻返回

        提速关键：原实现固定 sleep(ms/1000 + wait) = 2.8 秒；
        现在每 30ms 读一次位姿，到位即返回（通常 0.3~0.9 秒），
        最多等到 ms+wait 兜底。
        """
        ser.write(frame(CMD_SET_POSE, struct.pack(
            "<7h", int(p4[3] * 10), int(round(p4[0])), int(round(p4[1])),
            int(round(p4[2])), int(roll), int(cw), ms)))
        ser.flush()
        if not POLL_ARRIVE:
            time.sleep(ms / 1000.0 + wait)
            return
        # ★ 2026-11-11 修：原实现只等"机械臂位置"到位，**不等夹爪**。
        #   导致"张开夹爪"命令 0.3 秒就返回（因为臂本来就在目标位），
        #   夹爪还没张开，下一条命令就来了，最后复位又把夹爪关回去
        #   —— 物体根本没被松开。今天高空释放(pz==safe_z)时必然复现。
        need_claw = abs(float(cw) - 0.0) > 0.5
        t_end = time.time() + ms / 1000.0 + wait
        t_min = time.time() + max(0.20, ms / 1000.0 * 0.30)
        while time.time() < t_end:
            time.sleep(0.03)
            if time.time() < t_min:
                continue
            g = pose_full()
            if g is None:
                continue
            pos_ok = (abs(g[0] - p4[0]) < poll_tol
                      and abs(g[1] - p4[1]) < poll_tol
                      and abs(g[2] - p4[2]) < poll_tol
                      and abs(g[3] - p4[3]) < 2.5)
            # 夹爪回读值也必须在容差内（claw 字段与回读可能差个偏移，用较大容差）
            claw_ok = True
            if need_claw:
                claw_ok = abs(g[4] - float(cw)) < 8.0
            if pos_ok and claw_ok:
                return

    def reach(tgt, cw, roll, iters=3, tol=8.0, lock=(), min_progress=2.5):
        """lock: 不允许调整的轴索引（0=x 1=y 2=z 3=pitch）
        min_progress: 若一轮下来末端几乎没动，立刻停（防止在死区上反复抖动）"""
        c = list(tgt)
        prev = None
        for _ in range(iters):
            cmd(c, cw, roll)
            g = pose()
            if g is None:
                return None
            if prev is not None:
                moved = ((g[0] - prev[0]) ** 2 + (g[1] - prev[1]) ** 2
                         + (g[2] - prev[2]) ** 2) ** 0.5
                if moved < min_progress:
                    break
            prev = list(g)
            e = [tgt[0] - g[0], tgt[1] - g[1], tgt[2] - g[2], tgt[3] - g[3]]
            if (e[0] ** 2 + e[1] ** 2 + e[2] ** 2) ** 0.5 < tol and \
                    abs(e[3]) < 1.0:
                break
            for i in range(4):
                if i not in lock:
                    c[i] += e[i]
        return pose()

    def _eff_tag_mm():
        """目标标签的边长：--target-size 优先，否则用 --tag-mm"""
        if args.target_size:
            return float(args.target_size)
        return float(args.tag_mm)

    def _close_value():
        """闭合时用的 claw 值

        - 软抓取（--claw-gap-mm G）：换算成"合到 G mm 开口"的 claw 值。
          claw 可以是正值（物体比 G 宽时夹爪会往里压，形成夹持力）。
        - 硬抓取：直接用 --close-claw（默认 +80，即文档说的闭合方向）。
        """
        if args.claw_gap_mm is None:
            return args.close_claw
        g = max(0.0, min(CLAW_OPEN_MM, float(args.claw_gap_mm)))
        _cv = gap_to_claw(g)
        print(f"   [软抓] 目标开口 {g:.1f}mm -> claw {_cv:+.1f}")
        return _cv

    _CACHE_PATH = "tag_cache.json"

    def _load_cache():
        try:
            with open(_CACHE_PATH, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def _save_cache(cache):
        try:
            with open(_CACHE_PATH, "w", encoding="utf-8") as f:
                json.dump(cache, f, ensure_ascii=False, indent=2)
        except Exception as _e:
            print("   [缓存] 写入失败:", _e)

    def _detect_all_ids(im):
        """返回 [(id, side_px, u, v), ...] —— 一帧里所有码（不过滤 id）"""
        if im is None:
            return []
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        out = []
        _d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        _p = (cv2.aruco.DetectorParameters() if hasattr(cv2.aruco, "DetectorParameters")
              else cv2.aruco.DetectorParameters_create())
        _det = (cv2.aruco.ArucoDetector(_d, _p)
                if hasattr(cv2.aruco, "ArucoDetector") else None)
        for g, sc in ((gray, 1.0),
                      (cv2.resize(gray, None, fx=2, fy=2,
                                  interpolation=cv2.INTER_CUBIC), 2.0)):
            try:
                corners, ids, _ = (_det.detectMarkers(g) if _det is not None
                                   else cv2.aruco.detectMarkers(g, _d, parameters=_p))
            except Exception:
                continue
            if ids is None:
                continue
            for k in range(len(ids)):
                cor = corners[k].reshape(-1, 2) / sc
                sides = [float(np.linalg.norm(cor[i] - cor[(i + 1) % 4]))
                         for i in range(4)]
                side = float(np.mean(sides))
                if side < 8:
                    continue
                u, v = cor[:, 0].mean(), cor[:, 1].mean()
                out.append((int(ids.ravel()[k]), side, float(u), float(v)))
            if out:
                break
        return out

    def _check_reachable(x, y, z, tag=""):
        """命令前校验：行程限制 + 离基座距离。不可达返回 False

        ★ 2026-11-12 事故后新增。教训：位姿不可达时固件会【静默丢弃】
          整条 set_pose（连 claw 都不执行），而且机械臂可能在中途撑不住
          导致过载保护跳闸。必须在发命令前就拦住。
        """
        _ok = True
        if not (100.0 <= x <= 500.0):
            print(f"   [可达性] ✗ {tag} x={x:.0f} 超出 100~500"); _ok = False
        if not (-450.0 <= y <= 450.0):
            print(f"   [可达性] ✗ {tag} y={y:.0f} 超出 ±450"); _ok = False
        if not (20.0 <= z <= 500.0):
            print(f"   [可达性] ✗ {tag} z={z:.0f} 超出 20~500"); _ok = False
        _r = (x * x + y * y + z * z) ** 0.5
        if _r >= 520.0:
            print(f"   [可达性] ✗ {tag} 离基座 {_r:.0f}mm 超过安全上限 520")
            _ok = False
        if not _ok:
            print(f"           目标 ({x:.0f},{y:.0f},{z:.0f})")
        return _ok

    def _new_trial(cur):
        """统一构造 trial 记录（--skip-detect 时也要用）"""
        return {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "start_x": cur[0] if cur else "", "start_y": cur[1] if cur else "",
            "start_z": cur[2] if cur else "", "start_pitch": cur[3] if cur else "",
            "rounds": 0,
            "align_end_tx": "", "align_end_ty": "", "align_end_tz": "",
            "align_end_px": "", "align_end_py": "",
            "align_end_side": "",
            "plan_dx": "", "plan_dy": "", "plan_dz": "",
            "final_x": "", "final_y": "", "final_z": "", "final_pitch": "",
            "end_x": "", "end_y": "", "end_z": "", "end_pitch": "",
            "verdict": "", "note": "",
        }

    def _release_claw(px, py, pz, pitch, tries=3):
        """到达释放点后张开夹爪，并【确认真的张开】。返回 True/False

        不经 cmd()，直接发原始帧 + 固定等待 + 读 j6 验证。
        """
        for k in range(1, tries + 1):
            _b = j6_position()
            # ★ 2026-11-11：用【机械臂当前实际位姿】发命令，不用目标位姿。
            #   实测：目标位姿不可达时（如 z 差 130mm），固件会丢弃整条
            #   set_pose —— 连 claw 也不执行，导致释放失败。
            #   用当前位姿发命令，位姿一定可达，claw 就一定生效。
            _cur = pose()
            if _cur is not None:
                _rx, _ry, _rz, _rp = _cur[0], _cur[1], _cur[2], _cur[3]
            else:
                _rx, _ry, _rz, _rp = px, py, pz, pitch
            ser.write(frame(CMD_SET_POSE, struct.pack(
                "<7h", int(_rp * 10), int(round(_rx)), int(round(_ry)),
                int(round(_rz)), 0, int(args.open_claw), 2200)))
            ser.flush()
            # ★ 2026-11-11：原来固定等 2.6 秒。实测第 1 次约 0.6s 就张开，
            #   改成轮询 j6，张开就立即返回（最坏仍等 2.6s 兜底）。
            _a = _b
            _t_end = time.time() + 2.6
            while time.time() < _t_end:
                time.sleep(0.12)
                _a = j6_position()
                if _a is not None and _a < J6_OPEN + 200:
                    break
            _af = pose_full()
            print(f"        [释放 {k}/{tries}] j6: {_b} -> {_a}"
                  f"  回读claw={_af[4]:.0f}" if _af else
                  f"        [释放 {k}/{tries}] j6: {_b} -> {_a}")
            if _a is not None and _a < J6_OPEN + 200:
                print("        ✅ 夹爪已张开，确认释放")
                return True
            print("        ❌ 夹爪仍未张开")
        return False

    def look():
        im = None
        for _try in range(3):
            time.sleep(0.22)          # ★ 等相机出移动后的新帧
            im = LV.grab_frame(sp)
            if im is None:
                print("       [look] 第%d次: 取图失败" % (_try + 1))
                time.sleep(0.25)
                continue
            r = detect_tag(im, _eff_tag_mm(), K, D,
                            target_id=args.target_id)
            if r is not None:
                if _try > 0:
                    print("       [look] 第%d次成功 (%s)" % (_try + 1, r.get("method")))
                return r, im
            print("       [look] 第%d次: 图像%s 但未检出" % (_try + 1, im.shape))
            time.sleep(0.2)
        return None, im

    def save(im, nm):
        if im is not None:
            cv2.imencode(".jpg", im,
                         [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(
                f"{args.out}_{nm}.jpg")

    def save_snapshot(nm):
        """Capture diagnostic evidence once; no tag search or retry is needed."""
        time.sleep(0.22)
        save(LV.grab_frame(sp), nm)

    def _cam_delta_to_arm(d_cam, pitch_deg, phi_rad=0.0):
        """把【相机系】位移向量转到【基座坐标系】

        相机系：x=右, y=下, z=前(光轴)
        基座系：x=前, y=左, z=上
        夹爪接近方向 = 相机光轴，夹爪绕 y 的转角 θ = -pitch

        ★ 2026-11-11 修：原来漏了底座 yaw 旋转
          相机在基座系里的朝向 = Rz(phi) @ Ry(-pitch) @ R_opt_in_grip
          其中 phi = atan2(tcp_y, tcp_x) 是臂指向的方位角。
          漏掉 Rz(phi) 时 dx/dy 偏小，方位角越大误差越大
          （仿真实测：53 度时误差 215mm），表现就是"yaw 转不够"。

        R_opt_in_grip = [[0,0,1],[-1,0,0],[0,-1,0]]
            （光学系在夹爪系中的朝向：X_opt=-Y_grip, Y_opt=-Z_grip, Z_opt=+X_grip）
        """
        import math as _m
        th = _m.radians(-float(pitch_deg))
        c_, s_ = _m.cos(th), _m.sin(th)
        Ry = np.array([[c_, 0, s_], [0, 1, 0], [-s_, 0, c_]])
        Ropt_g = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
        cp, sp = _m.cos(float(phi_rad)), _m.sin(float(phi_rad))
        Rz = np.array([[cp, -sp, 0], [sp, cp, 0], [0, 0, 1]])
        return (Rz @ Ry @ Ropt_g) @ np.asarray(d_cam, float)

    def _axis_angle_and_dp(det):
        """用标签法向算 (a_axis, dp, n_cam)

        a_axis = 相机光轴与标签法向的夹角（两平面不平行的程度）
        dp     = 让夹爪轴与法向平行所需的俯仰增量（夹爪轴 ∥ 光轴）
        符号：法向在相机系里偏"上"(y<0) → 抬高俯仰
        """
        import math as _m
        R = np.array(det["R"], float).reshape(3, 3)
        n = R[:, 2]
        n = n / np.linalg.norm(n)
        if n[2] < 0:
            n = -n
        axis = np.array([0.0, 0.0, 1.0])
        a_axis = _m.degrees(_m.acos(max(-1.0, min(1.0, float(n @ axis)))))
        # 横向分量只能靠 yaw 修，pitch 修不掉 -> 残余
        residual = _m.degrees(_m.asin(max(-1.0, min(1.0, abs(float(n[0]))))))
        if residual > 10.0:
            print("     [pose-align] ⚠ 横向残余 %.1f°（标签偏离画面中心太多）" % residual)
            print("     [pose-align]   建议：先让标签居中再规划，或接受这个残余")
        elif residual > 5.0:
            print("     [pose-align] 注意：横向残余 %.1f°（俯仰修完还剩这么多）" % residual)
        dp = a_axis if n[1] < 0 else -a_axis
        return a_axis, float(dp), n, residual

    def plan(cur, t, gcam=None, det=None):
        """把"相机对准"和"夹爪补偿"合并成一次：算最终落点与姿态"""
        _g = G_CAM if gcam is None else gcam
        err = _g - t
        dp_pose = 0.0
        if args.pose_align and det is not None:
            a_axis, dp_pose, n_cam, resid = _axis_angle_and_dp(det)
            print("     [pose-align] a_axis=%.1f°  n_cam=(%+.2f,%+.2f,%+.2f) -> dp=%+.1f°"
                  "  修正后残余≈%.1f°"
                  % (a_axis, n_cam[0], n_cam[1], n_cam[2], dp_pose, resid))
        if args.plan_rot:
            # ★ 旋转感知：先把相机系位移转到臂系，再做限幅
            d_arm = _cam_delta_to_arm(-err, cur[3],
                                       np.arctan2(cur[1], cur[0]))
            dz = float(np.clip(d_arm[2], -80, 140))
            dx = float(d_arm[0])
            dy = float(d_arm[1])
            print("     [plan-rot] 相机系位移 (%+.1f,%+.1f,%+.1f) -> 臂系 (%+.1f,%+.1f,%+.1f)"
                  % (-err[0], -err[1], -err[2], d_arm[0], d_arm[1], d_arm[2]))
            return dx, dy, dz, dp_pose, err
        # 旧行为（pitch≈0 时才近似正确）
        dz = float(np.clip(err[1] / Z_COEFF, -80, 140))
        dx = -err[2] / X_COEFF
        dy = err[0] / 1.0
        return dx, dy, dz, dp_pose, err

    # ★ 可选：调整夹爪最大力矩（放在所有辅助函数定义之后、主流程之前）
    _claw_torque_orig = None
    if args.claw_torque is not None:
        try:
            _claw_torque_orig = _read_max_torque(6)
            _got = _write_max_torque(6, int(args.claw_torque))
            print(f"[力矩] 夹爪最大力矩 {_claw_torque_orig} -> {_got}")
        except Exception as _e:
            print("[力矩] 设置失败:", _e)

    try:
        _T0 = time.time()
        _TP = [time.time()]

        def _mark(label):
            _now = time.time()
            print(f"      [耗时] {label}: 本段 {_now-_TP[0]:.1f}s  累计 {_now-_T0:.1f}s")
            _TP[0] = _now

        # ---------- ⓪ 自选起点：在本进程内扫描，避免跨进程导致位置漂移 ----------
        if not args.skip_detect:
            if args.autoscan:
                print("⓪ 扫描选起点（缓存优先 + 提前退出）")
                _cache = _load_cache()
                best = None
                _cached_hit = False
                if args.use_cache and str(args.target_id) in _cache:
                    _cp = [float(x) for x in
                           _cache[str(args.target_id)]["pose"]]
                    print(f"   尝试缓存位姿 ({_cp[0]:.0f},{_cp[1]:.0f},"
                          f"{_cp[2]:.0f},{_cp[3]:.0f})")
                    cmd(_cp, args.open_claw, 0, ms=1800, wait=1.8)
                    _hit = 0
                    for _ in range(8):
                        time.sleep(0.18)
                        im = LV.grab_frame(sp)
                        rr = (detect_tag(im, _eff_tag_mm(), K, D,
                                         target_id=args.target_id)
                              if im is not None else None)
                        if rr is not None:
                            _hit += 1
                            if _hit >= 3:
                                _u, _v = rr["pixel"]
                                _off = ((_u - 310) ** 2
                                        + (_v - 240) ** 2) ** 0.5
                                # ★ 2026-11-12 修：原来只要看得见就命中，
                                #   实测曾把偏离 276px 的坏位姿当成命中，
                                #   对准第一步标签跑到画面最左 px=(47,159)。
                                #   现在要求偏移不超过 cache-max-off（默认 90px）。
                                if _off <= args.cache_max_off:
                                    best = (_off, _cp, _off)
                                    _cached_hit = True
                                else:
                                    print(f"   ! 缓存位姿能看到目标但偏离 "
                                          f"{_off:.0f}px > "
                                          f"{args.cache_max_off:.0f}px，"
                                          f"位置不佳，改为重新扫描")
                                break
                        else:
                            _hit = 0
                    if _cached_hit:
                        print(f"   ✓ 缓存命中，偏离 {best[2]:.0f}px，跳过扫描")
                    else:
                        print("   ✗ 缓存位姿已看不到目标，重新扫描")
                _scan_poses = SCAN_POSES + (SCAN_POSES_WIDE if args.wide_scan else [])
                print(f"   搜索模式: {'宽域15位姿' if args.wide_scan else '演示9位姿'}")
                for c in ([] if _cached_hit else _scan_poses):
                    cmd(c, args.open_claw, 0, ms=1800, wait=1.8)
                    r = None
                    streak = 0
                    for _ in range(10):
                        im = LV.grab_frame(sp)
                        if im is None:
                            time.sleep(0.15)
                            continue
                        rr = detect_tag(im, _eff_tag_mm(), K, D,
                                        target_id=args.target_id)
                        if rr is None:
                            streak = 0
                            time.sleep(0.12)
                            continue
                        streak += 1
                        r = rr
                        if streak >= 3:
                            break
                        time.sleep(0.1)
                    if r is None:
                        print(f"   {c}  ✗")
                        continue
                    u, v = r["pixel"]
                    off = ((u - 310) ** 2 + (v - 240) ** 2) ** 0.5
                    print(f"   {c}  ✓ px=({u:.0f},{v:.0f}) 偏离 {off:.0f}px "
                          f"{r['side_px']:.0f}px")
                    small_pen = max(0.0, 70.0 - r["side_px"]) * 4.0
                    sc = off + 0.15 * c[2] + small_pen
                    if best is None or sc < best[0]:
                        best = (sc, c, off)
                    for (_tid, _side, _u, _v) in _detect_all_ids(im):
                        _old = _cache.get(str(_tid))
                        # ★ 2026-11-12 修：原来用"标签最大"做优胜条件，
                        #   但"标签大"只代表离得近，不代表画面居中。
                        #   改用和扫描一致的评分（偏移 + 0.15*z + 太小惩罚）。
                        _uo = ((_u - 310) ** 2 + (_v - 240) ** 2) ** 0.5
                        _spen = max(0.0, 70.0 - _side) * 4.0
                        _sc = _uo + 0.15 * float(c[2]) + _spen
                        if (_old is None
                                or _sc < _old.get("score", 1e9)):
                            _cache[str(_tid)] = {
                                "pose": [float(c[0]), float(c[1]),
                                         float(c[2]), float(c[3])],
                                "size_px": float(_side),
                                "uv": [float(_u), float(_v)],
                                "score": float(_sc),
                                "seen": time.strftime(
                                    "%Y-%m-%d %H:%M:%S"),
                            }
                    if off < args.scan_early_off:
                        print(f"   → 偏离 {off:.0f}px < "
                              f"{args.scan_early_off:.0f}px，提前结束扫描")
                        break
                _save_cache(_cache)
                if best is None:
                    print("[X] 没有任何位姿能稳定看到标签 — 请检查目标是否在视野内")
                    print(f"    缓存里已知 id: {sorted(_cache.keys())}")
                    return 3
                print(f"   选定 {best[1]}（偏离 {best[2]:.0f}px），回到该位姿确认")
                # ★ 确认最多重试 2 轮：位姿是对的，检测临界态下瞬时失败很常见
                okc = 0
                for _try in range(2):
                    cmd(best[1], args.open_claw, 0, ms=1800, wait=1.8)
                    time.sleep(0.8)
                    okc = 0
                    for _ in range(20):
                        time.sleep(0.2)
                        im = LV.grab_frame(sp)
                        if im is not None and detect_tag(
                                im, _eff_tag_mm(), K, D,
                                target_id=args.target_id):
                            okc += 1
                            if okc >= 3:
                                break
                        else:
                            okc = 0
                    if okc >= 3:
                        break
                    print("   [!] 第 %d 次确认未通过（连续检出 %d/3），重试"
                          % (_try + 1, okc))
                if okc < 3:
                    print("[X] 回到选定起点后标签仍不可见（检测不稳定）")
                    return 3

            cur = pose()
            print(f"起点 ({cur[0]:.0f},{cur[1]:.0f},{cur[2]:.0f},{cur[3]:.1f})")
            trial = _new_trial(cur)

            # ---------- ⓪.6 自动判断类型（YOLO 探针）----------
            if args.target_type == "auto":
                _sp_new = _probe_and_apply_type(sp, args)
                if _sp_new is None:
                    ser.close()
                    return 1
                sp = _sp_new
                print("   探针后继续，当前类型 = %s" % args.target_type)

            # ---------- ⓪.5 用标签法向优化俯仰（可选）----------
            if args.align_normal:
                print("\n⓪.5 用标签法向优化俯仰（目标：光轴正对标签平面）")
                import numpy as _np
                _G = _np.array([0.0, 67.0, 74.2])
                _gdir = _G / _np.linalg.norm(_G)

                def _reach4(tgt):
                    # ★ 必须用 0（当前腕部角），不能用 args.roll —— 那是 fixed 模式的参数，默认 90
                    return reach(tgt, args.open_claw, 0)

                cur2, a_axis = refine_pitch_by_normal(look, _reach4, cur, _gdir)
                cur = cur2
                print("   [normal] 完成，当前光轴夹角 = %s"
                      % ("?" if a_axis is None else "%.1f°" % a_axis))

            # ---------- ① 对准到 ALIGN_DIST（只做相机对准，不动夹爪补偿）----------
            print(f"\n① 对准到距离 {ALIGN_DIST:.0f}mm（相机对准，保持在 {MIN_DIST:.0f}mm 以上）")
            _r_last = None      # 对准过程中最后一次有效检测，供 ② 兜底
            for rd in range(1, args.rounds + 1):
                r, im = look()
                if r is None:
                    print(f"  [{rd}] 看不到标签")
                    break
                _r_last = r
                t = r["t_cam"]
                trial["rounds"] = rd
                print(f"  [{rd}] t_cam=({t[0]:+6.1f},{t[1]:+6.1f},{t[2]:+6.1f})"
                      f"  px=({r['pixel'][0]:.0f},{r['pixel'][1]:.0f}) "
                      f"{r['side_px']:.0f}px")
                err = np.array([0.0, 0.0, ALIGN_DIST]) - t
                if abs(err[0]) < 10 and abs(err[1]) < 10 and abs(err[2]) < 12:
                    trial["align_end_tx"] = round(float(t[0]), 2)
                    trial["align_end_ty"] = round(float(t[1]), 2)
                    trial["align_end_tz"] = round(float(t[2]), 2)
                    trial["align_end_px"] = round(float(r["pixel"][0]), 1)
                    trial["align_end_py"] = round(float(r["pixel"][1]), 1)
                    trial["align_end_side"] = round(float(r["side_px"]), 1)
                    print("     => 对准到位")
                    break
                if args.plan_rot:
                    # ★ 对准也用旋转换算：err 是"相机系里需要的位移"
                    _d = _cam_delta_to_arm(
                        -err, cur[3], np.arctan2(cur[1], cur[0]))  # 位移 = t - target = -err
                    dy = float(np.clip(_d[1], -30, 30))
                else:
                    dy = float(np.clip(err[0] / 1.0, -30, 30))
                # 竖直只用 z：实测 pitch 在高位姿态下方向会反过来，不能用
                dp = 0.0
                # ★ 先对中再前进：标签偏离中心太多时，限制前进量，避免冲出画面
                u_now, v_now = r["pixel"]
                off_px = ((u_now - 310.66) ** 2 + (v_now - 239.84) ** 2) ** 0.5
                if args.plan_rot:
                    if off_px > 90.0:
                        # 偏得远：只对中，前进压到 8mm 以内
                        dz = float(np.clip(_d[2], -38, 38))
                        dx = float(np.clip(_d[0], -8, 8))
                    else:
                        dz = float(np.clip(_d[2], -38, 38))
                        dx = float(np.clip(_d[0], -28, 28))
                else:
                    dz = float(np.clip(err[1] / Z_COEFF, -18, 22))
                    dx = float(np.clip(-err[2] / X_COEFF, -35, 35))
                # 严格保证不低于 MIN_DIST
                dt_z = -0.96 * dx - 0.05 * dz
                if t[2] + dt_z < MIN_DIST and dt_z < 0:
                    sc = max(0.0, (t[2] - MIN_DIST) / (-dt_z))
                    dx *= sc
                    dz *= sc
                print(f"     走 dx={dx:+.0f} dy={dy:+.0f} dz={dz:+.0f} "
                      f"dp={dp:+.1f}")
                # 自适应：走完若丢了标签，退回原地并把步长减半重走
                keep = list(cur)
                s = 1.0
                got_ok = False
                for att in range(4):
                    tgt = [keep[0] + dx * s, keep[1] + dy * s,
                           keep[2] + dz * s, keep[3] + dp * s]
                    got = reach(tgt, args.open_claw, 0)
                    r_chk, im_chk = look()
                    if r_chk is not None:
                        cur = got or tgt
                        got_ok = True
                        break
                    s *= 0.5
                    print(f"       [!] 第{att+1}次丢了标签，退回并把步长减半"
                          f"（{s*100:.0f}%）")
                    back = reach(keep, args.open_claw, 0)
                    keep = back or keep
                if not got_ok:
                    print("       步长已减到很小仍丢标签 -> 停止对准，用当前测量规划")
                    cur = keep
                    t_last = t
                    break
                t_last = t

            # ---------- ② 在 8cm 外一次性算好最终落点与姿态 ----------
            r, im = look()
            if r is None:
                print("[X] 最终确认丢失目标，禁止使用旧测量规划 -> 中止")
                save(im, "noplan")
                return 3
            save(im, "a_plan")
            t = r["t_cam"]
            if args.target_type == "bottle":
                args.roll_mode = "cylinder"
                args.roll_offset = 0.0
            elif args.target_type == "bag":
                args.roll_mode = "tag"
                args.roll_offset = 90.0
            ROLL = resolve_roll(args.roll_mode, args.roll, r)
            if args.roll_offset:
                ROLL += args.roll_offset
                print(f"   [roll-offset] {args.roll_offset:+.0f}°  -> 腕部 {ROLL:+.0f}°")
            # ★ URDF 证实：joint5 的滚转轴穿过夹爪中心 → 滚转【不移动】抓取点。
            #   所以 g_cam 必须是常量，不能随 roll 旋转（之前旋转是错的，导致末端低了 68mm）。
            print(f"   [roll] 模式={args.roll_mode} -> 腕部 {ROLL:+.0f}°")
            print(f"   [g_cam] 固定 {np.round(G_CAM,1)}（URDF: 滚转不移动夹爪中心）")
            dx, dy, dz, dp, err = plan(cur, t, G_CAM, det=r)
            if args.dz_trim:
                dz += args.dz_trim
                print(f"   [dz-trim] 高度修正 {args.dz_trim:+.0f}mm")
            if args.fwd_extra:
                dx += args.fwd_extra
                print(f'   [实验] 额外前进 {args.fwd_extra:.0f}mm（补偿瓶半径）')
            _mark("① 对准")
            print(f"\n② 在 {t[2]:.0f}mm 处一次性规划最终位姿")
            print(f"   当前 t_cam=({t[0]:+.1f},{t[1]:+.1f},{t[2]:+.1f})")
            print(f"   夹爪还差 ({err[0]:+.1f},{err[1]:+.1f},{err[2]:+.1f})")
            print(f"   规划: dx={dx:+.0f} dy={dy:+.0f} dz={dz:+.0f} "
                  f"dp={dp:+.1f}")
            final = [cur[0] + dx, cur[1] + dy, cur[2] + dz,
                     max(PITCH_LIM[0], min(PITCH_LIM[1], cur[3] + dp))]
            print(f"   最终位姿: ({final[0]:.0f},{final[1]:.0f},{final[2]:.0f},"
                  f"{final[3]:.1f})")
            # ★ 行程检查：越界就别硬走（之前规划出 x=436 > 上限 400 还在走）
            # 2026-12-02 实机：控制器声明 x≤400 但实际执行到 447；物理极限是离基座
            # 522mm（LIM_R），所以方框放到 500，真正的守护交给半径检查。
            _lim = {"x": (100, 500), "y": (-450, 450), "z": (20, 500)}
            _oob = []
            for _k, _i in (("x", 0), ("y", 1), ("z", 2)):
                _lo, _hi = _lim[_k]
                if not (_lo <= final[_i] <= _hi):
                    _oob.append("%s=%.0f 超出[%d,%d]" % (_k, final[_i], _lo, _hi))
            if _oob:
                print("   [X] 规划位姿超出行程，拒绝执行: " + "; ".join(_oob))
                trial["note"] = (trial["note"] + " | 超行程").strip(" |")
                save(im, "oob")
                return 4
            trial["plan_dx"] = round(float(dx), 1)
            trial["plan_dy"] = round(float(dy), 1)
            trial["plan_dz"] = round(float(dz), 1)
            trial["final_x"] = round(float(final[0]), 1)
            trial["final_y"] = round(float(final[1]), 1)
            trial["final_z"] = round(float(final[2]), 1)
            trial["final_pitch"] = round(float(final[3]), 1)
            if args.dry:
                print("(dry run)")
                return 0

            # ---------- ③ 先转 roll（悬空）----------
            print(f"\n③ 转 roll={ROLL:+.0f}°（末端仍悬空）")
            cur = reach(cur, args.open_claw, ROLL) or cur
            # ★ 转完 roll 后必须重新确认标签还在（末端滑轨会转进画面形成黑块遮挡）
            r_after, im_after = look()
            if r_after is None:
                print("   [!] 转 roll 后看不到标签（很可能被滑轨遮挡）")
                print("   [!] 尝试转回 roll=0 再确认 ...")
                cur = reach(cur, args.open_claw, 0) or cur
                r_after, im_after = look()
                if r_after is None:
                    print("   [X] 转回后仍看不到 -> 中止（避免盲抓撞到目标）")
                    save(im_after, "roll_blocked")
                    trial["note"] = (trial["note"] + " | roll后遮挡").strip(" |")
                    return 5
                print("   [v] 转回 roll=0 后恢复可见")
            else:
                print("   [v] 转 roll 后标签仍可见")

            # ---------- ④ 两阶段接近：预抬到位 -> 平着前进（之后不再做任何竖直调整）----------
            # 实测：从各种 dx 统计出的下沉比例约 0.40（不是 0.63），比例见 grasp_trials.csv
            # 关键原则（用户要求）：所有竖直调整必须在前进之前完成；
            # 前进之后若再升降，会挤到提手，导致抓不住
            MARGIN = 0.0
            DROP = SINK_RATIO * abs(dx)   # 前进导致的预期下沉
            z_final = cur[2] + dz         # 抓取高度的绝对值
            _mark("②③ 规划与转roll")
            print(f"\n④-1 预抬到 {z_final + DROP:.0f}"
                  f" = 目标高度 {z_final:.0f} + 前进下沉补偿 {DROP:.0f}"
                  f"（比例 {SINK_RATIO}×dx, x/y 锁死，纯竖直）")
            step1 = [cur[0], cur[1], z_final + MARGIN + DROP, final[3]]
            got = reach(step1, args.open_claw, ROLL, iters=5, lock=(0, 1))
            if got:
                print(f"     实到 ({got[0]:.0f},{got[1]:.0f},{got[2]:.0f},"
                      f"{got[3]:.1f})")
            cur = got or step1
            save_snapshot("b1_raised")

            print("\n④-2 平着前进到抓取点（z / pitch 指令锁死；之后不再升降）")
            step2 = [cur[0] + dx, cur[1] + dy, cur[2], final[3]]
            got = reach(step2, args.open_claw, ROLL, iters=5, lock=(2, 3))
            sink = (step1[2] - got[2]) if got else float("nan")
            if args.fix_z and got is not None:
                dz_err = z_final - got[2]
                if abs(dz_err) > 3.0:
                    print("   [fix-z] 实际 z=%.0f 与目标 %.0f 差 %+.0f -> 纠正"
                          % (got[2], z_final, dz_err))
                    got2 = reach([got[0], got[1], z_final, got[3]],
                                 args.open_claw, ROLL, iters=4, lock=(0, 1))
                    if got2:
                        got = got2
            if got:
                print(f"     实到 ({got[0]:.0f},{got[1]:.0f},{got[2]:.0f},"
                      f"{got[3]:.1f})   实际下沉 {sink:+.0f}mm "
                      f"(预测 {DROP:.0f}, 差 {sink - DROP:+.0f})")
            cur = got or step2
            save_snapshot("b2_forward")
            trial["note"] = (trial["note"] +
                             f" | sink实际{sink:.0f}/预测{DROP:.0f}").strip(" |")
            if args.pause_before_close > 0:
                print(f"   [暂停] {args.pause_before_close:.0f} 秒后闭合，请观察两指相对瓶子的位置 ...")
                time.sleep(args.pause_before_close)

                    # ---------- ④-3 触觉找高（可选）----------
            tactile_hit = False
            if args.tactile > 0:
                print(f"\n④-3 触觉找高：以 {args.tactile_step:.0f}mm 步长向下探 "
                      f"最多 {args.tactile:.0f}mm，碰到东西才闭合")
                p = pose()
                z0 = p[2]
                nstep = int(args.tactile / args.tactile_step) + 1
                for k in range(nstep):
                    zz = z0 - k * args.tactile_step
                    # 先张开着降下去
                    cmd([p[0], p[1], zz, p[3]], args.open_claw, ROLL,
                        ms=900, wait=0.5)
                    # 闭合一次，看是否被挡
                    g = pose()
                    cmd([g[0], g[1], g[2], g[3]], _close_value(), ROLL,
                        ms=1100, wait=0.8)
                    pay = ask(0x41, 0.5)
                    pos = load = None
                    if pay and len(pay) >= 25 and pay[0] == 0x41:
                        v = struct.unpack("<12h", pay[1:25])
                        pos, load = v[10], v[11]
                    hit = (pos is not None and
                           (pos < args.contact_pos or abs(load) > args.contact_load))
                    print(f"     探深 {k*args.tactile_step:3.0f}mm  z={zz:5.1f}  "
                          f"位置={pos}  负载={load}  {'★碰到' if hit else '空'}")
                    if hit:
                        tactile_hit = True
                        break
                    # 张开继续往下
                    cmd([g[0], g[1], g[2], g[3]], args.open_claw, ROLL,
                        ms=700, wait=0.4)
                if tactile_hit:
                    print("   ★ 触觉找到目标，夹爪保持闭合")
                else:
                    print("   [X] 下探到位仍未接触目标 -> 中止（避免乱抓）")
                    save_snapshot("tactile_miss")
                    trial["note"] = (trial["note"] + " | 触觉未接触").strip(" |")
                    return 6

        else:
            print("①~④ 跳过识别（--skip-detect），"
                  "直接去固定抓取位姿")
            _fg = [float(v) for v in args.fixed_grasp.replace(" ", ",").split(",")]
            if len(_fg) < 4:
                print("[X] --fixed-grasp 需要 4 个数: x,y,z,pitch")
                return 2
            ROLL = 0.0
            print(f"   目标 ({_fg[0]:.0f},{_fg[1]:.0f},{_fg[2]:.0f},"
                  f"{_fg[3]:.1f})  roll=0  claw={args.open_claw:.0f}")
            _got = reach(_fg, args.open_claw, 0.0, iters=6, tol=8.0)
            _now = _got or pose()
            if _now:
                _e = ((_now[0] - _fg[0]) ** 2 + (_now[1] - _fg[1]) ** 2
                      + (_now[2] - _fg[2]) ** 2) ** 0.5
                print(f"   实到 ({_now[0]:.0f},{_now[1]:.0f},{_now[2]:.0f},"
                      f"{_now[3]:.1f})  误差 {_e:.0f}mm")
            tactile_hit = False
            trial = _new_trial(_now)
            trial["note"] = args.note + " | skip-detect"

        _mark("④ 两阶段接近")
        # ---------- ⑤ 闭合 + 抬升 ----------
        if tactile_hit:
            print("\n⑤ 闭合（触觉探查时已夹住，跳过重复闭合）")
        else:
            print("\n⑤ 闭合")
            cmd(pose(), _close_value(), ROLL, ms=1500, wait=1.8)
        # ★ 用夹爪伺服位置判断是否夹到东西（不依赖相机，脱离笔记本也能用）
        _ok, _gap, _pos = grasp_ok()
        if _pos is not None:
            trial["grasp_ok"] = bool(_ok)
            trial["j6_pos"] = _pos
            trial["j6_gap"] = _gap
            if _ok is True:
                print("   [判据] ✅ 夹到东西  j6位置=%d  差值=%d" % (_pos, _gap))
            elif _ok is False:
                print("   [判据] ❌ 夹空      j6位置=%d  差值=%d" % (_pos, _gap))
            else:
                print("   [判据] ? 读数异常   j6位置=%s" % _pos)
        else:
            print("   [判据] ? 读不到 j6 位置")
        save_snapshot("c_closed")
        # ★ 2026-11-11：判据明确失败时不要继续放置（放空气还谎报成功）
        if _ok is False:
            print("   [X] 没夹到东西，不执行放置，直接返回 7")
            trial["verdict"] = "grasp_failed"
            return 7
        p = pose()
        _mark("⑤ 闭合")
        print(f"⑥ 抬升 {args.lift:.0f}mm")
        cmd([p[0], p[1], p[2] + args.lift, p[3]], _close_value(),
            ROLL, ms=2200, wait=2.2)
        save_snapshot("d_lifted")
        print(f"\n终点 ({p[0]:.0f},{p[1]:.0f},{p[2]+args.lift:.0f},{p[3]:.1f})")

        _mark("⑥ 抬升")
        # ---------- ⑦ 放置 ----------
        place_ok = None
        if args.do_place:
            try:
                px, py, pz = [float(v) for v in args.place.replace(" ", ",").split(",")]
            except Exception:
                print("   [!] --place 格式错，跳过放置")
                px = py = pz = None
            if px is not None:
                # =====================================================
                # 2026-11-15 新增：储物框「四角俯视」放置
                # =====================================================
                if args.place_mode == "corner":
                    _CORNER_AZ = {"左后": 138.7, "右后": -138.7,
                                  "左前": 41.3, "右前": -41.3}
                    _az = _CORNER_AZ[args.place_corner]
                    _rr = args.place_r_release
                    _zh = args.place_z_high
                    _zr = args.place_z_release
                    _step = max(10.0, args.place_yaw_step)
                    print(f"\n⑦ 放置到储物框【{args.place_corner}】角"
                          f"（方位 {_az:+.1f}°）")
                    print(f"   方案：抬到 z={_zh:.0f} -> 转 yaw -> "
                          f"俯视到 (r={_rr:.0f}, z={_zr:.0f}) -> 释放")

                    # ---- ⑦-1 先竖直抬到高位（不改 yaw）----
                    _q = pose()
                    _r_now = (_q[0] ** 2 + _q[1] ** 2) ** 0.5
                    _az_now = np.degrees(np.arctan2(_q[1], _q[0])) \
                        if _r_now > 1.0 else _az
                    print(f"   ⑦-1 抬到高位 z={_zh:.0f}（当前方位 {_az_now:+.0f}°）")
                    reach([_q[0], _q[1], _zh, 0.0], _close_value(), 0.0,
                          iters=1, tol=14.0, lock=(0, 1))
                    _q = pose()
                    print(f"        实到 ({_q[0]:.0f},{_q[1]:.0f},{_q[2]:.0f},"
                          f"{_q[3]:.1f})")

                    # ---- ⑦-2 转 yaw 到目标方位（避开 ±180° 禁区）----
                    _d = (_az - _az_now + 180.0) % 360.0 - 180.0
                    _path = [_az_now + _d * (i + 1) /
                             max(1, int(abs(_d) / _step) + 1)
                             for i in range(max(1, int(abs(_d) / _step) + 1))]
                    # 若路径穿过 |az|>165 的禁区，改成从正前方绕
                    if any(abs(a) > 165.0 for a in _path):
                        _d2 = _d - 360.0 if _d > 0 else _d + 360.0
                        _n = max(1, int(abs(_d2) / _step) + 1)
                        _path = [_az_now + _d2 * (i + 1) / _n
                                 for i in range(_n)]
                        print(f"        路径穿过 ±180° 禁区 -> 从正前方绕行"
                              f"（{_d2:+.0f}°）")
                    print(f"   ⑦-2 转 yaw {_az_now:+.0f}° -> {_az:+.0f}°"
                          f"（{len(_path)} 个航点）")
                    for _k, _a in enumerate(_path, 1):
                        _wx = _rr * np.cos(np.radians(_a))
                        _wy = _rr * np.sin(np.radians(_a))
                        reach([_wx, _wy, _zh, 0.0], _close_value(), 0.0,
                              iters=1, tol=20.0)
                        _q = pose()
                        print(f"        航点{_k}/{len(_path)} yaw {_a:+.0f}° "
                              f"-> ({_q[0]:.0f},{_q[1]:.0f},{_q[2]:.0f})")

                    # ---- ⑦-3 改为俯视姿态（只降不转，j3 下折）----
                    _rx = _rr * np.cos(np.radians(_az))
                    _ry = _rr * np.sin(np.radians(_az))
                    print(f"   ⑦-3 改为俯视姿态 ({_rx:.0f},{_ry:.0f},{_zr:.0f})"
                          f" pitch=-92")
                    reach([_rx, _ry, _zr, -92.0], _close_value(), 0.0,
                          iters=1, tol=20.0)
                    _q = pose()
                    _jv = joint_angles()
                    print(f"        实到 ({_q[0]:.0f},{_q[1]:.0f},{_q[2]:.0f},"
                          f"{_q[3]:.1f})")
                    if _jv:
                        print(f"        关节 j2={_jv[1]:+.1f} j3={_jv[2]:+.1f} "
                              f"j4={_jv[3]:+.1f} j5={_jv[4]:+.1f}"
                              f"  （规格 +90/-90/-90/0）")

                    # ---- ⑦-4 张开释放 ----
                    print("   ⑦-4 张开夹爪释放")
                    _before = j6_position()
                    cmd([_q[0], _q[1], _q[2], _q[3]], args.open_claw,
                        0.0, ms=1600, wait=2.0)
                    _after = j6_position()
                    print(f"        j6: {_before} -> {_after}")
                    trial["placed"] = True
                    trial["place_ok"] = True
                    trial["end_x"] = round(float(_q[0]), 1)
                    trial["end_y"] = round(float(_q[1]), 1)
                    trial["end_z"] = round(float(_q[2]), 1)
                    trial["end_pitch"] = round(float(_q[3]), 1)
                    place_ok = True

                    # ---- ⑦-5 抬回高位，离开框 ----
                    print("   ⑦-5 抬回高位退开")
                    reach([_q[0], _q[1], _zh, 0.0], args.open_claw, 0.0,
                          iters=1, tol=20.0)
                    _q = pose()
                    print(f"        实到 ({_q[0]:.0f},{_q[1]:.0f},{_q[2]:.0f})")
                else:
                    safe_z = max(p[2] + args.lift, args.place_safe_z)
                    # ★ 2026-11-12：机械臂带负载时有 -36~-53mm 的系统性下沉
                    #   （空载 -16~-20 + 负载额外 -24）。0x0B/0x42 都读不到真实偏差，
                    #   只能开环补偿。详见 docs/20-统一度量衡 §12.5
                    # ★ 只补偿【最终松开高度 pz】，不补偿搬运安全高度 safe_z。
                    #   否则 safe_z 抬高后放置点可能超出臂展（实测 safe_z=409 时
                    #   (150,300,409) 离基座 529mm 超限，会被可达性检查拦下）。
                    trial["place_base_z_mm"] = float(pz)
                    _zc = args.place_z_comp
                    if args.payload_g > 100 and args.place_z_comp_load:
                        _zc += args.place_z_comp_load
                    if _zc:
                        _pz_orig = pz
                        pz += _zc
                        print(f"   [z-comp] 松开高度补偿 {_zc:+.0f}mm"
                              f"（基础 {args.place_z_comp:.0f}"
                              + (f" + 带载 {args.place_z_comp_load:.0f}"
                                 if args.place_z_comp_load else "")
                              + f"，{_pz_orig:.0f} -> {pz:.0f}）")
                    print(f"\n⑦ 放置到 ({px:.0f},{py:.0f},{pz:.0f})  安全高度 {safe_z:.0f}")
                    # ★ 放置段全部用 reach()（位置环确认到位），
                    #   否则大行程一次 cmd 会没走完就发下一条导致错位
                    q = pose()
                    # ★★ 2026-11-12 顺序调整：先回撤、再抬升
                    #   实测（带约 300g 负载）：在最大伸展位置 x≈362（离基座 483mm）
                    #   命令抬升 57mm，实际反而下降 59mm（命令 z=320，实到 z=204，
                    #   相对命令目标差 -116mm）。
                    #   原因：力臂最长处重力矩最大，肩部撑不住。
                    #   先收缩到臂根附近 → 力臂变短 → 再抬升就容易了。
                    _r_now = (q[0] ** 2 + q[1] ** 2) ** 0.5
                    _r_place = (px ** 2 + py ** 2) ** 0.5
                    _q0z = q[2]
                    if _r_now > 260 or _r_place > 300:
                        print(f"   ⑦-1a 先回撤到 (200,80) 保持 z={_q0z:.0f}"
                              f"（收缩后再抬，避大高度伸展抬升）")
                        reach([200.0, 80.0, _q0z, 0.0], _close_value(), 0.0,
                              iters=1, tol=18.0)
                        # ★ 2026-11-12 用户反馈：过渡段机械臂在"反复点头"。
                        #   原因是 reach() 的迭代补偿循环：每轮都"命令目标 -> 读到偏低
                        #   -> 把残差加回去再命令 -> 又抬又落"。过渡航点根本不需要精度，
                        #   所以这里 iters=1（只发一次，不迭代），点头消失。
                        #   精度修正只留在 ⑦-2b 放置点做一次。
                        _q = pose()
                        print(f"        实到 ({_q[0]:.0f},{_q[1]:.0f},{_q[2]:.0f},"
                              f"{_q[3]:.1f})  dz={_q[2] - _q0z:+.0f}")
                        q = _q
                    # 7-1 收缩后再抬到安全高度（过渡动作：iters=1，不迭代防点头）
                    print(f"   ⑦-1 抬到安全高度 {safe_z:.0f}")
                    reach([q[0], q[1], safe_z, 0.0], _close_value(), 0.0,
                          iters=1, tol=10.0, lock=(0, 1))
                    _q = pose()
                    print(f"        实到 ({_q[0]:.0f},{_q[1]:.0f},{_q[2]:.0f},"
                          f"{_q[3]:.1f})  dz={_q[2] - safe_z:+.0f}")
                    # 7-2 转到放置点方位（保持在安全高度，pitch 归零）
                    # ★ 2026-11-11：加中间航点。实测带负载时从句尾直飞放置点，
                    #   竖直误差可达 110mm（j3/j4 柔性在负载下放大，编码器看不到）。
                    #   把一次大 yaw 变化拆成两次可显著减小该误差。
                    # ★ 2026-11-12 修：原来把航点放在"与目标同一方位角、半径 230"上，
                    #   方位角 63° 时 x = 230*cos(63°) = 103，正好压在 x>=100 的下限，
                    #   臂在临界位姿撑不住 -> j2 过载跳闸 -> 整臂前倒（事故记录 docs/24）。
                    #   现在改成【回撤点(200,80) 与 放置点 的中点】，绝对安全。
                    # ★★ 2026-11-12 方案 B：把方位角变化拆成多步
                    #   追踪实测：⑦-2a 一步转 25.6° 掉了 103mm（r=258 带负载）。
                    #   改成沿极坐标插值 N 步，每步只转 ~10°、只伸 ~30mm，
                    #   并逐步打印 dz，用来验证"小步=小下沉"的假设。
                    _r0 = (200.0 ** 2 + 80.0 ** 2) ** 0.5      # 回撤点半径 215
                    _a0 = math.atan2(80.0, 200.0)              # 回撤点方位 21.8°
                    _r1 = (px ** 2 + py ** 2) ** 0.5           # 放置点半径 335
                    _a1 = math.atan2(py, px)                   # 放置点方位 63.4°
                    _nseg = max(1, int(args.place_seg))
                    _ok_wp = True
                    for _k in range(1, _nseg):
                        _t = _k / float(_nseg)
                        _rk = _r0 + (_r1 - _r0) * _t
                        _ak = _a0 + (_a1 - _a0) * _t
                        _wx = _rk * math.cos(_ak)
                        _wy = _rk * math.sin(_ak)
                        if not _check_reachable(_wx, _wy, safe_z,
                                                "⑦-2a 航点%d/%d" % (_k, _nseg)):
                            print("        -> 航点不可达，直接去放置点")
                            _ok_wp = False
                            break
                        print(f"   ⑦-2a[{_k}/{_nseg}] ({_wx:.0f},{_wy:.0f},{safe_z:.0f})"
                              f"  r={_rk:.0f} az={math.degrees(_ak):.1f}°")
                        reach([_wx, _wy, safe_z, 0.0], _close_value(), 0.0,
                              iters=1, tol=18.0)
                        _q = pose()
                        print(f"        实到 ({_q[0]:.0f},{_q[1]:.0f},{_q[2]:.0f},"
                              f"{_q[3]:.1f})  dz={_q[2] - safe_z:+.0f}")
                    # ★★ 2026-11-12 重力补偿（位置域）
                    #   舵机 P=32/I=0 -> 稳态误差 ∝ 重力力矩。
                    #   模型：Δz = a2·G2(q) + a3·G3(q)（8 位姿标定，RMS 4.5mm；
                    #        260g 载荷外推误差 3.5mm）
                    #   把预测的下沉量预加到目标 z 上，臂就会停在真正的目标高度。
                    _dz_sag = 0.0
                    if args.gravity_comp:
                        _dz_sag = gravity_sag_dz(args.payload_g / 1000.0)
                        print(f"   [重力补偿] 预测下沉 Δz={_dz_sag:+.1f}mm"
                              f"（载荷 {args.payload_g:.0f}g）"
                              f" -> 目标 z {safe_z:.0f} 预加至 {safe_z - _dz_sag:.0f}")
                        safe_z -= _dz_sag
                        pz -= _dz_sag
                    print(f"   ⑦-2b 移到放置点上方 ({px:.0f},{py:.0f},{safe_z:.0f})")
                    _abort_place = not _check_reachable(px, py, safe_z, "⑦-2b 放置点")
                    if _abort_place:
                        print("        -> 放置点不可达，放弃放置")
                        place_ok = False
                        trial["placed"] = False
                        trial["place_unreachable"] = True
                    else:
                        # 最终放置点做残差修正（过渡段仍是 iters=1，不点头）。
                        # 默认 2 = 3/3 验证值；--place-iters 加大可对抗静摩擦。
                        reach([px, py, safe_z, 0.0], _close_value(), 0.0,
                              iters=args.place_iters, tol=10.0)
                    q2 = pose()
                    print(f"        实到 ({q2[0]:.0f},{q2[1]:.0f},{q2[2]:.0f},{q2[3]:.1f})")
                    _e = ((q2[0] - px) ** 2 + (q2[1] - py) ** 2) ** 0.5
                    trial["place_transit_command_z_mm"] = float(safe_z)
                    trial["place_release_command_z_mm"] = float(pz)
                    trial["place_transit_reported_z_mm"] = float(q2[2])
                    trial["place_transit_error_z_mm"] = float(q2[2] - safe_z)
                    trial["place_reported_minus_release_z_mm"] = float(q2[2] - pz)
                    trial["place_reported_minus_base_z_mm"] = float(
                        q2[2] - trial["place_base_z_mm"])
                    _dz = q2[2] - safe_z          # 带符号：负=偏低，正=偏高
                    # ★★ 2026-11-12 用户提出：放置容错应该【水平严格、竖直放宽】
                    #   理由：x/y 偏了东西会掉到袋子外（必须准）；
                    #         z 偏低只是"松手早了一点"，东西仍落在目标正上方。
                    #   实测带载放置会偏低 40~220mm，原来 |±40| 的判据导致
                    #   几乎每次放置都被放弃 —— 任务失败，反而不如松手。
                    #   新判据：
                    #     水平 > --place-e-tol(40)      -> 放弃（位置不对）
                    #     偏高 > --place-ez-high(20)    -> 放弃（会砸）
                    #     偏低 > --place-ez-low(200)    -> 放弃（太低，可能压到桌面）
                    _bad = (_e > args.place_e_tol
                            or _dz > args.place_ez_high
                            or _dz < -args.place_ez_low)
                    if _bad:
                        print(f"        [!] 放置点误差超容错 水平 {_e:.0f}mm"
                              f"(限 {args.place_e_tol:.0f}) / "
                              f"竖直 {_dz:+.0f}mm"
                              f"(限 -{args.place_ez_low:.0f}~+{args.place_ez_high:.0f})"
                              f"（目标 z={safe_z:.0f} 实到 {q2[2]:.0f}），放弃放置")
                        place_ok = False
                        trial["placed"] = False
                        trial["place_err"] = round(_e, 1)
                        trial["place_err_z"] = round(_dz, 1)
                        _abort_place = True
                    else:
                        if abs(_dz) > 5:
                            print(f"        [容错内] 竖直 {_dz:+.0f}mm 在允许范围内"
                                  f"(-{args.place_ez_low:.0f}~+{args.place_ez_high:.0f})"
                                  f"，按实际位置释放")
                        trial["place_err"] = round(_e, 1)
                        trial["place_err_z"] = round(_dz, 1)
                        _abort_place = False
                    if _abort_place:
                        print("   [HOLDING_ERROR] 放置失败且物品可能仍在夹爪中")
                        print("   [HOLDING_ERROR] 禁止复位、禁止开始下一目标")
                        trial["placed"] = False
                        trial["holding_error"] = "place_out_of_tolerance_or_unreachable"
                        return 8
                    # 7-3 下降到放置高度
                    if not _abort_place:
                        # ★ 2026-11-12：带载时会偏低很多。如果机械臂【已经在释放高度
                        #   以下】，再"下降到 pz"等于往上爬，必然失败 —— 直接松手。
                        if q2[2] <= pz + 5.0:
                            print(f"   ⑦-3 跳过下降（实测 z={q2[2]:.0f} 已不高于"
                                  f"释放高度 {pz:.0f}，直接松手）")
                        elif abs(pz - safe_z) < 5.0:
                            print(f"   ⑦-3 跳过下降（放置高度 {pz:.0f} 已等于安全高度 "
                                  f"{safe_z:.0f}，空操作）")
                        else:
                            print(f"   ⑦-3 下降到 {pz:.0f}")
                            reach([px, py, pz, q2[3]], _close_value(), 0.0,
                                  iters=1, tol=10.0, lock=(0, 1))
                    # 7-4 张开夹爪
                    if not _abort_place:
                        print("   ⑦-4 张开夹爪放下")
                        _bf = pose_full()
                        _bj = j6_position()
                        print(f"        张开前 j6={_bj} "
                              + (f"回读claw={_bf[4]:.0f} 臂=({_bf[0]:.0f},{_bf[1]:.0f},{_bf[2]:.0f})"
                                 if _bf else "回读失败"))
                        print(f"        下发 claw={args.open_claw:.0f} roll=0 "
                              f"目标=({px:.0f},{py:.0f},{pz:.0f},{q2[3]:.1f})")
                        # ★ 2026-11-11：放置段用 roll=0（放置点附近 roll 会被强制成 0）
                        # ★ 释放必须【确认成功】才继续，否则不抬升、不复位
                        _released = _release_claw(px, py, pz, q2[3])
                        if not _released:
                            print("        [X] 释放失败：夹爪三次都没张开")
                            print("            保持当前姿态不动，不做抬升/复位，避免带着物体"
                                  "移动或把物体夹坏")
                            trial["placed"] = False
                            trial["release_failed"] = True
                            place_ok = False
                            print("        [HOLDING_ERROR] RELEASE_FAILED")
                            return 9
                    # 7-5 抬升离开
                    if not _abort_place:
                        place_ok = True
                        trial["place_x"] = round(px, 1)
                        trial["place_y"] = round(py, 1)
                        trial["place_z"] = round(pz, 1)
                        trial["placed"] = True
                        print("   ⑦-5 退开放下（必须真正离开袋子）")
                        # ★ 2026-11-11：原来 ⑦-5 只是"抬到 safe_z"，
                        #   当 pz == safe_z 时它是空操作 -> 夹爪张开了但机械臂没动，
                        #   袋子挂在指尖不掉（第 2 轮实测复现）。
                        #   现在改成【朝臂根部方向】真正退开（远离放置点且不会超行程）。
                        _rx = 200.0 - px
                        _ry = 80.0 - py
                        _rlen = (_rx ** 2 + _ry ** 2) ** 0.5
                        if _rlen < 1.0:
                            _rx, _ry, _rlen = -1.0, 0.0, 1.0
                        _back = args.retract_mm
                        _tx = max(100.0, min(500.0, px + _rx / _rlen * _back))
                        _ty = max(-450.0, min(450.0, py + _ry / _rlen * _back))
                        _tz = max(pz, min(500.0, max(safe_z, pz) + 40.0))
                        print(f"        后退到 ({_tx:.0f},{_ty:.0f},{_tz:.0f}) "
                              f"（退 {_back:.0f}mm + 抬 40mm）")
                        cmd([_tx, _ty, _tz, q2[3]], args.open_claw, 0.0,
                            ms=2200, wait=2.2)
                        _after = pose()
                        if _after:
                            print(f"        退开后位姿 ({_after[0]:.0f},"
                                  f"{_after[1]:.0f},{_after[2]:.0f})  "
                                  f"j6={j6_position()}")
                        trial["end_x"] = round(_tx, 1)
                        trial["end_y"] = round(_ty, 1)
                        trial["end_z"] = round(_tz, 1)
                        trial["end_pitch"] = round(q2[3], 1)

        else:
            print("\n⑦ 跳过放置（--no-place）")

        # ---------- 记录本次试验 ----------
        # 若已执行放置，end_* 用放置终止点；否则用抬升终止点
        if not trial.get("placed"):
            trial["end_x"] = round(float(p[0]), 1)
            trial["end_y"] = round(float(p[1]), 1)
            trial["end_z"] = round(float(p[2] + args.lift), 1)
            trial["end_pitch"] = round(float(p[3]), 1)
        trial["verdict"] = args.verdict
        trial["note"] = args.note
        logdir = os.path.join(HERE, "..", "data")
        os.makedirs(logdir, exist_ok=True)
        # JSONL preserves optional fields without corrupting a shared CSV header.
        from trial_record import append_trial
        csvp = append_trial(logdir, trial)
        print(f"[记录] 已写入 {csvp}")

        _mark("⑦ 放置与释放")
        if not args.no_reset:
            print("\n⑦ 复位")
            ser.write(frame(CMD_ARM_RESET))
            ser.flush()
            time.sleep(4.0)
            # ★ 2026-11-11 实测：ARM_RESET 把夹爪硬编码成 claw=0（全闭, j6=2047），
            #   不是全开。这里补一条张开，让复位后夹爪处于全开（claw=-95 = 57.4mm）。
            try:
                _rp = pose()
                if _rp is not None:
                    ser.write(frame(CMD_SET_POSE, struct.pack(
                        "<7h", int(_rp[3] * 10), int(round(_rp[0])),
                        int(round(_rp[1])), int(round(_rp[2])), 0,
                        int(args.open_claw), 1600)))
                    ser.flush()
                    time.sleep(2.0)
                    _rg = pose_full()
                    _rj = j6_position()
                    print(f"   复位后已张开夹爪: claw={_rg[4]:.0f} j6={_rj}"
                          if _rg else "   复位后读不到位姿")
            except Exception as _re:
                print("   复位后张开夹爪异常:", _re)
        _mark("复位")
        print(f"===== 总耗时 {time.time()-_T0:.1f} 秒 =====")
        print(">>> 提起来了吗？")
        return 0
    finally:
        try:
            if args.claw_torque is not None and _claw_torque_orig is not None:
                _write_max_torque(6, int(_claw_torque_orig))
                print(f"[力矩] 已恢复夹爪力矩 {_claw_torque_orig}")
        except Exception as _e:
            print("[力矩] 恢复失败:", _e)
        cam_close()
        ser.close()


if __name__ == "__main__":
    sys.exit(main())
