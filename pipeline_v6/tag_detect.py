# -*- coding: utf-8 -*-
"""tag_detect.py —— 鲁棒的 AprilTag 检测

★★ 2026-11-11 更换主检测器 ★★
    原实现用 cv2.aruco（OpenCV 自带），实测在真机图像上检出率只有 1/5，
    而且单帧耗时 160~1040ms（因为外层套了多倍率重试）。

    改用官方 AprilTag 3 的 Python 封装 dt_apriltags（pip install dt-apriltags）：
        同一批 5 张真机图像： OpenCV 1/5  ->  官方 4/5
        单帧耗时：            160~1040ms ->  5~6ms（快 30~170 倍）

    对比数据见 sim/scripts/compare_detectors.py。

    保留 cv2.aruco 作为 fallback（dt_apriltags 不可用时）。

返回格式保持兼容：
    dict(pixel, corners, side_px, sides, squareness, t_cam, rvec, R, id, method)
"""
from __future__ import annotations

import cv2
import numpy as np

# ---------- 主检测器：官方 AprilTag 3 ----------
try:
    from dt_apriltags import Detector as _ATDetector
    _AT = _ATDetector(families="tag36h11")
    HAVE_AT = True
except Exception:                                    # noqa: BLE001
    _AT = None
    HAVE_AT = False

# ---------- 备用：OpenCV aruco ----------
_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
_CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))


def _cv_detector():
    """返回 (检测器或参数字典, 是否新 API)

    ★ 2026-11-12 修：原来无条件用 cv2 4.7+ 的新 API
      （DetectorParameters / ArucoDetector），在狗载 Orin 的 cv2 4.2.0 上
      导入即崩：module 'cv2.aruco' has no attribute 'DetectorParameters'。
      现在做自动分支：
        cv2 >= 4.7 -> DetectorParameters() + ArucoDetector
        cv2 <= 4.6 -> DetectorParameters_create() + cv2.aruco.detectMarkers
      两版参数名一致（adaptiveThreshWinSizeMin 等），设置代码共用。
    """
    is_new = hasattr(cv2.aruco, "ArucoDetector")
    p = (cv2.aruco.DetectorParameters() if is_new
         else cv2.aruco.DetectorParameters_create())
    p.adaptiveThreshWinSizeMin = 3
    p.adaptiveThreshWinSizeMax = 53
    p.adaptiveThreshWinSizeStep = 4
    p.minMarkerPerimeterRate = 0.01
    p.maxMarkerPerimeterRate = 4.0
    p.polygonalApproxAccuracyRate = 0.08
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    p.cornerRefinementWinSize = 7
    p.cornerRefinementMaxIterations = 50
    if is_new:
        return cv2.aruco.ArucoDetector(_DICT, p), True
    return p, False


_CV, _CV_IS_NEW = _cv_detector()


def _cv_detect(gray):
    """兼容两种 API 的检测调用，统一返回 (corners, ids, rejected)"""
    if _CV_IS_NEW:
        return _CV.detectMarkers(gray)
    return cv2.aruco.detectMarkers(gray, _DICT, parameters=_CV)


def _detect_official(gray, target_id=None):
    """官方库检测，返回 (corners 4x2, id) 或 (None, None)

    target_id 不为 None 时只接受该 id（多目标场景必须用）。
    """
    if not HAVE_AT:
        return None, None
    res = _AT.detect(gray)
    if not res:
        return None, None
    if target_id is not None:
        res = [d for d in res if int(d.tag_id) == int(target_id)]
        if not res:
            return None, None
    # 多个里选最大的
    best = max(res, key=lambda d: float(
        np.mean([np.linalg.norm(d.corners[i] - d.corners[(i + 1) % 4])
                 for i in range(4)])))
    return np.asarray(best.corners, float).reshape(-1, 2), int(best.tag_id)


def _detect_cv(gray, target_id=None):
    """OpenCV 备用检测（多倍率）"""
    # ★ 2026-11-12：Orin 上 cv2 4.2 的检测器对低对比度/微模糊实拍图很不鲁棒。
    #   文档 docs/11 实测：加 cv2.equalizeHist（全局直方图均衡）后 scale=1 就能检出。
    #   放在放大之前，成本极低。
    _g_eq = cv2.equalizeHist(gray)
    attempts = [("raw", gray, 1.0), ("eq", _g_eq, 1.0)]
    for sc in (2.0, 3.0):
        attempts.append(("up%gx" % sc, cv2.resize(
            gray, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC), sc))
    attempts.append(("clahe+up2x", cv2.resize(
        _CLAHE.apply(gray), None, fx=2.0, fy=2.0,
        interpolation=cv2.INTER_CUBIC), 2.0))
    for name, g, sc in attempts:
        corners, ids, _ = _cv_detect(g)
        if ids is None or len(ids) == 0:
            continue
        flat = ids.ravel()
        if target_id is not None:
            idxs = [i for i in range(len(flat)) if int(flat[i]) == int(target_id)]
            if not idxs:
                continue
            k = max(idxs, key=lambda i: np.mean(
                [np.linalg.norm(corners[i][0][j] -
                                corners[i][0][(j + 1) % 4]) for j in range(4)]))
        else:
            k = int(np.argmax([np.mean([np.linalg.norm(c[0][i] - c[0][(i + 1) % 4])
                                        for i in range(4)]) for c in corners]))
        c = corners[k].reshape(-1, 2) / sc
        return c, int(flat[k]), name
    return None, None, None


def detect_tag(img_bgr, tag_mm, K, D, target_id=None):
    """返回 dict(...) 或 None

    优先用官方 AprilTag 3；不可用或没检出时退回 OpenCV 多倍率。
    target_id 不为 None 时只接受该 id（多目标场景必须用）。
    """
    if img_bgr is None:
        return None
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    c, mid, method = None, None, None

    if HAVE_AT:
        c, mid = _detect_official(gray, target_id)
        method = "apriltag3"

    if c is None:
        c, mid, cvname = _detect_cv(gray, target_id)
        method = "opencv-" + (cvname or "?")
        if c is None:
            return None

    s2 = tag_mm / 2.0
    objp = np.array([[-s2, s2, 0], [s2, s2, 0],
                     [s2, -s2, 0], [-s2, -s2, 0]], np.float32)
    ok, rv, tv = cv2.solvePnP(objp, c.reshape(-1, 1, 2), K, D,
                              flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None

    sides = [float(np.linalg.norm(c[i] - c[(i + 1) % 4])) for i in range(4)]
    return dict(pixel=(float(c[:, 0].mean()), float(c[:, 1].mean())),
                corners=c, side_px=float(np.mean(sides)), sides=sides,
                squareness=max(sides) / max(min(sides), 1e-6),
                t_cam=tv.ravel(), rvec=rv.ravel(),
                R=cv2.Rodrigues(rv)[0], id=mid, method=method)


if __name__ == "__main__":
    import sys
    img = cv2.imread(sys.argv[1] if len(sys.argv) > 1 else "_now.jpg")
    z = np.load("camera_intrinsics.npz")
    r = detect_tag(img, 16.0, z["K"], z["D"])
    print("主检测器:", "官方 AprilTag 3" if HAVE_AT else "OpenCV aruco")
    print(r if r is None else
          f"id={r['id']} pixel=({r['pixel'][0]:.0f},{r['pixel'][1]:.0f}) "
          f"side={r['side_px']:.0f}px t_cam={np.round(r['t_cam'],1)} "
          f"method={r['method']}")
