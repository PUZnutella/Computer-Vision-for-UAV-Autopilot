import cv2
import numpy as np
import time
import math
from djitellopy import Tello
from pyimagesearch.pid import PID

# ---------- 改成：從 part1.npz 載入 K、dist（其餘不動） ----------
# 請把 part1.npz 放在與 lab5.py 同一資料夾
_calib = np.load("part1.npz")
if "K" in _calib:
    K = _calib["K"].astype(np.float32)
elif "cameraMatrix" in _calib:
    K = _calib["cameraMatrix"].astype(np.float32)
else:
    raise ValueError("part1.npz 缺少 K / cameraMatrix")

if "dist" in _calib:
    dist = _calib["dist"].astype(np.float32)
elif "distCoeffs" in _calib:
    dist = _calib["distCoeffs"].astype(np.float32)
else:
    raise ValueError("part1.npz 缺少 dist / distCoeffs")
# ------------------------------------------------------------

marker_len_m = 0.15  # [Part1] 你的 ArUco 邊長（公尺），例：6公分→0.06（這行保留、依實際尺寸修改）

def main():
    # Tello
    drone = Tello()
    drone.connect()
    #time.sleep(10)
    drone.streamon()
    frame_read = drone.get_frame_read()

    # ---- Part1：準備 ArUco 偵測器 ----
    aruco = cv2.aruco
    dic = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    params = aruco.DetectorParameters_create()

    while True:
        frame = frame_read.frame

        # ---- Part1：ArUco 偵測 + 位姿估測 + 標註 ----
        if frame is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = aruco.detectMarkers(gray, dic, parameters=params)
            if ids is not None and len(ids) > 0:
                aruco.drawDetectedMarkers(frame, corners, ids)
                for i, marker_id in enumerate(ids):
                    pts = corners[i][0]                 # 4x2
                    cx, cy = pts.mean(axis=0).astype(int)
                    cv2.putText(frame, f"id:{marker_id}",
                                (cx - 10, cy - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(
                    corners, marker_len_m, K, dist
                )
                for rvec, tvec in zip(rvecs, tvecs):
                    aruco.drawAxis(frame, K, dist, rvec, tvec, 0.03)
                    x, y, z = tvec.ravel()
                    cv2.putText(frame, f"x:{x:.2f} y:{y:.2f} z:{z:.2f} m",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        cv2.imshow("drone", frame)
        key = cv2.waitKey(33)

    #cv2.destroyAllWindows()

if __name__ == '__main__':
    main()