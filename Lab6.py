import cv2
import numpy as np
import math
from djitellopy import Tello
from pyimagesearch.pid import PID
import keyboard_djitellopy

# --- 載入相機校正參數 ---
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

# ArUco marker 實際邊長 (公尺)
marker_len_m = 0.15


def main():
    # --- 初始化 Tello ---
    drone = Tello()
    drone.connect()
    drone.streamon()
    frame_read = drone.get_frame_read()

    # --- PID 參數設定 ---
    pid_x = PID(kP=0.4, kI=0.0, kD=0.1)
    pid_y = PID(kP=0.4, kI=0.0, kD=0.1)
    pid_z = PID(kP=0.4, kI=0.0, kD=0.1)
    pid_yaw = PID(kP=0.5, kI=0.0, kD=0.2)

    target_dist = 2.0  # 期望距離（公尺）

    # --- ArUco 初始化 ---
    aruco = cv2.aruco
    dic = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    params = aruco.DetectorParameters_create()

    while True:
        frame = frame_read.frame
        if frame is None:
            continue

        # --- 手動控制（最高優先權）---
        key = cv2.waitKey(1) & 0xFF
        if key != 255:
            keyboard_djitellopy.keyboard(drone, key)  # 呼叫你的函式
            cv2.imshow("drone", frame)
            if key == 27:  # ESC
                break
            continue

        # --- ArUco 偵測 ---
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = aruco.detectMarkers(gray, dic, parameters=params)

        if ids is not None and len(ids) > 0:
            aruco.drawDetectedMarkers(frame, corners, ids)
            rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(corners, marker_len_m, K, dist)

            for rvec, tvec in zip(rvecs, tvecs):
                aruco.drawAxis(frame, K, dist, rvec, tvec, 0.03)
                x, y, z = tvec.ravel()

                # --- 計算旋轉角度 ---
                R, _ = cv2.Rodrigues(rvec)
                Z = np.array([0, 0, 1])
                Zp = R.dot(Z)
                angle_deg = math.degrees(math.atan2(Zp[0], Zp[2]))

                # --- PID 控制 ---
                err_z = target_dist - z
                err_x = x
                err_y = -y
                err_yaw = angle_deg

                vx = int(np.clip(pid_x.update(err_x), -30, 30))
                vy = int(np.clip(pid_y.update(err_y), -30, 30))
                vz = int(np.clip(pid_z.update(err_z), -30, 30))
                vyaw = int(np.clip(pid_yaw.update(err_yaw), -60, 60))

                drone.send_rc_control(vx, vz, vy, vyaw)

                cv2.putText(frame, f"x:{x:.2f} y:{y:.2f} z:{z:.2f} angle:{angle_deg:.1f}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("drone", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()