# Lab7.py
# 功能：ArUco 自動避障（看到 id=1 向右、id=2 向左）+ PID 穩定 + 手動覆蓋最高優先
# 需求：part1.npz（含 K / dist）、keyboard_djitellopy.py（內含 keyboard(self, key)）
# 備註：OpenCV 不同版本的 aruco API 可能略有差異，程式已做相容處理。

import cv2
import numpy as np
import math
import time
from djitellopy import Tello

# ---- 嘗試用課堂提供的 PID；若沒有，就用內建簡版 ----
try:
    from pyimagesearch.pid import PID
except Exception:
    class PID:
        def __init__(self, kP=0.0, kI=0.0, kD=0.0):
            self.kP, self.kI, self.kD = kP, kI, kD
            self.ie = 0.0
            self.prev = 0.0
        def reset(self):
            self.ie, self.prev = 0.0, 0.0
        def update(self, e, dt=0.05):
            self.ie += e * dt
            de = (e - self.prev) / dt if dt > 1e-6 else 0.0
            out = self.kP*e + self.kI*self.ie + self.kD*de
            self.prev = e
            return out

import keyboard_djitellopy  # 你提供的手控函式

# ---- 載入相機內參 ----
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

# ---- 參數區 ----
marker_len_m = 0.15        # ArUco 邊長（公尺）
TARGET_DIST  = 2.0         # 期望距離（公尺）
AUTO_TAKEOFF = True        # True：開程式自動起飛；False：用鍵盤 '1' 起飛
# 速度上限（Tello -100~100；建議保守）
LR_MAX, FB_MAX, UD_MAX, YW_MAX = 30, 30, 30, 60
DEADBAND = 3               # 小於此值視為 0（避免抖動）
RIGHT_PUSH = 20            # 規則性右推的最小值（看到 id=1）
LEFT_PUSH  = -20           # 規則性左推的最小值（看到 id=2）

def clip_deadband(x, lo, hi, dead=DEADBAND):
    v = int(max(lo, min(hi, x)))
    if abs(v) < dead:
        v = 0
    return v

def get_aruco_handles():
    # 兼容不同 OpenCV 版本
    if hasattr(cv2.aruco, "getPredefinedDictionary"):
        dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    else:
        dic = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)

    if hasattr(cv2.aruco, "DetectorParameters_create"):
        params = cv2.aruco.DetectorParameters_create()
    else:
        params = cv2.aruco.DetectorParameters()  # 某些版本

    return dic, params

def pick_closest(ids, tvecs):
    """同時看到多顆時，取 z 最小（最近）的那顆"""
    best_id, best_t = None, None
    best_z = 1e9
    for i, mid in enumerate(ids.flatten()):
        z = float(tvecs[i].ravel()[2])
        if z < best_z:
            best_z = z
            best_id = int(mid)
            best_t = tvecs[i]
    return best_id, best_t

def main():
    # ---- 初始化 Tello ----
    drone = Tello()
    drone.connect()
    print("Battery:", drone.get_battery())
    drone.streamon()
    frame_reader = drone.get_frame_read()

    # ---- PID（先從 P 為主，I=0，D 小一點即可）----
    pid_lr  = PID(kP=0.40, kI=0.0, kD=0.10)  # x -> 左右
    pid_fb  = PID(kP=0.40, kI=0.0, kD=0.10)  # z -> 前後(距離)
    pid_ud  = PID(kP=0.40, kI=0.0, kD=0.10)  # y -> 上下
    pid_yw  = PID(kP=0.50, kI=0.0, kD=0.20)  # 角度 -> 旋轉

    # ---- ArUco ----
    dic, params = get_aruco_handles()

    # ---- 起飛（可切換）----
    if AUTO_TAKEOFF:
        time.sleep(0.6)
        drone.takeoff()
        # 微微上升避免地效
        drone.send_rc_control(0, 0, 20, 0)
        time.sleep(0.6)
        drone.send_rc_control(0, 0, 0, 0)

    last_t = time.time()

    try:
        while True:
            frame = frame_reader.frame
            if frame is None:
                continue

            # ---- 手動鍵盤覆蓋（最高優先權）----
            k = cv2.waitKey(1) & 0xFF
            if k != 255:
                keyboard_djitellopy.keyboard(drone, k)  # 你提供的手控函式
                if k == 27:  # ESC 離開
                    break
                # 手控時不做自動控制
                cv2.imshow("drone", frame)
                continue

            # ---- 自動控制：偵測 marker ----
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = cv2.aruco.detectMarkers(gray, dic, parameters=params)

            if ids is not None and len(ids) > 0:
                # 繪出偵測結果
                cv2.aruco.drawDetectedMarkers(frame, corners, ids)

                # 位姿估測
                rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                    corners, marker_len_m, K, dist
                )

                # 取最近那顆 marker
                mid, tbest = pick_closest(ids, tvecs)
                # 找對應的 rvec
                idx = list(map(int, ids.flatten())).index(mid)
                rbest = rvecs[idx]

                # 繪軸
                cv2.aruco.drawAxis(frame, K, dist, rbest, tbest, 0.05)

                # 取得相對位置（相機座標系）
                x, y, z = map(float, tbest.ravel())  # x:右正，y:下正，z:前正(距離)
                # 算左右偏角（用 Z 軸）
                R, _ = cv2.Rodrigues(rbest)
                Zp = R.dot(np.array([0.0, 0.0, 1.0]))
                angle_deg = math.degrees(math.atan2(Zp[0], Zp[2]))  # 右偏為正

                # PID 更新
                now = time.time()
                dt = max(1e-3, now - last_t)
                last_t = now

                # 誤差定義
                err_lr = x                 # + 代表在右邊 -> 往左推（PID 會算出負值）
                err_fb = TARGET_DIST - z   # 想維持距離
                err_ud = -y                # OpenCV y 向下為正，取負讓「上」為正
                err_yw = angle_deg         # 右偏正 -> 逆時針轉為負，PID 會處理

                # PID 輸出
                lr = clip_deadband(pid_lr.update(err_lr, dt), -LR_MAX, LR_MAX, DEADBAND)
                fb = clip_deadband(pid_fb.update(err_fb, dt), -FB_MAX, FB_MAX, DEADBAND)
                ud = clip_deadband(pid_ud.update(err_ud, dt), -UD_MAX, UD_MAX, DEADBAND)
                yw = clip_deadband(pid_yw.update(err_yw, dt), -YW_MAX, YW_MAX, DEADBAND)

                # ---- Lab7 第一段規則：看到 1 -> 向右、看到 2 -> 向左 ----
                # 用規則性左右推力覆蓋 PID 的左右（避免互搶），其餘軸維持 PID 穩定
                if mid == 1:
                    lr_cmd = max(RIGHT_PUSH, lr)      # 至少給固定右推
                elif mid == 2:
                    lr_cmd = min(LEFT_PUSH, lr)       # 至少給固定左推
                else:
                    lr_cmd = lr                        # 其他 id 不做強制左右

                drone.send_rc_control(
                    clip_deadband(lr_cmd, -LR_MAX, LR_MAX, DEADBAND),
                    fb, ud, yw
                )

                # OSD
                cv2.putText(frame,
                            f"ID:{mid}  x:{x:.2f} y:{y:.2f} z:{z:.2f} ang:{angle_deg:.1f}",
                            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,255,0), 2)
            else:
                # 沒看到 marker：安全起見先懸停（也可改成微前進尋找）
                drone.send_rc_control(0, 0, 0, 0)
                cv2.putText(frame, "No marker", (10, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,0,255), 2)

            cv2.imshow("drone", frame)

    finally:
        try:
            drone.send_rc_control(0, 0, 0, 0)
            time.sleep(0.2)
            drone.land()
        except Exception:
            pass
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
