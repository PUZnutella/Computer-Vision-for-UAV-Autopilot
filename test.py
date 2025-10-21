import os, time, glob
import numpy as np
import cv2
from djitellopy import Tello

PATTERN_SIZE = (9, 6)     # 內角點數（cols, rows）
SQUARE_SIZE  = 0.024      # 每格邊長（公尺）
SAVE_DIR     = "samples"  # 樣本影像輸出資料夾
MIN_SAMPLES  = 12         
AUTO_SAVE    = True       # 角點穩定時自動存圖
STABLE_FRAMES= 6          # 連續幾個 frame 偵測到角點才視為穩定
DISPLAY_SCALE= 0.8        # 顯示視窗縮放比例
OUT_NPZ      = "part1.npz"

# 角點細化條件
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)

# 準備棋盤
objp = np.zeros((PATTERN_SIZE[0]*PATTERN_SIZE[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:PATTERN_SIZE[0], 0:PATTERN_SIZE[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def draw_text(img, text, y, scale=0.8, color=(0,255,0)):
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)

def calibrate_from_folder(img_dir, pattern_size, objp, out_npz):
    images = sorted(glob.glob(os.path.join(img_dir, "*.png")) +
                    glob.glob(os.path.join(img_dir, "*.jpg")) +
                    glob.glob(os.path.join(img_dir, "*.jpeg")))
    print(f"[i] 樣本數：{len(images)}")
    if len(images) < 8:
        raise SystemExit("[X] 樣本少於 8，無法校正")

    objpoints, imgpoints = [], []
    h, w = None, None
    used = 0
    #讀照片
    for fn in images:
        img = cv2.imread(fn)
        if img is None:
            print(f"[!] 讀取失敗：{fn}")
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if h is None:
            h, w = gray.shape[:2]
        ok, corners = cv2.findChessboardCorners(gray, pattern_size)
        if not ok:
            print("[-] skip (no corners):", fn)
            continue
        corners2 = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), SUBPIX_CRITERIA)
        objpoints.append(objp)
        imgpoints.append(corners2)
        used += 1
        print("[+] used:", fn)

    if used < 8:
        raise SystemExit("[X] 有效樣本(<8)不足，請再多拍一些角度與距離")

    # 標定相機
    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, (w, h), None, None)

    # RMSE
    tot_err, tot_pts = 0.0, 0
    for i in range(len(objpoints)):
        proj, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], K, dist)
        err = cv2.norm(imgpoints[i], proj, cv2.NORM_L2)
        tot_err += err*err
        tot_pts += len(objpoints[i])
    rmse = (tot_err / tot_pts) ** 0.5

    np.savez(out_npz, K=K, dist=dist, image_size=(w, h), rmse=rmse)
    print("\n=== Calibration Result ===")
    print("K =\n", K)
    print("dist =", dist.ravel())
    print("image_size =", (w, h))
    print("RMSE reprojection error =", rmse)
    print(f"[✓] saved -> {out_npz}")

def main():
    ensure_dir(SAVE_DIR)
    # 連無人機
    tello = Tello()
    print("[i] 連線 Tello ...")
    tello.connect()  
    try:
        bat = tello.get_battery()
        print(f"[i] Battery: {bat}%")
    except Exception as e:
        print("[!] 讀取電量失敗：", e)

    tello.streamon()
    time.sleep(0.5)
    frame_reader = tello.get_frame_read()
    #看現在最後的index
    next_idx = len([f for f in os.listdir(SAVE_DIR) if f.lower().endswith((".png",".jpg",".jpeg"))])

    stable_count = 0
    last_corners = None
    saved = 0

    print("[i] 操作說明：")
    print("    - 自動存圖：角點連續穩定偵測到時會自動存（可關 AUTO_SAVE）。")
    print("    - 手動存圖：視窗聚焦時按 'S' 存圖。")
    print("    - 結束擷取：按 'Q'。擷取 >= MIN_SAMPLES 會直接開始校正。")
    print(f"    - 目標樣本數：{MIN_SAMPLES}")

    while True:
        frame = frame_reader.frame
        if frame is None:
            continue

        h, w = frame.shape[:2]
        disp = cv2.resize(frame, (int(w*DISPLAY_SCALE), int(h*DISPLAY_SCALE)))
        #偵測內角點
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ok, corners = cv2.findChessboardCorners(gray, PATTERN_SIZE)

        if ok:
            #lab4
            corners2 = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), SUBPIX_CRITERIA)
            scale = DISPLAY_SCALE
            c_scaled = (corners2 * scale).astype(np.float32)
            cv2.drawChessboardCorners(disp, PATTERN_SIZE, c_scaled, True)

            # 判斷穩定性，穩定就++，和上一貞比
            if last_corners is not None and last_corners.shape == corners2.shape:
                move = np.linalg.norm(corners2 - last_corners, axis=2).mean()
                if move < 0.8:  
                    stable_count += 1
                else:
                    stable_count = 0
            else:
                stable_count = 0
            last_corners = corners2.copy()

            draw_text(disp, f"Chessboard: FOUND   stable={stable_count}/{STABLE_FRAMES}", 30, color=(0,255,0))

            # 自動存穩定的圖
            if AUTO_SAVE and stable_count >= STABLE_FRAMES:
                fname = os.path.join(SAVE_DIR, f"tello_{next_idx:03d}.png")
                cv2.imwrite(fname, frame)
                print(f"[+] saved: {fname}")
                next_idx += 1
                saved += 1
                stable_count = 0 
        else:
            draw_text(disp, "Chessboard: NOT FOUND", 30, color=(0,0,255))
            stable_count = 0
            last_corners = None

        draw_text(disp, f"samples: {next_idx}  (press S to save, Q to quit)", 60, color=(255,255,0))
        draw_text(disp, f"target >= {MIN_SAMPLES}", 90, color=(255,255,0))

        cv2.imshow("Tello Calibration Capture", disp)
        key = cv2.waitKey(1) & 0xff
        if key == ord('s') or key == ord('S'):
            # 手動拍的邏輯
            fname = os.path.join(SAVE_DIR, f"tello_{next_idx:03d}.png")
            cv2.imwrite(fname, frame)
            print(f"[+] saved (manual): {fname}")
            next_idx += 1
            saved += 1
        elif key == ord('q') or key == ord('Q'):
            break

        # 達目標數自動跳出
        if next_idx >= MIN_SAMPLES:
            print(f"[i] 已蒐集 {next_idx} 張，開始校正 ...")
            break

    cv2.destroyAllWindows()
    tello.streamoff()
    try:
        tello.end()
    except Exception:
        pass

    # 校正
    calibrate_from_folder(SAVE_DIR, PATTERN_SIZE, objp, OUT_NPZ)

if __name__ == "__main__":
    main()
