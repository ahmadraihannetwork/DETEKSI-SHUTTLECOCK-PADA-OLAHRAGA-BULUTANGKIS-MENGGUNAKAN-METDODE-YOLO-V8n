# save as inout_courtline_manualhomography_resize.py
from ultralytics import YOLO
import cv2
import numpy as np
import sys

# ----------------- USER TUNABLE -----------------
VIDEO_PATH       = "badminton_match.mp4"
MODEL_OBJ_PATH   = "runs/train/shuttlecock-v4-yolov8s-960b2/weights/best.pt"

# ukuran template lapangan (standar BWF badminton court 13.4m x 6.1m)
TEMPLATE_W, TEMPLATE_H = 1340, 610  # skala piksel

# ----------------- GLOBAL -----------------
clicked_points = []
Hmat = None
scale_ratio = 1.0
preview_frame = None   # untuk ditampilkan saat kalibrasi

# ----------------- UTILS -----------------
def get_homography(corners):
    dst = np.array([
        [0,0],
        [TEMPLATE_W-1,0],
        [TEMPLATE_W-1,TEMPLATE_H-1],
        [0,TEMPLATE_H-1]
    ], dtype="float32")
    Hm,_ = cv2.findHomography(dst, corners, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    return Hm

def draw_template_lines(frame, Hm):
    """gambar seluruh garis lapangan standar badminton"""
    lines_template = []
    # garis luar
    lines_template += [
        [(0,0),(TEMPLATE_W,0)],                        
        [(0,TEMPLATE_H),(TEMPLATE_W,TEMPLATE_H)],      
        [(0,0),(0,TEMPLATE_H)],                        
        [(TEMPLATE_W,0),(TEMPLATE_W,TEMPLATE_H)]       
    ]
    # garis servis tengah
    lines_template.append([(TEMPLATE_W//2,0),(TEMPLATE_W//2,TEMPLATE_H)])
    # garis servis depan & belakang
    front = int(1.98/6.1 * TEMPLATE_H)   # 1.98m
    back  = TEMPLATE_H - front
    lines_template.append([(0,front),(TEMPLATE_W,front)])
    lines_template.append([(0,back),(TEMPLATE_W,back)])
    # proyeksi ke frame
    for (p1,p2) in lines_template:
        pts = np.array([[p1],[p2]], dtype="float32").reshape(-1,1,2)
        dst = cv2.perspectiveTransform(pts, Hm).astype(int)
        cv2.line(frame, tuple(dst[0,0]), tuple(dst[1,0]), (0,0,255), 2, cv2.LINE_AA)

# ----------------- MOUSE CALLBACK -----------------
def click_event(event, x, y, flags, param):
    global clicked_points, preview_frame, scale_ratio
    if event == cv2.EVENT_LBUTTONDOWN:
        # konversi koordinat dari tampilan kecil ke ukuran asli
        x_full = int(x / scale_ratio)
        y_full = int(y / scale_ratio)
        clicked_points.append([x_full, y_full])
        # gambar titik pada frame preview (resize)
        cv2.circle(preview_frame, (x,y), 5, (0,255,0), -1)
        cv2.imshow("Calibration", preview_frame)

# ----------------- MAIN -----------------
print("Loading model...")
model_obj   = YOLO(MODEL_OBJ_PATH)
print("Model loaded.")

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("Error: cannot open", VIDEO_PATH); sys.exit(1)

W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
FPS = cap.get(cv2.CAP_PROP_FPS) or 25
out = cv2.VideoWriter("output_inout_manualhomography.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W,H))

# ---- ambil frame pertama untuk kalibrasi
ret, frame0 = cap.read()
if not ret: 
    print("Error: no frame"); sys.exit(1)

# resize untuk kalibrasi agar lebih kecil
display_w = 800
scale_ratio = display_w / W
display_h = int(H * scale_ratio)
preview_frame = cv2.resize(frame0.copy(), (display_w, display_h))

cv2.imshow("Calibration", preview_frame)
cv2.setMouseCallback("Calibration", click_event)

print("Klik 4 sudut lapangan (urut: kiri-atas, kanan-atas, kanan-bawah, kiri-bawah). Tekan 'q' jika selesai.")

while True:
    cv2.imshow("Calibration", preview_frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q") and len(clicked_points)==4:
        break

cv2.destroyWindow("Calibration")
corners = np.array(clicked_points, dtype="float32")
Hmat = get_homography(corners)
print("Calibration done. Homography fixed.")

# reset video
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

# ----------------- MAIN LOOP -----------------
prev_shuttle = []
while True:
    ret, frame = cap.read()
    if not ret: break

    if Hmat is not None:
        draw_template_lines(frame, Hmat)

    res = model_obj(frame)[0]

    # players
    for b in res.boxes:
        if int(b.cls[0])==2:
            x1,y1,x2,y2 = map(int, b.xyxy[0].tolist())
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,255),2)
            cv2.putText(frame,"Player",(x1,y1-5),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,255),1)

    # shuttlecock
    curr_sh=[]
    for b in res.boxes:
        if int(b.cls[0])==0:
            x1,y1,x2,y2 = map(int,b.xyxy[0].tolist())
            xc,yc = int((x1+x2)/2), int((y1+y2)/2)
            curr_sh.append((xc,yc))
            status,color="OUT",(0,0,255)
            if Hmat is not None:
                pt = np.array([[[xc,yc]]],dtype="float32")
                pt_warp = cv2.perspectiveTransform(pt, np.linalg.inv(Hmat)).astype(int)[0,0]
                xt,yt = pt_warp
                if 0<=xt<TEMPLATE_W and 0<=yt<TEMPLATE_H:
                    status,color="IN",(0,255,0)
            cv2.circle(frame,(xc,yc),6,color,-1)
            cv2.putText(frame,status,(xc,yc-10),cv2.FONT_HERSHEY_SIMPLEX,0.7,color,2)
            cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)

    for (sx,sy) in prev_shuttle:
        cv2.circle(frame,(sx,sy),3,(180,180,180),-1)
    prev_shuttle=curr_sh

    cv2.imshow("In/Out Detection", frame)
    out.write(frame)
    if cv2.waitKey(1)&0xFF==ord("q"): break

cap.release(); out.release(); cv2.destroyAllWindows()
print("Output saved: output_inout_manualhomography.mp4")
