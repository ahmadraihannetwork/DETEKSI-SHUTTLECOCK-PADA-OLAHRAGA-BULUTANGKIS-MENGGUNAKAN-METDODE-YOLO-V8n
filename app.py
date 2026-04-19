import os
import io
import re
import time
import shutil
import subprocess
import threading
import logging
import json 
from typing import List, Optional

import cv2
import numpy as np
import torch
from fastapi import FastAPI, UploadFile, File, HTTPException, Request, Form, BackgroundTasks
from fastapi.responses import HTMLResponse, StreamingResponse, FileResponse, Response, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware

# ---------- CONFIG ----------
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("inout-app")

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure folders
os.makedirs("static", exist_ok=True)
os.makedirs("uploads", exist_ok=True)
os.makedirs("static/uploads", exist_ok=True)
os.makedirs("static/frames", exist_ok=True)
OUTPUT_DIR = os.path.join("static", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Mount static
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Constants
MODEL_OBJ_PATH = "train_by_colab/yolov8n_9/weights/last_20250929_195324.pt"
TEMPLATE_W, TEMPLATE_H = 1340, 610

# Lazy-model globals
_model_lock = threading.Lock()
_model_obj = None  # type: Optional[object]
_model_device = None

# Streaming filename regex
OUTPUT_FILENAME_RE = re.compile(r"^output_[0-9a-f]{16}\.(mp4|jpg)$")

# ---------- Model Loader ----------
def load_model_once():
    global _model_obj, _model_device
    if _model_obj is not None:
        return _model_obj
    with _model_lock:
        if _model_obj is not None:
            return _model_obj
        try:
            from ultralytics import YOLO
        except Exception as e:
            logger.exception("ultralytics.YOLO import failed: %s", e)
            _model_obj = None
            return None
        try:
            logger.info("Loading YOLO model from %s ...", MODEL_OBJ_PATH)
            _model_obj = YOLO(MODEL_OBJ_PATH)
            _model_device = "cuda" if torch.cuda.is_available() else "cpu"
            try:
                _model_obj.to(_model_device)
                if _model_device == "cuda":
                    _model_obj.half()
            except Exception as dev_e:
                logger.warning("Failed to move model to device: %s", dev_e)
            logger.info("Model loaded on %s", _model_device)
            return _model_obj
        except Exception as e:
            logger.exception("Failed to instantiate YOLO model: %s", e)
            _model_obj = None
            return None

# ---------- Utilities ----------
def get_homography(corners):
    dst = np.array([
        [0, 0],
        [TEMPLATE_W - 1, 0],
        [TEMPLATE_W - 1, TEMPLATE_H - 1],
        [0, TEMPLATE_H - 1]
    ], dtype="float32")
    Hm, _ = cv2.findHomography(dst, np.array(corners, dtype="float32"),
                               method=cv2.RANSAC, ransacReprojThreshold=5.0)
    return Hm

def draw_template_lines(frame, Hm):
    lines_template = [
        [(0, 0), (TEMPLATE_W, 0)],
        [(0, TEMPLATE_H), (TEMPLATE_W, TEMPLATE_H)],
        [(0, 0), (0, TEMPLATE_H)],
        [(TEMPLATE_W, 0), (TEMPLATE_W, TEMPLATE_H)],
        [(TEMPLATE_W // 2, 0), (TEMPLATE_W // 2, TEMPLATE_H)]
    ]
    front = int(1.98 / 6.1 * TEMPLATE_H)
    back = TEMPLATE_H - front
    lines_template.append([(0, front), (TEMPLATE_W, front)])
    lines_template.append([(0, back), (TEMPLATE_W, back)])
    for (p1, p2) in lines_template:
        pts = np.array([[p1], [p2]], dtype="float32").reshape(-1, 1, 2)
        dst = cv2.perspectiveTransform(pts, Hm).astype(int)
        cv2.line(frame, tuple(dst[0, 0]), tuple(dst[1, 0]), (0, 0, 255), 2, cv2.LINE_AA)

def ffmpeg_reencode_to_streamable(input_path: str, output_path: str, preset: str = "fast", crf: int = 23, timeout: int = 600) -> subprocess.CompletedProcess:
    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
        "-vf", "format=yuv420p",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an", "-threads", "0",
        output_path
    ]
    logger.info("Running ffmpeg: %s", " ".join(cmd))
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return proc
    except subprocess.TimeoutExpired as e:
        logger.exception("ffmpeg timeout")
        raise
    except FileNotFoundError:
        logger.error("FFmpeg not found on PATH. Video may not play in browser.")
        raise

# =======================================================
# 🔹 FITUR EKSTRAK FRAME (FFMPEG PRIORITAS + FALLBACK OPENCV)
# =======================================================
def extract_frames(video_path: str, output_dir: str, fps_target: int = 10, last_seconds: float = 3) -> List[str]:
    os.makedirs(output_dir, exist_ok=True)
    frame_paths = []
    
    # Dapatkan durasi video menggunakan ffprobe (untuk validasi di kedua metode)
    try:
        duration_cmd = [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", video_path
        ]
        duration = float(subprocess.check_output(duration_cmd).decode().strip())
        if last_seconds > duration:
            logger.warning("last_seconds (%s) lebih besar dari durasi video (%s detik). Ekstrak seluruh video.", last_seconds, duration)
            last_seconds = duration
    except Exception as e:
        logger.warning("Gagal mendapatkan durasi video: %s. Lanjutkan tanpa validasi.", e)
        duration = None
    
    # Prioritaskan FFmpeg
    frame_pattern = os.path.join(output_dir, "frame_%04d.jpg")
    cmd = [
        "ffmpeg", "-y", "-sseof", f"-{last_seconds}", "-i", video_path,
        "-vf", f"fps={fps_target}",
        "-q:v", "2",  # Kualitas baik
        "-t", str(last_seconds),  # Batasi output ke last_seconds
        frame_pattern
    ]
    try:
        logger.info("Extracting last %s seconds with FFmpeg: %s", last_seconds, " ".join(cmd))
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=600)
        logger.info("FFmpeg extract success: %s", proc.stdout)
    except Exception as ffmpeg_err:
        logger.warning("FFmpeg failed (%s). Falling back to OpenCV.", ffmpeg_err)
        # Fallback OpenCV
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise ValueError("Gagal membuka video dengan OpenCV")
            
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            interval = max(1, int(round(fps / fps_target)))
            
            # Hitung starting frame untuk last_seconds
            seek_frames = max(0, total_frames - int(fps * last_seconds))
            cap.set(cv2.CAP_PROP_POS_FRAMES, seek_frames)
            
            frame_count = seek_frames
            saved = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                # Simpan setiap interval frame dari segmen akhir
                if (frame_count - seek_frames) % interval == 0:
                    frame_name = f"frame_{saved:04d}.jpg"
                    frame_path = os.path.join(output_dir, frame_name)
                    cv2.imwrite(frame_path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                    frame_paths.append(frame_path)
                    saved += 1
                frame_count += 1
                # Batasi jika melebihi last_seconds (berdasarkan frame)
                if (frame_count - seek_frames) > int(fps * last_seconds):
                    break
            cap.release()
            logger.info("OpenCV extract success: %d frames from last %s seconds", saved, last_seconds)
        except Exception as cv_err:
            logger.error("OpenCV fallback failed: %s", cv_err)
            raise
    
    # Koleksi dan return path relatif, urutkan berdasarkan nama file
    files = sorted([f for f in os.listdir(output_dir) if f.lower().endswith('.jpg')])
    for f in files:
        full_path = os.path.join(output_dir, f)
        rel_path = "/static" + full_path.split("static")[1].replace(os.sep, "/")
        frame_paths.append(rel_path)
    
    return frame_paths

@app.post("/extract_frames")
async def extract_frames_api(file: UploadFile = File(...), fps: int = Form(10)):
    if fps < 1 or fps > 30:
        raise HTTPException(status_code=400, detail="FPS must be between 1 and 30")
    if not file.filename or not file.filename.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
        raise HTTPException(status_code=400, detail="Only video files allowed (MP4, AVI, MOV, MKV)")
    
    timestamp = int(time.time())
    video_ext = os.path.splitext(file.filename)[1]
    video_path = os.path.join("static/uploads", f"temp_extract_{timestamp}{video_ext}")
    output_dir = os.path.join("static/frames", f"frames_{timestamp}")
    
    try:
        # Simpan upload
        with open(video_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        logger.info("Uploaded temp video for extract: %s", video_path)
        
        # Ekstrak
        frames = extract_frames(video_path, output_dir, fps_target=fps)
        
        # Hapus temp
        if os.path.exists(video_path):
            os.remove(video_path)
        
        return JSONResponse({"frames": frames, "total": len(frames), "fps": fps})
    except Exception as e:
        logger.exception("Extract frames API error: %s", e)
        # Cleanup jika error
        if os.path.exists(video_path):
            os.remove(video_path)
        raise HTTPException(status_code=500, detail=f"Extraction failed: {str(e)}")

# ---------- Background Processing for Video ----------
def process_video_task(video_path: str, corners: List[List[int]], task_id: str):
    log_file = os.path.join(OUTPUT_DIR, f"log_{task_id}.txt")
    progress_file = os.path.join(OUTPUT_DIR, f"progress_{task_id}.txt")
    temp_output = os.path.join(OUTPUT_DIR, f"temp_output_{task_id}.mp4")
    final_output = os.path.join(OUTPUT_DIR, f"output_{task_id}.mp4")

    try:
        model = load_model_once()
        if model is None:
            logger.error("[task:%s] model not available", task_id)
            with open(progress_file, "w") as f:
                f.write("-1.00")
            with open(log_file, "w") as lf:
                lf.write("Model load failed. Check server environment.\n")
            return

        if not os.path.exists(video_path):
            logger.error("[task:%s] input video missing: %s", task_id, video_path)
            with open(progress_file, "w") as f:
                f.write("-1.00")
            with open(log_file, "w") as lf:
                lf.write("Input video not found on server.\n")
            return

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error("[task:%s] cv2 cannot open input", task_id)
            with open(progress_file, "w") as f:
                f.write("-1.00")
            with open(log_file, "w") as lf:
                lf.write("cv2.VideoCapture failed to open input.\n")
            return

        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        FPS = cap.get(cv2.CAP_PROP_FPS) or 25
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(temp_output, fourcc, FPS, (W, H))
        if not out.isOpened():
            logger.error("[task:%s] cannot open VideoWriter", task_id)
            cap.release()
            with open(progress_file, "w") as f:
                f.write("-1.00")
            return

        Hm = get_homography(corners) if corners else None

        kalman = cv2.KalmanFilter(4, 2)
        kalman.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        kalman.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        kalman.processNoiseCov = np.eye(4, dtype=np.float32) * 0.005
        kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.3
        kalman.errorCovPost = np.eye(4, dtype=np.float32) * 0.03

        is_kalman_initialized = False
        missed_frames = 0
        max_missed = 3
        prev_box_size = (20, 20)
        prev_shuttle = []
        detections = []

        batch_size = 8
        batch_frames = []
        current_frame = 0

        min_overlay_w = 260
        min_overlay_h = 64
        overlay_margin = 24
        text_padding = 14

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            batch_frames.append(frame.copy())
            current_frame += 1

            if len(batch_frames) == batch_size or current_frame == total_frames:
                try:
                    res_gen = model(batch_frames, stream=True, conf=0.10, classes=[0,1])
                    res_list = list(res_gen)
                except Exception as e:
                    logger.exception("[task:%s] model inference failed: %s", task_id, e)
                    with open(progress_file, "w") as f:
                        f.write("-1.00")
                    with open(log_file, "w") as lf:
                        lf.write(f"Model inference error: {e}\n")
                    break

                for idx, res in enumerate(res_list):
                    try:
                        shuttle_boxes = [b for b in res.boxes if int(b.cls[0]) == 0 and float(b.conf[0]) > 0.10]
                        if shuttle_boxes:
                            best_shuttle = max(shuttle_boxes, key=lambda b: float(b.conf[0]) if hasattr(b, 'conf') else 0.0)
                            x1, y1, x2, y2 = map(int, best_shuttle.xyxy[0].tolist())
                            xc, yc = int((x1 + x2) / 2), int((y1 + y2) / 2)
                            detections.append({'frame': idx, 'xc': xc, 'yc': yc, 'box': (x1, y1, x2, y2)})
                        else:
                            detections.append({'frame': idx, 'xc': None, 'yc': None, 'box': None})
                    except Exception:
                        detections.append({'frame': idx, 'xc': None, 'yc': None, 'box': None})

                batch_frames = []

        cap.release()
        cap = cv2.VideoCapture(video_path)
        current_frame = 0
        batch_frames = []

        for detection in detections:
            ret, frame = cap.read()
            if not ret:
                break
            frame_proc = frame.copy()
            current_frame += 1

            if Hm is not None:
                try:
                    draw_template_lines(frame_proc, Hm)
                except Exception:
                    logger.exception("[task:%s] draw_template_lines failed", task_id)

            status_text = "Tidak Terdeteksi"
            status_color = (180, 180, 180)

            xc, yc = detection['xc'], detection['yc']
            box = detection['box']

            if xc is not None and yc is not None:
                if not is_kalman_initialized:
                    kalman.statePost = np.array([[xc], [yc], [0], [0]], dtype=np.float32)
                    is_kalman_initialized = True
                else:
                    kalman.predict()
                    measurement = np.array([[xc], [yc]], dtype=np.float32)
                    corrected = kalman.correct(measurement)
                    xc, yc = int(corrected[0][0]), int(corrected[1][0])
                missed_frames = 0
                prev_box_size = (box[2] - box[0], box[3] - box[1])
                x1, y1, x2, y2 = box
                status_text = "OUT"
                status_color = (0, 0, 255)
                if Hm is not None:
                    pt = np.array([[[xc, yc]]], dtype="float32")
                    try:
                        pt_warp = cv2.perspectiveTransform(pt, np.linalg.inv(Hm)).astype(int)[0, 0]
                        xt, yt = int(pt_warp[0]), int(pt_warp[1])
                        if 0 <= xt < TEMPLATE_W and 0 <= yt < TEMPLATE_H:
                            status_text = "IN"
                            status_color = (0, 255, 0)
                    except Exception:
                        pass
            else:
                if is_kalman_initialized and missed_frames < max_missed:
                    predicted = kalman.predict()
                    xc, yc = int(predicted[0][0]), int(predicted[1][0])
                    if 0 < xc < W and 0 < yc < H:
                        half_w, half_h = prev_box_size[0] / 2, prev_box_size[1] / 2
                        x1, y1, x2, y2 = int(xc - half_w), int(yc - half_h), int(xc + half_w), int(yc + half_h)
                        status_text = "OUT"
                        status_color = (0, 0, 255)
                        missed_frames += 1
                    else:
                        missed_frames += 1
                        xc, yc = None, None
                else:
                    missed_frames += 1
                    xc, yc = None, None

            if xc is not None and yc is not None:
                curr_sh = [(xc, yc)]
                cv2.circle(frame_proc, (xc, yc), 6, status_color, -1)
                cv2.rectangle(frame_proc, (x1, y1), (x2, y2), status_color, 2)
                cv2.putText(frame_proc, status_text, (xc - 10, yc - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2, cv2.LINE_AA)
            else:
                curr_sh = []

            for (sx, sy) in prev_shuttle:
                cv2.circle(frame_proc, (sx, sy), 3, (180, 180, 180), -1)
            prev_shuttle = curr_sh

            try:
                display_text = f"Shuttlecock: {status_text}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 1.0
                thickness = max(1, int(round(font_scale * 2)))
                (tw, th), baseline = cv2.getTextSize(display_text, font, font_scale, thickness)

                max_allowed_w = W - 2 * overlay_margin
                while (tw + 2 * text_padding) > max_allowed_w and font_scale > 0.4:
                    font_scale -= 0.1
                    thickness = max(1, int(round(font_scale * 2)))
                    (tw, th), baseline = cv2.getTextSize(display_text, font, font_scale, thickness)

                overlay_w = max(min_overlay_w, tw + 2 * text_padding)
                overlay_h = max(min_overlay_h, th + 2 * text_padding)

                x0 = W - int(overlay_w) - overlay_margin
                y0 = overlay_margin
                x1 = x0 + int(overlay_w)
                y1 = y0 + int(overlay_h)

                overlay = frame_proc.copy()
                cv2.rectangle(overlay, (x0, y0), (x1, y1), (255, 255, 255), -1)
                alpha = 0.95
                cv2.addWeighted(overlay, alpha, frame_proc, 1 - alpha, 0, frame_proc)
                cv2.rectangle(frame_proc, (x0, y0), (x1, y1), (30, 30, 30), 2, cv2.LINE_AA)

                text_x = x0 + (overlay_w - tw) // 2
                text_y = y0 + (overlay_h + th) // 2 - baseline

                cv2.putText(frame_proc, display_text, (int(text_x), int(text_y)),
                            font, font_scale, status_color, thickness, cv2.LINE_AA)
            except Exception:
                try:
                    cv2.putText(frame_proc, f"Shuttlecock: {status_text}", (W - 300, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2, cv2.LINE_AA)
                except Exception:
                    pass

            out.write(frame_proc)

            progress = (current_frame / float(total_frames)) * 100.0 if total_frames > 0 else 100.0
            with open(progress_file, "w") as f:
                f.write(f"{progress:.2f}")
            logger.info("[task:%s] processed %d/%d (%.2f%%)", task_id, current_frame, total_frames, progress)

        try:
            out.release()
        except Exception:
            pass
        try:
            cap.release()
        except Exception:
            pass

        logger.info("[task:%s] running ffmpeg to create streamable mp4 ...", task_id)
        ffmpeg_success = False
        temp_exists = os.path.exists(temp_output)
        if not temp_exists:
            logger.error("[task:%s] temp_output does not exist: %s", task_id, temp_output)
            with open(progress_file, "w") as f:
                f.write("-1.00")
            with open(log_file, "w") as lf:
                lf.write("Temp output file not created.\n")
            return

        try:
            proc = ffmpeg_reencode_to_streamable(temp_output, final_output)
            with open(log_file, "w", encoding="utf-8") as lf:
                lf.write(proc.stdout or "")
                lf.write("\n\nFFMPEG_ERR:\n")
                lf.write(proc.stderr or "")
            if proc.returncode == 0:
                ffmpeg_success = True
                if os.path.exists(temp_output):
                    os.remove(temp_output)
            else:
                logger.warning("[task:%s] primary ffmpeg failed, trying ultrafast fallback...", task_id)
                fallback_cmd = [
                    "ffmpeg", "-y", "-i", temp_output,
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
                    "-vf", "format=yuv420p",
                    "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    "-an", "-threads", "0",
                    final_output
                ]
                proc2 = subprocess.run(fallback_cmd, capture_output=True, text=True, timeout=300)
                with open(log_file, "a", encoding="utf-8") as lf:
                    lf.write("\n\nFALLBACK_ULTRAFAST_STDOUT:\n")
                    lf.write(proc2.stdout or "")
                    lf.write("\n\nFALLBACK_ULTRAFAST_STDERR:\n")
                    lf.write(proc2.stderr or "")
                if proc2.returncode == 0:
                    ffmpeg_success = True
                    if os.path.exists(temp_output):
                        os.remove(temp_output)
                else:
                    raise subprocess.SubprocessError("Both FFmpeg attempts failed")
        except (FileNotFoundError, subprocess.SubprocessError) as e:
            logger.error("[task:%s] FFmpeg failed: %s. Using raw OpenCV output as fallback.", task_id, e)
            with open(log_file, "a", encoding="utf-8") as lf:
                lf.write(f"FFMPEG ERROR: {e}\n")
                lf.write("Install FFmpeg for browser-compatible video encoding.\n")
                lf.write("Falling back to OpenCV MP4V codec, which may not play in all browsers.\n")
            if os.path.exists(temp_output):
                shutil.move(temp_output, final_output)

        if os.path.exists(final_output) and os.path.getsize(final_output) > 100:
            with open(progress_file, "w") as f:
                f.write("100.00")
            if not ffmpeg_success:
                with open(log_file, "a", encoding="utf-8") as lf:
                    lf.write("\nWARNING: Video may not play directly in browser due to encoding fallback. Use 'Open in new tab' or download.\n")
            logger.info("[task:%s] finished: %s (ffmpeg_success: %s)", task_id, final_output, ffmpeg_success)
        else:
            with open(progress_file, "w") as f:
                f.write("-1.00")
            logger.error("[task:%s] final missing or empty. See log: %s", task_id, log_file)

    except Exception as e:
        logger.exception("[task:%s] unexpected: %s", task_id, e)
        try:
            with open(progress_file, "w") as f:
                f.write("-1.00")
        except Exception:
            pass
        try:
            out.release()
        except Exception:
            pass
        try:
            cap.release()
        except Exception:
            pass

# ---------- Background Processing for Image ----------
def process_image_task(image_path: str, corners: List[List[int]], task_id: str):
    log_file = os.path.join(OUTPUT_DIR, f"log_{task_id}.txt")
    progress_file = os.path.join(OUTPUT_DIR, f"progress_{task_id}.txt")
    final_output = os.path.join(OUTPUT_DIR, f"output_{task_id}.jpg")

    try:
        model = load_model_once()
        if model is None:
            logger.error("[task:%s] model not available", task_id)
            with open(progress_file, "w") as f:
                f.write("-1.00")
            with open(log_file, "w") as lf:
                lf.write("Model load failed. Check server environment.\n")
            return

        if not os.path.exists(image_path):
            logger.error("[task:%s] input image missing: %s", task_id, image_path)
            with open(progress_file, "w") as f:
                f.write("-1.00")
            with open(log_file, "w") as lf:
                lf.write("Input image not found on server.\n")
            return

        frame = cv2.imread(image_path)
        if frame is None:
            logger.error("[task:%s] cv2 cannot open input image", task_id)
            with open(progress_file, "w") as f:
                f.write("-1.00")
            with open(log_file, "w") as lf:
                lf.write("cv2.imread failed to open input.\n")
            return

        H, W = frame.shape[:2]
        Hm = get_homography(corners) if corners else None

        if Hm is not None:
            try:
                draw_template_lines(frame, Hm)
            except Exception:
                logger.exception("[task:%s] draw_template_lines failed", task_id)

        # Deteksi dengan model
        try:
            res = model(frame, conf=0.10, classes=[0,1])
            shuttle_boxes = [b for b in res[0].boxes if int(b.cls[0]) == 0 and float(b.conf[0]) > 0.10]
            if shuttle_boxes:
                best_shuttle = max(shuttle_boxes, key=lambda b: float(b.conf[0]) if hasattr(b, 'conf') else 0.0)
                x1, y1, x2, y2 = map(int, best_shuttle.xyxy[0].tolist())
                xc, yc = int((x1 + x2) / 2), int((y1 + y2) / 2)
            else:
                xc, yc = None, None
        except Exception as e:
            logger.exception("[task:%s] model inference failed: %s", task_id, e)
            with open(progress_file, "w") as f:
                f.write("-1.00")
            with open(log_file, "w") as lf:
                lf.write(f"Model inference error: {e}\n")
            return

        status_text = "Tidak Terdeteksi"
        status_color = (180, 180, 180)

        if xc is not None and yc is not None:
            box = (x1, y1, x2, y2)
            status_text = "OUT"
            status_color = (0, 0, 255)
            if Hm is not None:
                pt = np.array([[[xc, yc]]], dtype="float32")
                try:
                    pt_warp = cv2.perspectiveTransform(pt, np.linalg.inv(Hm)).astype(int)[0, 0]
                    xt, yt = int(pt_warp[0]), int(pt_warp[1])
                    if 0 <= xt < TEMPLATE_W and 0 <= yt < TEMPLATE_H:
                        status_text = "IN"
                        status_color = (0, 255, 0)
                except Exception:
                    pass

            cv2.circle(frame, (xc, yc), 6, status_color, -1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), status_color, 2)
            cv2.putText(frame, status_text, (xc - 10, yc - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2, cv2.LINE_AA)

        # Tambahkan overlay
        try:
            display_text = f"Shuttlecock: {status_text}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.0
            thickness = max(1, int(round(font_scale * 2)))
            (tw, th), baseline = cv2.getTextSize(display_text, font, font_scale, thickness)

            min_overlay_w = 260
            min_overlay_h = 64
            overlay_margin = 24
            text_padding = 14

            max_allowed_w = W - 2 * overlay_margin
            while (tw + 2 * text_padding) > max_allowed_w and font_scale > 0.4:
                font_scale -= 0.1
                thickness = max(1, int(round(font_scale * 2)))
                (tw, th), baseline = cv2.getTextSize(display_text, font, font_scale, thickness)

            overlay_w = max(min_overlay_w, tw + 2 * text_padding)
            overlay_h = max(min_overlay_h, th + 2 * text_padding)

            x0 = W - int(overlay_w) - overlay_margin
            y0 = overlay_margin
            x1 = x0 + int(overlay_w)
            y1 = y0 + int(overlay_h)

            overlay = frame.copy()
            cv2.rectangle(overlay, (x0, y0), (x1, y1), (255, 255, 255), -1)
            alpha = 0.95
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
            cv2.rectangle(frame, (x0, y0), (x1, y1), (30, 30, 30), 2, cv2.LINE_AA)

            text_x = x0 + (overlay_w - tw) // 2
            text_y = y0 + (overlay_h + th) // 2 - baseline

            cv2.putText(frame, display_text, (int(text_x), int(text_y)),
                        font, font_scale, status_color, thickness, cv2.LINE_AA)
        except Exception:
            try:
                cv2.putText(frame, f"Shuttlecock: {status_text}", (W - 300, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2, cv2.LINE_AA)
            except Exception:
                pass

        # Simpan output
        cv2.imwrite(final_output, frame)

        with open(progress_file, "w") as f:
            f.write("100.00")
        logger.info("[task:%s] image processing finished: %s", task_id, final_output)

    except Exception as e:
        logger.exception("[task:%s] unexpected: %s", task_id, e)
        try:
            with open(progress_file, "w") as f:
                f.write("-1.00")
        except Exception:
            pass

# ----------------- API Endpoints -----------------
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    safe_name = os.path.basename(file.filename)
    ext = os.path.splitext(safe_name)[1].lower()
    if ext not in (".mp4", ".jpg"):
        raise HTTPException(status_code=400, detail="Only MP4 or JPG files allowed")
    unique_prefix = f"{int(time.time())}_{os.urandom(4).hex()}"
    save_name = f"{unique_prefix}_{safe_name}"
    save_path = os.path.join("uploads", save_name)
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    if ext == ".mp4":
        cap = cv2.VideoCapture(save_path)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            raise HTTPException(status_code=500, detail="Cannot read video")
    else:  # .jpg
        frame = cv2.imread(save_path)
        if frame is None:
            raise HTTPException(status_code=500, detail="Cannot read image")

    _, buf = cv2.imencode(".jpg", frame)
    img_io = io.BytesIO(buf)
    img_io.seek(0)
    return StreamingResponse(img_io, media_type="image/jpeg", headers={"X-Video-Path": save_path})

@app.post("/process")
async def process(background_tasks: BackgroundTasks, video_path: str = Form(...), points: str = Form(...)):
    try:
        points_list = [list(map(int, p.split(','))) for p in points.split('|')]
        if len(points_list) != 4:
            raise HTTPException(status_code=400, detail="Need exactly 4 points")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid points: {e}")

    if not os.path.exists(video_path):
        raise HTTPException(status_code=400, detail="video_path not found on server")

    ext = os.path.splitext(video_path)[1].lower()
    task_id = os.urandom(8).hex()
    progress_file = os.path.join(OUTPUT_DIR, f"progress_{task_id}.txt")
    with open(progress_file, "w") as f:
        f.write("0.00")

    if ext == ".mp4":
        background_tasks.add_task(process_video_task, video_path, points_list, task_id)
    elif ext == ".jpg":
        background_tasks.add_task(process_image_task, video_path, points_list, task_id)
    else:
        raise HTTPException(status_code=400, detail="Unsupported file type")

    return {"status": "processing", "task_id": task_id}

@app.get("/status/{task_id}")
async def status(task_id: str):
    final_name_mp4 = f"output_{task_id}.mp4"
    final_name_jpg = f"output_{task_id}.jpg"
    final_path_mp4 = os.path.join(OUTPUT_DIR, final_name_mp4)
    final_path_jpg = os.path.join(OUTPUT_DIR, final_name_jpg)
    progress_file = os.path.join(OUTPUT_DIR, f"progress_{task_id}.txt")
    log_file = os.path.join(OUTPUT_DIR, f"log_{task_id}.txt")

    if os.path.exists(final_path_mp4) and os.path.getsize(final_path_mp4) > 100:
        return {"status": "done", "output_url": f"/output/{final_name_mp4}", "task_id": task_id}
    elif os.path.exists(final_path_jpg) and os.path.getsize(final_path_jpg) > 100:
        return {"status": "done", "output_url": f"/output/{final_name_jpg}", "task_id": task_id}
    if os.path.exists(progress_file):
        try:
            with open(progress_file, "r") as f:
                v = float(f.read().strip())
            if v < 0:
                log_url = f"/static/outputs/log_{task_id}.txt" if os.path.exists(log_file) else None
                msg = "Processing failed on server."
                return {"status": "error", "message": msg, "log_url": log_url, "task_id": task_id}
            return {"status": "processing", "task_id": task_id}
        except Exception:
            return {"status": "processing", "task_id": task_id}
    return {"status": "processing", "task_id": task_id}

@app.get("/progress/{task_id}")
async def get_progress(task_id: str):
    progress_file = os.path.join(OUTPUT_DIR, f"progress_{task_id}.txt")
    if os.path.exists(progress_file):
        try:
            with open(progress_file, "r") as f:
                progress = float(f.read().strip())
            return {"progress": progress, "task_id": task_id}
        except Exception:
            return {"progress": 0.0, "task_id": task_id}
    return {"progress": 0.0, "task_id": task_id}

@app.get("/output/{filename}")
async def get_output(filename: str, request: Request):
    if not OUTPUT_FILENAME_RE.match(filename):
        raise HTTPException(status_code=404, detail="File not found")
    file_path = os.path.join(OUTPUT_DIR, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")

    ext = os.path.splitext(filename)[1].lower()
    if ext == ".jpg":
        return FileResponse(file_path, media_type="image/jpeg")
    elif ext == ".mp4":
        file_size = os.path.getsize(file_path)
        range_header = request.headers.get("range")
        if range_header:
            m = re.match(r"bytes=(\d+)-(\d*)", range_header)
            if m:
                start = int(m.group(1))
                end = m.group(2)
                end = int(end) if end else file_size - 1
                if end >= file_size:
                    end = file_size - 1
                if start >= file_size:
                    raise HTTPException(status_code=416, detail="Requested Range Not Satisfiable")
                length = end - start + 1
                with open(file_path, "rb") as f:
                    f.seek(start)
                    data = f.read(length)
                headers = {
                    "Content-Range": f"bytes {start}-{end}/{file_size}",
                    "Accept-Ranges": "bytes",
                    "Content-Length": str(length),
                    "Content-Disposition": "inline",
                    "Content-Type": "video/mp4",
                }
                return Response(content=data, status_code=206, headers=headers, media_type="video/mp4")
        headers = {
            "Accept-Ranges": "bytes",
            "Content-Disposition": "inline",
            "Content-Type": "video/mp4",
        }
        return FileResponse(file_path, media_type="video/mp4", headers=headers)
    else:
        raise HTTPException(status_code=404, detail="Unsupported file type")