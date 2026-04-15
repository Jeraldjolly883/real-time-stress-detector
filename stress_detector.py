import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time
from collections import deque
import math
import threading
from flask import Flask, Response, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Global variables for communication between OpenCV thread and Flask
output_frame = None
lock = threading.Lock()

latest_metrics = {
    "blinkRate": 0,
    "eyebrowRaise": 0.0,
    "lipTension": 0.0,
    "symmetry": 1.0,
    "headMovement": 0.0,
    "stressScore": 0,
    "status": "Relaxed"
}

def distance(p1, p2):
    return math.dist(p1, p2)

def ear(eye):
    """Calculate Eye Aspect Ratio (EAR)"""
    v1 = distance(eye[1], eye[5])
    v2 = distance(eye[2], eye[4])
    h = distance(eye[0], eye[3])
    return (v1 + v2) / (2.0 * h) if h > 0 else 0

def stress_detection_loop():
    global output_frame, latest_metrics
    
    # Track metrics over time
    blink_timestamps = deque()
    head_positions = deque(maxlen=30)
    stress_scores = deque(maxlen=60)

    EAR_THRESHOLD = 0.21         
    
    font = cv2.FONT_HERSHEY_SIMPLEX

    print("Loading MediaPipe Face Landmarker Tasks API...")
    base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(0)
    is_blinking = False

    with vision.FaceLandmarker.create_from_options(options) as detector:
        print("Camera loop started. Serving on API...")
        while cap.isOpened():
            success, image = cap.read()
            if not success:
                time.sleep(0.1)
                continue

            ih, iw, _ = image.shape
            
            # Format for MediaPipe
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
            
            # Detect landmarks
            detection_result = detector.detect(mp_image)
            
            metrics = {
                 "Blink Rate": 0,
                 "Eyebrow Raise": 0.0,
                 "Lip Tension": 0.0,
                 "Symmetry": 1.0,
                 "Head Movement": 0.0
            }
            
            if detection_result.face_landmarks:
                for face_landmarks in detection_result.face_landmarks:
                    get_pt = lambda idx: (int(face_landmarks[idx].x * iw), int(face_landmarks[idx].y * ih))
                    
                    # 1. Blink Rate
                    right_eye = [get_pt(i) for i in [33, 160, 158, 133, 153, 144]]
                    left_eye = [get_pt(i) for i in [362, 385, 387, 263, 373, 380]]
                    
                    ear_val = (ear(right_eye) + ear(left_eye)) / 2.0
                    current_time = time.time()
                    
                    if ear_val < EAR_THRESHOLD:
                        if not is_blinking:
                            is_blinking = True
                            blink_timestamps.append(current_time)
                    else:
                        is_blinking = False
                        
                    while blink_timestamps and current_time - blink_timestamps[0] > 60:
                        blink_timestamps.popleft()
                    metrics["Blink Rate"] = len(blink_timestamps)
                    
                    # 2. Eyebrow Raise
                    right_eye_eyebrow = distance(get_pt(468), get_pt(105)) 
                    left_eye_eyebrow = distance(get_pt(473), get_pt(334))  
                    face_height = distance(get_pt(10), get_pt(152))        
                    
                    eyebrow_ratio = (right_eye_eyebrow + left_eye_eyebrow) / (2.0 * face_height)
                    metrics["Eyebrow Raise"] = eyebrow_ratio
                    
                    # 3. Lip Tension
                    mouth_width = distance(get_pt(61), get_pt(291))   
                    mouth_height = distance(get_pt(0), get_pt(17))    
                    if mouth_height == 0: mouth_height = 0.001
                    mouth_aspect_ratio = mouth_width / mouth_height
                    metrics["Lip Tension"] = mouth_aspect_ratio
                    
                    # 4. Symmetry
                    dist_left = distance(get_pt(1), get_pt(263))
                    dist_right = distance(get_pt(1), get_pt(33))
                    symmetry_score = min(dist_left, dist_right) / max(dist_left, dist_right) if max(dist_left, dist_right) > 0 else 1.0
                    metrics["Symmetry"] = symmetry_score
                    
                    # 5. Head Nod / Movement
                    nose_pt = get_pt(1)
                    head_positions.append(nose_pt)
                    if len(head_positions) > 10:
                        xs = [p[0] for p in head_positions]
                        ys = [p[1] for p in head_positions]
                        movement = np.var(xs) + np.var(ys)
                    else:
                        movement = 0
                    metrics["Head Movement"] = movement
                    
                    # Draw critical points
                    for point in right_eye + left_eye + [get_pt(105), get_pt(334), get_pt(61), get_pt(291), get_pt(0), get_pt(17), get_pt(1)]:
                        cv2.circle(image, point, 2, (0, 255, 0), -1)

            # Score Logic
            score = 0
            if metrics["Blink Rate"] > 20:
                score += min((metrics["Blink Rate"] - 20) * 1.5, 25)
            if metrics["Eyebrow Raise"] > 0.16:
                score += 15
            if metrics["Lip Tension"] > 2.5:
                score += min((metrics["Lip Tension"] - 2.5) * 10, 25)
            if metrics["Symmetry"] < 0.90:
                score += (0.90 - metrics["Symmetry"]) * 100
            if metrics["Head Movement"] > 1000:
                score += 15
                
            stress_score = min(score, 100)
            stress_scores.append(stress_score)
            avg_stress = np.mean(stress_scores) if stress_scores else 0
            
            category = "Relaxed"
            if avg_stress > 60:
                category = "High Stress"
            elif avg_stress > 30:
                category = "Mild Stress"
                
            # Update global variables securely
            with lock:
                output_frame = image.copy()
                latest_metrics = {
                    "blinkRate": metrics["Blink Rate"],
                    "eyebrowRaise": round(metrics["Eyebrow Raise"], 3),
                    "lipTension": round(metrics["Lip Tension"], 2),
                    "symmetry": round(metrics["Symmetry"], 3),
                    "headMovement": round(metrics["Head Movement"], 1),
                    "stressScore": round(avg_stress, 1),
                    "status": category
                }

def generate_frames():
    global output_frame, lock
    while True:
        with lock:
            if output_frame is None:
                continue
            # Encode frame to JPEG
            (flag, encodedImage) = cv2.imencode(".jpg", output_frame)
            if not flag:
                continue

        # Yield output in multipart bytes format
        yield(b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + 
              bytearray(encodedImage) + b'\r\n')
        time.sleep(0.01)

@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/metrics")
def get_metrics():
    global latest_metrics
    with lock:
        return jsonify(latest_metrics)

if __name__ == '__main__':
    # Start Stress Detector thread
    t = threading.Thread(target=stress_detection_loop)
    t.daemon = True
    t.start()
    
    # Start Flask API
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
