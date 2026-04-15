import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time
from collections import deque
import math

def distance(p1, p2):
    return math.dist(p1, p2)

def ear(eye):
    """Calculate Eye Aspect Ratio (EAR)"""
    v1 = distance(eye[1], eye[5])
    v2 = distance(eye[2], eye[4])
    h = distance(eye[0], eye[3])
    return (v1 + v2) / (2.0 * h) if h > 0 else 0

# Track metrics over time
blink_timestamps = deque()
head_positions = deque(maxlen=30)
stress_scores = deque(maxlen=60)

# Detection Thresholds & Constants
EAR_THRESHOLD = 0.21         # Threshold for blink detection
STRESS_BLINK_RATE = 25       # High blink rate per min = stress

# OpenCV Font
font = cv2.FONT_HERSHEY_SIMPLEX

print("Starting the Real-Time Stress Detector...")
print("Press 'Esc' to exit.")

# Setup MediaPipe Face Landmarker Tasks API
base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# Initialize Webcam
cap = cv2.VideoCapture(0)
is_blinking = False

with vision.FaceLandmarker.create_from_options(options) as detector:
    while cap.isOpened():
        success, image = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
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
                # Helper function to get coordinates
                get_pt = lambda idx: (int(face_landmarks[idx].x * iw), int(face_landmarks[idx].y * ih))
                
                # ===============================
                # 1. Blink Rate (Blinks per Minute)
                # ===============================
                # Right Eye: 33, 160, 158, 133, 153, 144
                right_eye = [get_pt(i) for i in [33, 160, 158, 133, 153, 144]]
                # Left Eye: 362, 385, 387, 263, 373, 380
                left_eye = [get_pt(i) for i in [362, 385, 387, 263, 373, 380]]
                
                ear_val = (ear(right_eye) + ear(left_eye)) / 2.0
                current_time = time.time()
                
                if ear_val < EAR_THRESHOLD:
                    if not is_blinking:
                        is_blinking = True
                        blink_timestamps.append(current_time)
                else:
                    is_blinking = False
                    
                # Clean up blinks older than 60 seconds
                while blink_timestamps and current_time - blink_timestamps[0] > 60:
                    blink_timestamps.popleft()
                metrics["Blink Rate"] = len(blink_timestamps)
                
                # ===============================
                # 2. Eyebrow Raise
                # ===============================
                # Center of eyes to top of eyebrows
                right_eye_eyebrow = distance(get_pt(468), get_pt(105)) # 468=iris, 105=eyebrow top
                left_eye_eyebrow = distance(get_pt(473), get_pt(334))  # 473=iris, 334=eyebrow top
                face_height = distance(get_pt(10), get_pt(152))        # 10=top head, 152=chin
                
                eyebrow_ratio = (right_eye_eyebrow + left_eye_eyebrow) / (2.0 * face_height)
                metrics["Eyebrow Raise"] = eyebrow_ratio
                
                # ===============================
                # 3. Lip Tension
                # ===============================
                # Mouth width to height ratio
                mouth_width = distance(get_pt(61), get_pt(291))   # Left to right corner
                mouth_height = distance(get_pt(0), get_pt(17))    # Top lip to bottom lip
                if mouth_height == 0: mouth_height = 0.001
                mouth_aspect_ratio = mouth_width / mouth_height
                metrics["Lip Tension"] = mouth_aspect_ratio
                
                # ===============================
                # 4. Symmetry
                # ===============================
                # Nose to left and right eyes
                dist_left = distance(get_pt(1), get_pt(263))
                dist_right = distance(get_pt(1), get_pt(33))
                symmetry_score = min(dist_left, dist_right) / max(dist_left, dist_right) if max(dist_left, dist_right) > 0 else 1.0
                metrics["Symmetry"] = symmetry_score
                
                # ===============================
                # 5. Head Nod / Movement
                # ===============================
                nose_pt = get_pt(1)
                head_positions.append(nose_pt)
                if len(head_positions) > 10:
                    # Variance gives an idea of movement/shaking/nodding
                    xs = [p[0] for p in head_positions]
                    ys = [p[1] for p in head_positions]
                    movement = np.var(xs) + np.var(ys)
                else:
                    movement = 0
                metrics["Head Movement"] = movement
                
                # Draw critical points
                for point in right_eye + left_eye + [get_pt(105), get_pt(334), get_pt(61), get_pt(291), get_pt(0), get_pt(17), get_pt(1)]:
                    cv2.circle(image, point, 2, (0, 255, 0), -1)

        # ==========================================
        # Calculate Mild Stress Score (Table Config)
        # ==========================================
        score = 0
        
        # 1. Blink Rate (+ stress if > 20/min)
        if metrics["Blink Rate"] > 20:
            score += min((metrics["Blink Rate"] - 20) * 1.5, 25)
            
        # 2. Eyebrow raise (+ stress if permanently raised or furrowed, ratio > 0.16)
        if metrics["Eyebrow Raise"] > 0.16:
            score += 15
            
        # 3. Lip Tension (+ stress if tight pressed lips, MAR > 3.0)
        if metrics["Lip Tension"] > 2.5:
            score += min((metrics["Lip Tension"] - 2.5) * 10, 25)
            
        # 4. Asymmetry (+ stress if < 0.9)
        if metrics["Symmetry"] < 0.90:
            score += (0.90 - metrics["Symmetry"]) * 100
            
        # 5. Head Movement (nodding constantly or shivering)
        if metrics["Head Movement"] > 1000:
            score += 15
            
        # Add to history and get smoothed score
        stress_score = min(score, 100)
        stress_scores.append(stress_score)
        
        avg_stress = np.mean(stress_scores) if stress_scores else 0
        
        # ====================
        # Rendering
        # ====================
        # Dynamic color (Green -> Yellow -> Red)
        if avg_stress > 60:
            stress_col = (0, 0, 255)       # Red
            category = "High Stress"
        elif avg_stress > 30:
            stress_col = (0, 200, 255)     # Yellow
            category = "Mild Stress"
        else:
            stress_col = (0, 255, 0)       # Green
            category = "Relaxed"

        cv2.putText(image, f"Stress Level: {avg_stress:.1f}%", (20, 40), font, 1.2, stress_col, 3)
        cv2.putText(image, f"Status: {category}", (20, 80), font, 1.0, stress_col, 2)
        
        # Table of Metrics
        y_offset = 130
        metrics_display = [
            f"Blink Rate / min : {metrics['Blink Rate']}",
            f"Eyebrow Raise    : {metrics['Eyebrow Raise']:.3f}",
            f"Lip Tension      : {metrics['Lip Tension']:.2f}",
            f"Symmetry         : {metrics['Symmetry']:.3f}",
            f"Head Movement    : {metrics['Head Movement']:.1f}"
        ]
        
        # Draw background rect
        cv2.rectangle(image, (15, y_offset-25), (350, y_offset+160), (0,0,0), -1)
        
        for text in metrics_display:
            cv2.putText(image, text, (25, y_offset), font, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            y_offset += 30

        cv2.imshow('Real-Time Facial Landmark Stress Detector', image)
        
        # Press ESC to exit
        if cv2.waitKey(5) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()
