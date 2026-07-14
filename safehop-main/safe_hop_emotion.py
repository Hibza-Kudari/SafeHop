import cv2
import numpy as np
import winsound
import threading
import time
import smtplib
import os
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage
from tensorflow.keras.models import load_model

# ─────────────────────────────────────────────────────────────
#  LOAD MODEL
# ─────────────────────────────────────────────────────────────
EMOTION_MODEL = load_model('safehop_emotion_model.h5')
CLASS_NAMES   = ['disgust', 'fear', 'neutral']

# ─────────────────────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────────────────────
ADMIN_EMAIL     = "hibzakudari171@gmail.com"
PASSENGER_NAME  = "Passenger 1"
RIDE_ID         = "RIDE-2025-001"

# ─────────────────────────────────────────────────────────────
#  ACCURACY SETTINGS
# ─────────────────────────────────────────────────────────────
CONFIDENCE_THRESH  = 62
CONFIRM_FRAMES     = 2
ANALYZE_EVERY_N    = 6
ALERT_COOLDOWN     = 30
DANGER_EMOTIONS    = ['fear', 'disgust']
BROW_RAISE_THRESH  = 0.55
BROW_FURROW_THRESH = 0.05
MOUTH_OPEN_THRESH  = 0.35
EYE_WIDE_THRESH    = 0.35

# ─────────────────────────────────────────────────────────────
#  STATE
# ─────────────────────────────────────────────────────────────
current_emotion    = ""
current_confidence = 0.0
all_emotion_scores = {}
alert_active       = False
last_alert_time    = 0
consecutive_danger = 0
frame_count        = 0
analysis_lock      = threading.Lock()

# ─────────────────────────────────────────────────────────────
#  EMAIL
# ─────────────────────────────────────────────────────────────
def send_email_alert(emotion, confidence, screenshot_path):
    try:
        SAFEHOP_EMAIL   = "hibzakudari171@gmail.com"
        SAFEHOP_APPPASS = "kwxc wnkr ayio kmxy"

        msg            = MIMEMultipart()
        msg['From']    = f"SafeHop Safety System <{SAFEHOP_EMAIL}>"
        msg['To']      = ADMIN_EMAIL
        msg['Subject'] = f"SafeHop ALERT — Distress Detected [{RIDE_ID}]"

        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        body = f"""
SafeHop Passenger Safety Alert
================================

DISTRESS DETECTED

Ride ID       : {RIDE_ID}
Passenger     : {PASSENGER_NAME}
Timestamp     : {timestamp}
Emotion       : {emotion.upper()}
Confidence    : {confidence:.1f}%

This alert was automatically triggered by the SafeHop
anomaly detection system after detecting sustained
signs of distress in the passenger's facial expression.

Please check on the passenger immediately.

================================
SafeHop Intelligent Safety System
St Joseph Engineering College
        """
        msg.attach(MIMEText(body, 'plain'))

        if screenshot_path and os.path.exists(screenshot_path):
            with open(screenshot_path, 'rb') as f:
                img = MIMEImage(f.read(), name=os.path.basename(screenshot_path))
                msg.attach(img)

        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as server:
            server.login(SAFEHOP_EMAIL, SAFEHOP_APPPASS)
            server.sendmail(SAFEHOP_EMAIL, ADMIN_EMAIL, msg.as_string())

        print(f"[EMAIL SENT] Alert sent to {ADMIN_EMAIL} at {timestamp}")

    except Exception as e:
        print(f"[EMAIL ERROR] {e}")

# ─────────────────────────────────────────────────────────────
#  BEEP
# ─────────────────────────────────────────────────────────────
def beep_alert():
    for _ in range(3):
        winsound.Beep(1100, 400)
        time.sleep(0.1)

# ─────────────────────────────────────────────────────────────
#  OPENCV LANDMARK STRESS DETECTION
# ─────────────────────────────────────────────────────────────
eye_cascade   = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
mouth_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')

def compute_stress_landmarks(frame):
    signals = {
        'brow_raise': 0.0, 'brow_furrow': 0.0,
        'mouth_open': 0.0, 'eye_wide':    0.0,
        'valid': False
    }
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = frame.shape[:2]
        if h * w < 1:
            return signals

        eyes = eye_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(20, 20))
        if len(eyes) >= 2:
            avg_eye_h = np.mean([eh for (ex, ey, ew, eh) in eyes[:2]])
            avg_eye_w = np.mean([ew for (ex, ey, ew, eh) in eyes[:2]])
            signals['eye_wide']   = avg_eye_h / max(avg_eye_w, 1)
            avg_eye_y = np.mean([ey for (ex, ey, ew, eh) in eyes[:2]])
            signals['brow_raise'] = 1.0 - (avg_eye_y / max(h, 1))
            ex1 = eyes[0][0] + eyes[0][2] // 2
            ex2 = eyes[1][0] + eyes[1][2] // 2
            eye_spacing = abs(ex1 - ex2) / max(w, 1)
            signals['brow_furrow'] = max(0.0, 0.3 - eye_spacing)

        lower_half = gray[h // 2:, :]
        mouths = mouth_cascade.detectMultiScale(
            lower_half, scaleFactor=1.7, minNeighbors=20, minSize=(30, 15))
        if len(mouths) > 0:
            mx, my, mw, mh = max(mouths, key=lambda r: r[2] * r[3])
            signals['mouth_open'] = mh / max(mw, 1)

        signals['valid'] = True
    except Exception:
        pass
    return signals


def stress_score_from_landmarks(signals):
    if not signals['valid']:
        return 0.0
    score = 0.0
    if signals['eye_wide']    > EYE_WIDE_THRESH:
        score += 35 * min((signals['eye_wide']    - EYE_WIDE_THRESH)    / 0.25, 1.0)
    if signals['brow_raise']  > BROW_RAISE_THRESH:
        score += 25 * min((signals['brow_raise']  - BROW_RAISE_THRESH)  / 0.2,  1.0)
    if signals['mouth_open']  > MOUTH_OPEN_THRESH:
        score += 25 * min((signals['mouth_open']  - MOUTH_OPEN_THRESH)  / 0.3,  1.0)
    if signals['brow_furrow'] > BROW_FURROW_THRESH:
        score += 15 * min((signals['brow_furrow'] - BROW_FURROW_THRESH) / 0.1,  1.0)
    return min(score, 100.0)

# ─────────────────────────────────────────────────────────────
#  ANALYZE EMOTION
# ─────────────────────────────────────────────────────────────
def analyze_emotion(face_roi, frame_snapshot):
    global current_emotion, current_confidence, all_emotion_scores
    global alert_active, last_alert_time, consecutive_danger
    try:
        gray_face  = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        resized    = cv2.resize(gray_face, (48, 48))
        normalized = resized / 255.0
        input_img  = normalized.reshape(1, 48, 48, 1)

        predictions = EMOTION_MODEL.predict(input_img, verbose=0)[0]

        emotion_scores = {CLASS_NAMES[i]: float(predictions[i]) * 100
                          for i in range(len(CLASS_NAMES))}

        raw_dominant   = max(emotion_scores, key=emotion_scores.get)
        raw_confidence = emotion_scores[raw_dominant]

        with analysis_lock:
            current_emotion    = raw_dominant
            current_confidence = round(raw_confidence, 1)
            all_emotion_scores = emotion_scores

        if raw_dominant not in DANGER_EMOTIONS:
            consecutive_danger = max(0, consecutive_danger - 1)
            if consecutive_danger == 0:
                alert_active = False
            return

        if raw_confidence < CONFIDENCE_THRESH:
            consecutive_danger = max(0, consecutive_danger - 1)
            if consecutive_danger == 0:
                alert_active = False
            return

        signals        = compute_stress_landmarks(frame_snapshot)
        landmark_score = stress_score_from_landmarks(signals)
        fused_confidence = (0.60 * raw_confidence) + (0.40 * landmark_score)

        if fused_confidence < CONFIDENCE_THRESH:
            consecutive_danger = max(0, consecutive_danger - 1)
            if consecutive_danger == 0:
                alert_active = False
            return

        consecutive_danger += 1

        now = time.time()
        if (consecutive_danger >= CONFIRM_FRAMES and
                now - last_alert_time > ALERT_COOLDOWN):
            alert_active       = True
            last_alert_time    = now
            consecutive_danger = 0
            screenshot_path    = f"alert_{int(now)}.png"
            cv2.imwrite(screenshot_path, frame_snapshot)
            threading.Thread(target=beep_alert, daemon=True).start()
            threading.Thread(
                target=send_email_alert,
                args=(raw_dominant, fused_confidence, screenshot_path),
                daemon=True).start()

    except Exception as e:
        print(f"[ANALYSIS ERROR] {e}")

# ─────────────────────────────────────────────────────────────
#  EMOTION CONFIG + get_cfg
# ─────────────────────────────────────────────────────────────
EMOTION_CONFIG = {
    'fear':    {'label': 'FEAR / PANIC',   'color': (0,   0,   255)},
    'disgust': {'label': 'DISGUST',        'color': (0,   0,   180)},
    'neutral': {'label': 'NEUTRAL - SAFE', 'color': (0,   200, 0  )},
    'happy':   {'label': 'HAPPY',          'color': (0,   200, 80 )},
    'sad':     {'label': 'SADNESS',        'color': (180, 60,  0  )},
    'angry':   {'label': 'ANGER',          'color': (0,   80,  230)},
    'surprise':{'label': 'SURPRISE',       'color': (255, 180, 0  )},
}

def get_cfg(emotion):
    if emotion == "":
        return {'label': 'Analyzing...', 'color': (0, 200, 0)}
    return EMOTION_CONFIG.get(
        emotion.lower(),
        {'label': emotion.upper(), 'color': (0, 200, 0)}
    )

# ─────────────────────────────────────────────────────────────
#  DRAW HELPERS
# ─────────────────────────────────────────────────────────────
def draw_emotion_bar_chart(frame, scores, x, y, bar_max=120):
    if not scores:
        return
    emotions_order = ['neutral', 'disgust', 'fear']
    row_h = 18
    for i, emo in enumerate(emotions_order):
        score = scores.get(emo, 0)
        cfg   = get_cfg(emo)
        color = cfg['color']
        ry    = y + i * row_h
        cv2.rectangle(frame, (x, ry), (x + bar_max, ry + row_h - 3), (40, 40, 40), -1)
        filled = int(bar_max * min(score, 100) / 100)
        cv2.rectangle(frame, (x, ry), (x + filled, ry + row_h - 3), color, -1)
        cv2.putText(frame, f"{emo[:7]:<7} {score:4.0f}%",
                    (x + bar_max + 6, ry + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1)


def draw_face_box(frame, x, y, w, h):
    cfg   = get_cfg(current_emotion)
    color = cfg['color']
    label = cfg['label']

    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    ln = 20
    for px, py in [(x, y), (x + w, y), (x, y + h), (x + w, y + h)]:
        dx = ln if px == x else -ln
        dy = ln if py == y else -ln
        cv2.line(frame, (px, py), (px + dx, py), color, 3)
        cv2.line(frame, (px, py), (px, py + dy), color, 3)

    txt = f"{label}  {current_confidence:.0f}%"
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    lx = x
    ly = max(y - 30, 62)
    cv2.rectangle(frame, (lx, ly - 4), (lx + tw + 10, ly + th + 4), color, -1)
    cv2.putText(frame, txt, (lx + 5, ly + th),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    bar_filled = min(consecutive_danger, CONFIRM_FRAMES)
    cv2.putText(frame, f"Confirm: {bar_filled}/{CONFIRM_FRAMES}",
                (x, y + h + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)


def draw_status_bar(frame):
    h, w  = frame.shape[:2]
    cfg   = get_cfg(current_emotion)
    color = cfg['color']

    cv2.rectangle(frame, (0, 0), (w, 58), (20, 20, 20), -1)

    label_text = "SafeHop  |  Analyzing..." if current_emotion == "" \
                 else f"SafeHop  |  Emotion: {cfg['label']}"
    cv2.putText(frame, label_text,
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    bar_w = int((w - 24) * min(current_confidence, 100) / 100)
    cv2.rectangle(frame, (12, 30), (w - 12, 48), (55, 55, 55), -1)
    cv2.rectangle(frame, (12, 30), (12 + bar_w, 48), color, -1)
    cv2.putText(frame, f"{current_confidence:.0f}%",
                (w - 48, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    if alert_active:
        pulse = int(time.time() * 3) % 2
        cv2.rectangle(frame, (0, h - 42), (w, h),
                      (0, 0, 180) if pulse else (0, 0, 100), -1)
        cv2.putText(frame,
                    "  DISTRESS DETECTED  -  ADMIN NOTIFIED VIA EMAIL",
                    (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.58, (255, 255, 255), 2)

    cv2.putText(frame, "s=screenshot  q=quit",
                (10, h - 50), cv2.FONT_HERSHEY_SIMPLEX,
                0.4, (130, 130, 130), 1)

# ─────────────────────────────────────────────────────────────
#  MAIN LOOP
# ─────────────────────────────────────────────────────────────
cap          = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

print("=" * 55)
print("  SafeHop — Emotion Detection + Admin Alert System")
print("=" * 55)
print(f"  Danger emotions  : {DANGER_EMOTIONS}")
print(f"  Confidence thresh: {CONFIDENCE_THRESH}%")
print(f"  Confirm frames   : {CONFIRM_FRAMES} consecutive detections")
print(f"  Alert cooldown   : {ALERT_COOLDOWN}s")
print(f"  Admin email      : {ADMIN_EMAIL}")
print("=" * 55)
print("  Press 's' = screenshot  |  'q' = quit")
print()
print("  Model loaded. Starting detection...")
print()

frame_count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60))

    for (x, y, w, h) in faces:
        if frame_count % ANALYZE_EVERY_N == 0:
            face_roi = frame[y:y + h, x:x + w]
            threading.Thread(
                target=analyze_emotion,
                args=(face_roi.copy(), frame.copy()),
                daemon=True
            ).start()
        if current_emotion != "":
            draw_face_box(frame, x, y, w, h)

    draw_status_bar(frame)

    with analysis_lock:
        scores_copy = dict(all_emotion_scores)
    if scores_copy:
        draw_emotion_bar_chart(frame, scores_copy,
                               x=frame.shape[1] - 230, y=65)

    if len(faces) > 0:
        x, y, w, h = faces[0]
        face_roi   = frame[y:y + h, x:x + w]
        signals    = compute_stress_landmarks(face_roi)
        stress     = stress_score_from_landmarks(signals)
        s_color    = (0, 255, 0) if stress < 40 else \
                     (0, 165, 255) if stress < 65 else (0, 0, 255)
        cv2.putText(frame, f"Stress score: {stress:.0f}%",
                    (10, frame.shape[0] - 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, s_color, 1)

    cv2.imshow('SafeHop — Emotion + Alert', frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):
        fname = f"safehop_{int(time.time())}.png"
        cv2.imwrite(fname, frame)
        print(f"[SAVED] {fname}")
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Session ended.")
