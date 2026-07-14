import cv2
import numpy as np
import winsound  # Windows beep (built-in, no install needed)
import threading
import time
from deepface import DeepFace

# ─────────────────────────────────────────────
# SETTINGS
# ─────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────
#  ACCURACY SETTINGS  (replace the old one)
# ─────────────────────────────────────────────────────────────
DETECTOR_BACKEND  = "opencv"
CONFIDENCE_THRESH = 50        # DeepFace minimum confidence
CONFIRM_FRAMES    = 4         # consecutive detections before alert
ANALYZE_EVERY_N   = 6
ALERT_COOLDOWN    = 30

# Only these three matter for SafeHop
DANGER_EMOTIONS   = ['fear', 'sad', 'disgust']

# Landmark stress thresholds (tuned for panic/distress)
BROW_RAISE_THRESH  = 0.28   # eyebrows raised = alarm/fear
BROW_FURROW_THRESH = 0.018  # brows pulled together = distress
MOUTH_OPEN_THRESH  = 0.06   # open mouth = panic/shock
EYE_WIDE_THRESH    = 0.027  # wide eyes = fear# analyze every N frames (performance)

# ─────────────────────────────────────────────
# STATE
# ─────────────────────────────────────────────
last_beep_time     = 0
current_emotion    = "Analyzing..."
current_confidence = 0
alert_active       = False
frame_count        = 0

def beep_alert():
    """Beep in a background thread so video doesn't freeze."""
    winsound.Beep(10, 5)
    winsound.Beep(1200, 400)   # double beep for urgency

def analyze_emotion(face_roi):
    """Run DeepFace on a cropped face region."""
    global current_emotion, current_confidence, alert_active, last_beep_time
    try:
        result = DeepFace.analyze(
            face_roi,
            actions=['emotion'],
            enforce_detection=False,
            silent=True
        )
        emotions   = result[0]['emotion']
        dominant   = result[0]['dominant_emotion']
        confidence = emotions[dominant]

        current_emotion    = dominant
        current_confidence = confidence

        # Trigger alert if distress emotion AND confidence is meaningful
        if dominant in DANGER_EMOTIONS and confidence > 40:
            alert_active = True
            now = time.time()
            if now - last_beep_time > ALERT_COOLDOWN:
                last_beep_time = now
                threading.Thread(target=beep_alert, daemon=True).start()
        else:
            alert_active = False

    except Exception:
        current_emotion    = "No face"
        current_confidence = 0
        alert_active       = False

# ─────────────────────────────────────────────
# EMOTION → DISPLAY SETTINGS
# ─────────────────────────────────────────────
EMOTION_CONFIG = {
    'fear':     {'label': 'FEAR / PANIC',    'color': (0, 0, 255),   'alert': True},
    'angry':    {'label': 'ANGER / DISTRESS','color': (0, 60, 255),  'alert': True},
    'disgust':  {'label': 'DISGUST',         'color': (0, 100, 200), 'alert': True},
    'sad':      {'label': 'SADNESS',         'color': (180, 80, 0),  'alert': True},
    'happy':    {'label': 'HAPPY',           'color': (0, 200, 80),  'alert': False},
    'surprise': {'label': 'SURPRISE',        'color': (255, 180, 0), 'alert': False},
    'neutral':  {'label': 'NEUTRAL',         'color': (160, 160, 160),'alert': False},
}

def get_config(emotion):
    return EMOTION_CONFIG.get(emotion.lower(),
           {'label': emotion.upper(), 'color': (200, 200, 200), 'alert': False})

# ─────────────────────────────────────────────
# DRAW OVERLAY HELPERS
# ─────────────────────────────────────────────
def draw_status_bar(frame, emotion, confidence, alerting):
    h, w = frame.shape[:2]
    cfg   = get_config(emotion)
    color = cfg['color']

    # Top status bar background
    cv2.rectangle(frame, (0, 0), (w, 55), (20, 20, 20), -1)

    # Emotion label
    label = cfg['label']
    cv2.putText(frame, f'Emotion: {label}', (12, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

    # Confidence bar
    bar_x, bar_y, bar_h = 12, 32, 14
    bar_w = int((w - 24) * min(confidence, 100) / 100)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + w - 24, bar_y + bar_h),
                  (60, 60, 60), -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                  color, -1)
    cv2.putText(frame, f'{confidence:.0f}%', (w - 52, bar_y + 11),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    # ALERT banner at bottom
    if alerting:
        pulse = int(time.time() * 3) % 2  # flashing effect
        banner_color = (0, 0, 200) if pulse else (0, 0, 140)
        cv2.rectangle(frame, (0, h - 40), (w, h), banner_color, -1)
        cv2.putText(frame, '  ⚠  DISTRESS DETECTED — ALERT TRIGGERED  ⚠',
                    (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2)

def draw_face_box(frame, x, y, w, h, emotion, confidence):
    cfg   = get_config(emotion)
    color = cfg['color']
    label = cfg['label']

    # Thick rectangle around face
    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

    # Corner accents (SafeHop style)
    ln = 18
    cv2.line(frame, (x, y),       (x+ln, y),       color, 3)
    cv2.line(frame, (x, y),       (x, y+ln),        color, 3)
    cv2.line(frame, (x+w, y),     (x+w-ln, y),      color, 3)
    cv2.line(frame, (x+w, y),     (x+w, y+ln),      color, 3)
    cv2.line(frame, (x, y+h),     (x+ln, y+h),      color, 3)
    cv2.line(frame, (x, y+h),     (x, y+h-ln),      color, 3)
    cv2.line(frame, (x+w, y+h),   (x+w-ln, y+h),    color, 3)
    cv2.line(frame, (x+w, y+h),   (x+w, y+h-ln),    color, 3)

    # Label box above face
    label_text = f'{label}  {confidence:.0f}%'
    (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    lx, ly = x, max(y - 28, 60)
    cv2.rectangle(frame, (lx, ly - 4), (lx + tw + 8, ly + th + 4), color, -1)
    cv2.putText(frame, label_text, (lx + 4, ly + th),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────
cap          = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

print("SafeHop Emotion Detection running.")
print("Press 's' to save screenshot  |  'q' to quit")
print("Danger emotions: FEAR, ANGRY, DISGUST, SAD → triggers beep alert\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
    )

    for (x, y, w, h) in faces:
        # Analyze emotion every N frames to keep video smooth
        if frame_count % ANALYZE_EVERY_N == 0:
            face_roi = frame[y:y+h, x:x+w]
            threading.Thread(
                target=analyze_emotion,
                args=(face_roi.copy(),),
                daemon=True
            ).start()

        draw_face_box(frame, x, y, w, h, current_emotion, current_confidence)

    draw_status_bar(frame, current_emotion, current_confidence, alert_active)

    # Face count
    cv2.putText(frame, f'Faces in frame: {len(faces)}', (12, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    cv2.imshow('SafeHop — Emotion Detection', frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):
        fname = f'emotion_result_{int(time.time())}.png'
        cv2.imwrite(fname, frame)
        print(f"Screenshot saved: {fname}")
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Session ended.")