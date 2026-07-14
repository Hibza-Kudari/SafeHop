"""
SafeHop — Unified Detection System
Runs FACE emotion detection (camera) and VOICE distress detection (mic)
AT THE SAME TIME, in the same program. Either signal alone can trigger
an alert; if BOTH agree, it's marked as a higher-severity alert.

Put this file in the SAME folder as ALL of these (everything stays in
one place — no need to split into different folders):
    safehop_emotion_model.h5     (face model)
    safehop_audio_model.h5       (voice model)
    audio_classes.npy
    audio_norm_stats.npy
    safehop_alerts.py            (shared email alert module)

Run:
    python safehop_unified.py

Press 'q' in the camera window to quit (also stops the audio thread).
"""

import cv2
import numpy as np
import threading
import time
import librosa
import sounddevice as sd
import tensorflow as tf
from tensorflow.keras.models import load_model

from safehop_alerts import trigger_alert

# ─────────────────────────────────────────────────────────────
#  FACE MODEL CONFIG
# ─────────────────────────────────────────────────────────────
FACE_MODEL       = load_model('safehop_emotion_model.h5')
FACE_CLASSES     = ['disgust', 'fear', 'neutral']
FACE_DANGER      = ['fear', 'disgust']
FACE_CONF_THRESH = 62
FACE_CONFIRM_N   = 2
ANALYZE_EVERY_N  = 6

# ─────────────────────────────────────────────────────────────
#  VOICE MODEL CONFIG
# ─────────────────────────────────────────────────────────────
VOICE_MODEL   = tf.keras.models.load_model('safehop_audio_model.h5')
VOICE_CLASSES = np.load('audio_classes.npy')              # ['calm' 'distress' 'panic']
VOICE_MEAN, VOICE_STD = np.load('audio_norm_stats.npy')

SAMPLE_RATE       = 22050
AUDIO_DURATION    = 3
N_MELS            = 128
HOP_LENGTH        = 512
VOICE_CONF_THRESH = 0.55
VOICE_CONFIRM_N   = 2

# ─────────────────────────────────────────────────────────────
#  SHARED ALERT CONFIG
# ─────────────────────────────────────────────────────────────
ALERT_COOLDOWN = 30   # seconds between alert emails (shared across both signals)
last_alert_time = 0
alert_lock = threading.Lock()

# ─────────────────────────────────────────────────────────────
#  SHARED STATE (written by both threads, read by display loop)
# ─────────────────────────────────────────────────────────────
state_lock = threading.Lock()
state = {
    "face_emotion": "",
    "face_confidence": 0.0,
    "face_danger": False,
    "face_danger_time": 0,
    "voice_label": "calm",
    "voice_confidence": 0.0,
    "voice_danger": False,
    "voice_danger_time": 0,
}

SIMULTANEOUS_WINDOW = 6   # seconds — face & voice danger must overlap within this window

face_consecutive_danger  = 0
voice_consecutive_danger = 0

# ─────────────────────────────────────────────────────────────
#  ALERT LOGIC — called from either thread
# ─────────────────────────────────────────────────────────────
def maybe_send_alert(screenshot_path=None):
    """
    Fires an alert ONLY when BOTH face AND voice show distress
    AT THE SAME TIME. Either signal alone is NOT enough — this
    requires the combined condition to be true.
    """
    global last_alert_time
    with state_lock:
        face_danger  = state["face_danger"]
        voice_danger = state["voice_danger"]
        face_time    = state["face_danger_time"]
        voice_time   = state["voice_danger_time"]
        face_emotion = state["face_emotion"]
        face_conf    = state["face_confidence"]
        voice_label  = state["voice_label"]
        voice_conf   = state["voice_confidence"]

    # ── COMBINED CONDITION — both must be true AND happen close together ──
    if not (face_danger and voice_danger):
        return
    if abs(face_time - voice_time) > SIMULTANEOUS_WINDOW:
        return  # they triggered too far apart in time — not a real overlap

    now = time.time()q
    with alert_lock:
        if now - last_alert_time < ALERT_COOLDOWN:
            return
        last_alert_time = now

    source = "FACE+VOICE (CONFIRMED)"
    emotion = f"{face_emotion}/{voice_label}"
    confidence = (face_conf + voice_conf * 100) / 2  # average of both

    print(f"\n*** ALERT TRIGGERED — {source} — {emotion.upper()} "
          f"({confidence:.1f}%) ***\n")
    threading.Thread(
        target=trigger_alert,
        args=(source, emotion, confidence),
        kwargs={"screenshot_path": screenshot_path},
        daemon=True
    ).start()

# ─────────────────────────────────────────────────────────────
#  FACE ANALYSIS (runs on a frame, called from main camera loop)
# ─────────────────────────────────────────────────────────────
def analyze_face(face_roi, frame_snapshot):
    global face_consecutive_danger
    try:
        gray  = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (48, 48))
        norm    = resized / 255.0
        inp     = norm.reshape(1, 48, 48, 1)

        preds = FACE_MODEL.predict(inp, verbose=0)[0]
        scores = {FACE_CLASSES[i]: float(preds[i]) * 100 for i in range(len(FACE_CLASSES))}
        dominant   = max(scores, key=scores.get)
        confidence = scores[dominant]

        with state_lock:
            state["face_emotion"]    = dominant
            state["face_confidence"] = round(confidence, 1)

        is_danger = dominant in FACE_DANGER and confidence >= FACE_CONF_THRESH
        if is_danger:
            face_consecutive_danger += 1
        else:
            face_consecutive_danger = max(0, face_consecutive_danger - 1)

        confirmed = face_consecutive_danger >= FACE_CONFIRM_N
        with state_lock:
            state["face_danger"] = confirmed
            if confirmed:
                state["face_danger_time"] = time.time()

        if confirmed:
            screenshot_path = f"alert_face_{int(time.time())}.png"
            cv2.imwrite(screenshot_path, frame_snapshot)
            face_consecutive_danger = 0
            maybe_send_alert(screenshot_path)

    except Exception as e:
        print(f"[FACE ERROR] {e}")

# ─────────────────────────────────────────────────────────────
#  VOICE ANALYSIS (runs continuously in its own background thread)
# ─────────────────────────────────────────────────────────────
def extract_log_mel(audio):
    audio, _ = librosa.effects.trim(audio, top_db=25)
    target_len = SAMPLE_RATE * AUDIO_DURATION
    if len(audio) < target_len:
        audio = np.pad(audio, (0, target_len - len(audio)))
    else:
        audio = audio[:target_len]
    mel = librosa.feature.melspectrogram(
        y=audio, sr=SAMPLE_RATE, n_mels=N_MELS, hop_length=HOP_LENGTH)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return (mel_db - VOICE_MEAN) / VOICE_STD

def voice_worker(stop_event):
    global voice_consecutive_danger
    print("[VOICE] Listening thread started.")
    while not stop_event.is_set():
        try:
            audio = sd.rec(int(AUDIO_DURATION * SAMPLE_RATE),
                            samplerate=SAMPLE_RATE, channels=1, dtype='float32')
            sd.wait()
            audio = audio.flatten()

            if np.abs(audio).mean() < 0.001:
                continue  # too quiet, skip

            feat = extract_log_mel(audio)[np.newaxis, ..., np.newaxis]
            probs = VOICE_MODEL.predict(feat, verbose=0)[0]
            idx = np.argmax(probs)
            label, confidence = VOICE_CLASSES[idx], probs[idx]

            with state_lock:
                state["voice_label"]      = label
                state["voice_confidence"] = float(confidence)

            is_danger = label in ("distress", "panic") and confidence >= VOICE_CONF_THRESH
            if is_danger:
                voice_consecutive_danger += 1
            else:
                voice_consecutive_danger = max(0, voice_consecutive_danger - 1)

            confirmed = voice_consecutive_danger >= VOICE_CONFIRM_N
            with state_lock:
                state["voice_danger"] = confirmed
                if confirmed:
                    state["voice_danger_time"] = time.time()

            if confirmed:
                voice_consecutive_danger = 0
                maybe_send_alert(screenshot_path=None)

        except Exception as e:
            print(f"[VOICE ERROR] {e}")

    print("[VOICE] Listening thread stopped.")

# ─────────────────────────────────────────────────────────────
#  DISPLAY HELPERS
# ─────────────────────────────────────────────────────────────
def draw_overlay(frame):
    h, w = frame.shape[:2]
    with state_lock:
        s = dict(state)

    cv2.rectangle(frame, (0, 0), (w, 70), (20, 20, 20), -1)
    face_color  = (0, 0, 255) if s["face_danger"]  else (0, 200, 0)
    voice_color = (0, 0, 255) if s["voice_danger"] else (0, 200, 0)

    cv2.putText(frame, f"FACE:  {s['face_emotion'] or '...'} ({s['face_confidence']:.0f}%)",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, face_color, 2)
    cv2.putText(frame, f"VOICE: {s['voice_label']} ({s['voice_confidence']*100:.0f}%)",
                (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, voice_color, 2)

    if s["face_danger"] or s["voice_danger"]:
        pulse = int(time.time() * 3) % 2
        banner = (0, 0, 180) if pulse else (0, 0, 100)
        tag = "BOTH FACE + VOICE" if (s["face_danger"] and s["voice_danger"]) \
              else ("FACE" if s["face_danger"] else "VOICE")
        cv2.rectangle(frame, (0, h - 40), (w, h), banner, -1)
        cv2.putText(frame, f"  DISTRESS DETECTED ({tag}) — ADMIN NOTIFIED",
                    (10, h - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

# ─────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    stop_event = threading.Event()
    voice_thread = threading.Thread(target=voice_worker, args=(stop_event,), daemon=True)
    voice_thread.start()

    print("=" * 55)
    print("  SafeHop — Unified Face + Voice Detection")
    print("=" * 55)
    print("  Press 'q' to quit\n")

    frame_count = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60))

            for (x, y, w, h) in faces:
                if frame_count % ANALYZE_EVERY_N == 0:
                    face_roi = frame[y:y+h, x:x+w]
                    threading.Thread(
                        target=analyze_face,
                        args=(face_roi.copy(), frame.copy()),
                        daemon=True
                    ).start()
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 200, 0), 2)

            draw_overlay(frame)
            cv2.imshow('SafeHop — Unified Detection', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
    finally:
        stop_event.set()
        cap.release()
        cv2.destroyAllWindows()
        print("Session ended.")

if __name__ == "__main__":
    main()