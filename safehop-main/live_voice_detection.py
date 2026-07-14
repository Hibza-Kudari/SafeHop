"""
SafeHop — Live Voice Distress Detection
Continuously records short audio chunks from the mic, extracts the
SAME features used in training (trimmed log-mel spectrogram, normalized
with the saved global mean/std), and predicts calm / distress / panic.

Run this in the same folder as:
  safehop_audio_model.h5
  audio_classes.npy
  audio_norm_stats.npy

Press Ctrl+C to stop.
"""

import time
import numpy as np
import sounddevice as sd
import librosa
import tensorflow as tf

# ─────────────────────────────────────────────────────────────
#  CONFIG — MUST match train_audio_model.py exactly
# ─────────────────────────────────────────────────────────────
SAMPLE_RATE   = 22050
DURATION      = 3          # seconds per analysis window
N_MELS        = 128
HOP_LENGTH    = 512

MODEL_PATH    = "safehop_audio_model.h5"
CLASSES_PATH  = "audio_classes.npy"
NORM_PATH     = "audio_norm_stats.npy"

ANALYSIS_INTERVAL = 3.0    # seconds between predictions
PANIC_ALERT_THRESH    = 0.55   # confidence needed to flag panic
DISTRESS_ALERT_THRESH = 0.55   # confidence needed to flag distress
CONFIRM_COUNT = 2               # consecutive danger predictions before alert
ALERT_COOLDOWN = 15             # seconds between repeated alerts

# ─────────────────────────────────────────────────────────────
#  LOAD MODEL + STATS
# ─────────────────────────────────────────────────────────────
print("Loading audio model...")
model   = tf.keras.models.load_model(MODEL_PATH)
classes = np.load(CLASSES_PATH)                 # e.g. ['calm' 'distress' 'panic']
train_mean, train_std = np.load(NORM_PATH)
print(f"Classes: {classes}")
print(f"Norm stats — mean: {train_mean:.4f}, std: {train_std:.4f}")
print("Ready. Listening...\n")

# ─────────────────────────────────────────────────────────────
#  FEATURE EXTRACTION — identical pipeline to training
# ─────────────────────────────────────────────────────────────
def extract_log_mel_from_array(audio):
    audio, _ = librosa.effects.trim(audio, top_db=25)

    target_len = SAMPLE_RATE * DURATION
    if len(audio) < target_len:
        audio = np.pad(audio, (0, target_len - len(audio)))
    else:
        audio = audio[:target_len]

    mel = librosa.feature.melspectrogram(
        y=audio, sr=SAMPLE_RATE, n_mels=N_MELS, hop_length=HOP_LENGTH
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # Apply the SAME global normalization used during training
    mel_norm = (mel_db - train_mean) / train_std
    return mel_norm

def predict_emotion(audio):
    feat = extract_log_mel_from_array(audio)
    feat = feat[np.newaxis, ..., np.newaxis]   # add batch + channel dims
    probs = model.predict(feat, verbose=0)[0]
    idx   = np.argmax(probs)
    return classes[idx], probs[idx], dict(zip(classes, probs))

# ─────────────────────────────────────────────────────────────
#  MAIN LOOP — record fixed chunks, predict, repeat
# ─────────────────────────────────────────────────────────────
consecutive_danger = 0
last_alert_time = 0

try:
    while True:
        print(f"Recording {DURATION}s chunk...")
        audio = sd.rec(int(DURATION * SAMPLE_RATE),
                        samplerate=SAMPLE_RATE, channels=1, dtype='float32')
        sd.wait()
        audio = audio.flatten()

        # Skip near-silent chunks (avoids false "panic" on silence)
        if np.abs(audio).mean() < 0.001:
            print("  (too quiet — skipping)\n")
            continue

        label, confidence, all_probs = predict_emotion(audio)

        probs_str = "  ".join(f"{c}: {p*100:.1f}%" for c, p in all_probs.items())
        print(f"  -> {label.upper()}  ({confidence*100:.1f}%)   [{probs_str}]")

        is_danger = (
            (label == "panic"    and confidence >= PANIC_ALERT_THRESH) or
            (label == "distress" and confidence >= DISTRESS_ALERT_THRESH)
        )

        if is_danger:
            consecutive_danger += 1
        else:
            consecutive_danger = max(0, consecutive_danger - 1)

        now = time.time()
        if (consecutive_danger >= CONFIRM_COUNT and
                now - last_alert_time > ALERT_COOLDOWN):
            last_alert_time = now
            consecutive_danger = 0
            print(f"  *** VOICE ALERT — {label.upper()} detected with "
                  f"{confidence*100:.1f}% confidence ***\n")
            # TODO: hook this into your existing alert system —
            # e.g. call beep_alert() / send_email_alert() from
            # safe_hop_emotion.py, or write to a shared state file
            # that main.py reads to fuse with the face-emotion result.

        print()

except KeyboardInterrupt:
    print("\nStopped.")
