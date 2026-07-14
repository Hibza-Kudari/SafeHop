"""
Quick check: is safehop_audio_model.h5 actually working?
Run this in the SAME folder where safehop_audio_model.h5 and
audio_classes.npy are saved (probably your hopdesign project folder).

Usage:
    python check_audio_model.py
"""

import os
import numpy as np

MODEL_PATH   = "safehop_audio_model.h5"
CLASSES_PATH = "audio_classes.npy"

print("=" * 50)
print("  SafeHop Audio Model — Health Check")
print("=" * 50)

# 1) Do the files even exist?
if not os.path.exists(MODEL_PATH):
    print(f"[FAIL] '{MODEL_PATH}' not found in current folder.")
    print("       -> train_audio_model.py probably did not finish,")
    print("          or you're running this from the wrong directory.")
    raise SystemExit(1)

if not os.path.exists(CLASSES_PATH):
    print(f"[FAIL] '{CLASSES_PATH}' not found.")
    print("       -> Training didn't reach the final np.save() line.")
    raise SystemExit(1)

print(f"[OK] Found {MODEL_PATH}  ({os.path.getsize(MODEL_PATH)/1e6:.1f} MB)")
print(f"[OK] Found {CLASSES_PATH}")

# 2) Does it load?
import tensorflow as tf
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("[OK] Model loaded successfully.")
except Exception as e:
    print(f"[FAIL] Model failed to load: {e}")
    raise SystemExit(1)

classes = np.load(CLASSES_PATH)
print(f"[OK] Classes: {classes}")
print(f"[OK] Input shape : {model.input_shape}")
print(f"[OK] Output shape: {model.output_shape}")

# 3) Does it actually produce a sane prediction on dummy input?
input_shape = model.input_shape[1:]  # drop batch dim
dummy = np.random.rand(1, *input_shape).astype("float32")
try:
    pred = model.predict(dummy, verbose=0)
    print(f"[OK] Dummy prediction ran. Output: {pred}")
    print(f"     Predicted class on random noise: {classes[np.argmax(pred)]}")
except Exception as e:
    print(f"[FAIL] Prediction failed: {e}")
    raise SystemExit(1)

print("\n[RESULT] Model file is structurally valid and runnable.")
print("Next: test it on a REAL recorded voice clip (not random noise)")
print("to confirm it gives sensible predictions, not just that it runs.")
