import os
import numpy as np
import librosa
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Conv2D, MaxPooling2D, Flatten,
                                     Dense, Dropout, BatchNormalization,
                                     GlobalAveragePooling2D)
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.utils import to_categorical
import seaborn as sns

# ─────────────────────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────────────────────
DATASET_PATH  = r"C:\Users\NIMRAH\OneDrive\Desktop\hopdesign\RAVDESS"
MODEL_SAVE    = "safehop_audio_model.h5"
NORM_STATS_SAVE = "audio_norm_stats.npy"   # NEW: global normalization stats
SAMPLE_RATE   = 22050
DURATION      = 3        # seconds per clip
N_MELS        = 128      # mel spectrogram bands
HOP_LENGTH    = 512
BATCH_SIZE    = 32
EPOCHS        = 50

# ─────────────────────────────────────────────────────────────
#  RAVDESS EMOTION → SAFEHOP CLASS MAPPING
# ─────────────────────────────────────────────────────────────
EMOTION_MAP = {
    '01': 'calm',      # neutral   → calm
    '02': 'calm',      # calm      → calm
    '03': 'calm',      # happy     → calm
    '04': 'distress',  # sad       → distress
    '05': 'distress',  # angry     → distress
    '06': 'panic',     # fearful   → panic
    '07': 'distress',  # disgust   → distress
    '08': 'panic',     # surprised → panic
}

CLASSES = ['calm', 'distress', 'panic']

# ─────────────────────────────────────────────────────────────
#  FEATURE EXTRACTION  (FIXED)
# ─────────────────────────────────────────────────────────────
def extract_log_mel(file_path):
    """
    Extract a log-mel spectrogram WITHOUT per-sample normalization.
    Per-sample min-max normalization was the bug — padded silence created
    extreme outlier values that swallowed all real variation. We now:
      1) trim leading/trailing silence first
      2) pad/truncate AFTER trimming
      3) return raw log-mel (dB) values — normalization happens globally,
         after the whole dataset is loaded, using train-set mean/std.
    """
    try:
        audio, sr = librosa.load(file_path, sr=SAMPLE_RATE)

        # Trim silence at start/end (this removes the extreme padding artifact)
        audio, _ = librosa.effects.trim(audio, top_db=25)

        target_len = SAMPLE_RATE * DURATION
        if len(audio) < target_len:
            audio = np.pad(audio, (0, target_len - len(audio)))
        else:
            audio = audio[:target_len]

        mel = librosa.feature.melspectrogram(
            y=audio, sr=sr, n_mels=N_MELS, hop_length=HOP_LENGTH
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)
        return mel_db  # NOTE: no per-sample normalization here anymore

    except Exception as e:
        print(f"[ERROR] {file_path}: {e}")
        return None

# ─────────────────────────────────────────────────────────────
#  LOAD DATASET
# ─────────────────────────────────────────────────────────────
def load_ravdess(dataset_path):
    features = []
    labels   = []
    skipped  = 0

    print("Loading RAVDESS dataset...")
    print(f"Path: {dataset_path}\n")

    for actor_folder in sorted(os.listdir(dataset_path)):
        actor_path = os.path.join(dataset_path, actor_folder)
        if not os.path.isdir(actor_path):
            continue

        for filename in os.listdir(actor_path):
            if not filename.endswith('.wav'):
                continue

            parts = filename.replace('.wav', '').split('-')
            if len(parts) < 3:
                skipped += 1
                continue

            emotion_code = parts[2]
            if emotion_code not in EMOTION_MAP:
                skipped += 1
                continue

            label = EMOTION_MAP[emotion_code]
            file_path = os.path.join(actor_path, filename)

            feat = extract_log_mel(file_path)
            if feat is not None:
                features.append(feat)
                labels.append(label)

    print(f"Loaded  : {len(features)} samples")
    print(f"Skipped : {skipped} files")

    for cls in CLASSES:
        count = labels.count(cls)
        print(f"  {cls:<10}: {count} samples")

    return np.array(features), np.array(labels)

# ─────────────────────────────────────────────────────────────
#  PREPARE DATA
# ─────────────────────────────────────────────────────────────
X, y_raw = load_ravdess(DATASET_PATH)

le = LabelEncoder()
le.fit(CLASSES)
y_encoded = le.transform(y_raw)
y_cat     = to_categorical(y_encoded, num_classes=len(CLASSES))

# Train/test split FIRST — so we only compute normalization stats from
# the training set, never leaking test-set info into normalization.
X_train, X_test, y_train, y_test = train_test_split(
    X, y_cat, test_size=0.2, random_state=42, stratify=y_raw
)

# ── GLOBAL NORMALIZATION (the actual fix) ─────────────────────
# Compute mean/std across the ENTIRE training set, not per sample.
# This preserves real relative differences between calm/distress/panic
# instead of one outlier-laden clip distorting its own scale.
train_mean = X_train.mean()
train_std  = X_train.std() + 1e-8

X_train = (X_train - train_mean) / train_std
X_test  = (X_test  - train_mean) / train_std

# Save these stats — the live inference script MUST use the exact same
# mean/std, or predictions will be meaningless.
np.save(NORM_STATS_SAVE, np.array([train_mean, train_std]))
print(f"\nSaved normalization stats to {NORM_STATS_SAVE}")
print(f"  train_mean = {train_mean:.4f}, train_std = {train_std:.4f}")

# Add channel dimension for CNN
X_train = X_train[..., np.newaxis]
X_test  = X_test[..., np.newaxis]

print(f"\nFeature shape : {X_train.shape[1:]}")
print(f"Training set  : {X_train.shape[0]} samples")
print(f"Test set      : {X_test.shape[0]} samples\n")

# ─────────────────────────────────────────────────────────────
#  CNN MODEL
# ─────────────────────────────────────────────────────────────
input_shape = X_train.shape[1:]

model = Sequential([
    Conv2D(32, (3,3), activation='relu', padding='same',
           input_shape=input_shape),
    BatchNormalization(),
    Conv2D(32, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D((2,2)),
    Dropout(0.25),

    Conv2D(64, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    Conv2D(64, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D((2,2)),
    Dropout(0.25),

    Conv2D(128, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D((2,2)),
    Dropout(0.25),

    GlobalAveragePooling2D(),

    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.4),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(len(CLASSES), activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ─────────────────────────────────────────────────────────────
#  CALLBACKS
# ─────────────────────────────────────────────────────────────
checkpoint = ModelCheckpoint(
    MODEL_SAVE,
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

early_stop = EarlyStopping(
    monitor='val_accuracy',
    patience=15,             # a bit more patience now that signal is real
    restore_best_weights=True,
    verbose=1
)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    verbose=1,
    min_lr=1e-6
)

# ─────────────────────────────────────────────────────────────
#  TRAIN
# ─────────────────────────────────────────────────────────────
print("\nStarting training...")
print(f"Classes: {CLASSES}")
print(f"Epochs : {EPOCHS}")
print(f"Batch  : {BATCH_SIZE}\n")

history = model.fit(
    X_train, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_test, y_test),
    callbacks=[checkpoint, early_stop, reduce_lr]
)

# ─────────────────────────────────────────────────────────────
#  EVALUATE
# ─────────────────────────────────────────────────────────────
print("\nEvaluating on test set...")
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Test accuracy : {acc*100:.2f}%")
print(f"Test loss     : {loss:.4f}")

y_pred     = model.predict(X_test)
y_pred_cls = le.inverse_transform(np.argmax(y_pred, axis=1))
y_true_cls = le.inverse_transform(np.argmax(y_test, axis=1))

print("\nClassification Report:")
print(classification_report(y_true_cls, y_pred_cls,
                             target_names=CLASSES, zero_division=0))

# ─────────────────────────────────────────────────────────────
#  PLOT RESULTS
# ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 4))

axes[0].plot(history.history['accuracy'],     label='Train')
axes[0].plot(history.history['val_accuracy'], label='Validation')
axes[0].set_title('Model Accuracy')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()

axes[1].plot(history.history['loss'],     label='Train')
axes[1].plot(history.history['val_loss'], label='Validation')
axes[1].set_title('Model Loss')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()

cm = confusion_matrix(y_true_cls, y_pred_cls, labels=CLASSES)
sns.heatmap(cm, annot=True, fmt='d', ax=axes[2],
            xticklabels=CLASSES, yticklabels=CLASSES,
            cmap='Blues')
axes[2].set_title('Confusion Matrix')
axes[2].set_ylabel('True')
axes[2].set_xlabel('Predicted')

plt.tight_layout()
plt.savefig('audio_training_results.png')
plt.show()

print(f"\nTraining complete!")
print(f"Model saved        : {MODEL_SAVE}")
print(f"Norm stats saved   : {NORM_STATS_SAVE}")
print(f"Results saved      : audio_training_results.png")

np.save('audio_classes.npy', le.classes_)
print(f"Classes saved      : audio_classes.npy")
print(f"Class order        : {le.classes_}")
