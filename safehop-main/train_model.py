import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Conv2D, MaxPooling2D, Flatten,
                                     Dense, Dropout, BatchNormalization)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.optimizers import Adam

# ─────────────────────────────────────────
#  SETTINGS
# ─────────────────────────────────────────
DATASET_PATH = r"C:\Users\NIMRAH\OneDrive\Desktop\hopdesign\fer2013"
IMG_SIZE     = 48       # FER2013 images are 48x48
BATCH_SIZE   = 64
EPOCHS       = 50
# Only these 3 classes matter for SafeHop
TARGET_CLASSES = ['fear', 'disgust', 'panic']
# Note: FER2013 has no 'panic' folder — we treat 'fear' as panic too
# So we use: fear, disgust, and we create 'normal' as a combined class
# Actually for 3-class: fear, disgust, normal (neutral+happy+surprise merged)

# ─────────────────────────────────────────
#  DATA GENERATORS
# ─────────────────────────────────────────
# We will use only 3 classes from the dataset:
# fear, disgust → danger
# neutral       → normal (representative of safe state)

CLASSES = ['disgust', 'fear', 'neutral']   # 3 classes
NUM_CLASSES = len(CLASSES)

# Training data — with augmentation to improve accuracy
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.1
)

# Test data — no augmentation, only rescale
test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    os.path.join(DATASET_PATH, 'train'),
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode='grayscale',
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    classes=CLASSES,        # only load these 3 folders
    shuffle=True
)

test_generator = test_datagen.flow_from_directory(
    os.path.join(DATASET_PATH, 'test'),
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode='grayscale',
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    classes=CLASSES,
    shuffle=False
)

print(f"\nClass mapping: {train_generator.class_indices}")
print(f"Training samples : {train_generator.samples}")
print(f"Testing samples  : {test_generator.samples}\n")

# ─────────────────────────────────────────
#  CNN ARCHITECTURE
# ─────────────────────────────────────────
# Simple but effective architecture for 48x48 grayscale emotion images
model = Sequential([
    # Block 1
    Conv2D(32, (3,3), activation='relu', padding='same',
           input_shape=(IMG_SIZE, IMG_SIZE, 1)),
    BatchNormalization(),
    Conv2D(32, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D(2, 2),
    Dropout(0.25),

    # Block 2
    Conv2D(64, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    Conv2D(64, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D(2, 2),
    Dropout(0.25),

    # Block 3
    Conv2D(128, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    Conv2D(128, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D(2, 2),
    Dropout(0.25),

    # Classifier
    Flatten(),
    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.5),
    Dense(NUM_CLASSES, activation='softmax')   # 3 outputs
])

model.compile(
    optimizer=Adam(learning_rate=0.0005),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ─────────────────────────────────────────
#  CALLBACKS
# ─────────────────────────────────────────
checkpoint = ModelCheckpoint(
    'safehop_emotion_model.h5',
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

early_stop = EarlyStopping(
    monitor='val_accuracy',
    patience=10,            # stop if no improvement for 10 epochs
    restore_best_weights=True,
    verbose=1
)

# ─────────────────────────────────────────
#  TRAIN
# ─────────────────────────────────────────
print("Starting training...")
history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=test_generator,
    callbacks=[checkpoint, early_stop]
)

# ─────────────────────────────────────────
#  PLOT RESULTS
# ─────────────────────────────────────────
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'],     label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Model Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'],     label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Model Loss')
plt.legend()

plt.tight_layout()
plt.savefig('training_results.png')
plt.show()
print("\nTraining complete! Model saved as safehop_emotion_model.h5")
print("Training graph saved as training_results.png")