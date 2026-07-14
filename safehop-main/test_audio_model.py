import numpy as np
import tensorflow as tf

model   = tf.keras.models.load_model('safehop_audio_model.h5')
classes = np.load('audio_classes.npy')

print("Model loaded successfully!")
print(f"Classes : {classes}")
print(f"Input shape : {model.input_shape}")
print(f"Output shape: {model.output_shape}")
model.summary()