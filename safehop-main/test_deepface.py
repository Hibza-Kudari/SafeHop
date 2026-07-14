import cv2
from deepface import DeepFace
import numpy as np

print("Testing DeepFace...")

cap = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

ret, frame = cap.read()
gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80,80))

print(f"Faces detected: {len(faces)}")

if len(faces) > 0:
    x, y, w, h = faces[0]
    face_roi = frame[y:y+h, x:x+w]
    print(f"Face ROI size: {face_roi.shape}")
    
    print("Running DeepFace analyze — this may take 10-20 seconds first time...")
    result = DeepFace.analyze(
        face_roi,
        actions=['emotion'],
        enforce_detection=False,
        silent=False        # show progress
    )
    print(f"Dominant emotion : {result[0]['dominant_emotion']}")
    print(f"All emotions     : {result[0]['emotion']}")
else:
    print("No face detected — sit closer to camera and try again")

cap.release()
print("Done.")