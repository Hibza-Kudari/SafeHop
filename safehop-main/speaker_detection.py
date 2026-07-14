import cv2
import sounddevice as sd
import numpy as np
import threading

SAMPLE_RATE = 16000
CHUNK = 1024
audio_level = [0]

def audio_callback(indata, frames, time, status):
    volume = np.linalg.norm(indata) * 10
    audio_level[0] = min(int(volume), 100)

cap = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

print("Press 's' to save screenshot, 'q' to quit.")

with sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                    blocksize=CHUNK, callback=audio_callback):
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))

        level = audio_level[0]
        speaking = level > 10

        for (x, y, w, h) in faces:
            color = (0, 255, 0) if speaking else (0, 165, 255)
            label = "SPEAKING" if speaking else "Silent"
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, label, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Audio level bar
        cv2.rectangle(frame, (10, 60), (10 + level * 2, 85), (255, 200, 0), -1)
        cv2.putText(frame, f'Audio: {level}%', (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.imshow('SafeHop — Speaker Detection', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            cv2.imwrite('speaker_detection_result.png', frame)
            print("Saved speaker_detection_result.png")
        elif key == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()