import cv2
import sounddevice as sd
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt

SAMPLE_RATE = 16000
CHUNK = 1024
audio_level = [0]

# ---------- AUDIO CALLBACK ----------
def audio_callback(indata, frames, time, status):
    volume = np.linalg.norm(indata) * 10
    audio_level[0] = min(int(volume), 100)

# ---------- CAMERA SETUP ----------
cap = cv2.VideoCapture(0)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

print("Press:")
print("  s → save screenshot")
print("  m → capture MFCC")
print("  q → quit")

# ---------- AUDIO STREAM ----------
with sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                    blocksize=CHUNK, callback=audio_callback):

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))

        level = audio_level[0]
        speaking = level > 15

        for (x, y, w, h) in faces:
            color = (0, 255, 0) if speaking else (0, 165, 255)
            label = "SPEAKING" if speaking else "Silent"

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, label, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Audio bar
        cv2.rectangle(frame, (10, 60), (10 + level * 2, 85), (255, 200, 0), -1)
        cv2.putText(frame, f'Audio: {level}%', (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow('SafeHop — Integrated System', frame)

        key = cv2.waitKey(1) & 0xFF

        # SAVE SCREENSHOT
        if key == ord('s'):
            cv2.imwrite('final_output.png', frame)
            print("Saved final_output.png")

        # MFCC CAPTURE (extra feature)
        elif key == ord('m'):
            print("Recording 3 sec for MFCC...")
            audio = sd.rec(int(3 * SAMPLE_RATE), samplerate=SAMPLE_RATE,
                           channels=1, dtype='float32')
            sd.wait()
            audio = audio.flatten()

            mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=13)

            plt.figure(figsize=(8, 3))
            librosa.display.specshow(mfcc, sr=SAMPLE_RATE, x_axis='time')
            plt.colorbar()
            plt.title('MFCC Capture')
            plt.tight_layout()
            plt.savefig('mfcc_live.png')
            plt.show()

            print("Saved mfcc_live.png")

        elif key == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()