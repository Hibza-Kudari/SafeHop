import sounddevice as sd
import soundfile as sf

print(sd.query_devices())

print("Speak for 5 seconds...")

audio = sd.rec(
    int(5 * 16000),
    samplerate=16000,
    channels=1,
    dtype="float32"
)

sd.wait()

sf.write("mic_test.wav", audio, 16000)

print("Saved mic_test.wav")