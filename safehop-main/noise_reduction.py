import numpy as np
import sounddevice as sd
import scipy.io.wavfile as wav

SAMPLE_RATE = 16000
DURATION = 5

print("Recording...")
audio = sd.rec(int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE,
               channels=1, dtype='float32')
sd.wait()
audio = audio.flatten()

def spectral_subtraction(signal, sr, noise_frames=20):
    from numpy.fft import rfft, irfft
    frame_size = 512
    hop = 256
    frames = [signal[i:i+frame_size] for i in range(0, len(signal)-frame_size, hop)]
    noise_est = np.mean([np.abs(rfft(f)) for f in frames[:noise_frames]], axis=0)
    cleaned = []
    for frame in frames:
        spec = rfft(frame)
        mag = np.maximum(np.abs(spec) - noise_est, 0)
        phase = np.angle(spec)
        cleaned.append(irfft(mag * np.exp(1j * phase)))
    return np.concatenate(cleaned)

cleaned = spectral_subtraction(audio, SAMPLE_RATE)
wav.write('cleaned_audio.wav', SAMPLE_RATE, cleaned.astype(np.float32))
print("Saved cleaned_audio.wav — spectral subtraction applied.")