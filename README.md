# 🚖 SafeHop – AI Powered Passenger Distress Detection System

SafeHop is a real-time passenger safety system that combines **Computer Vision**, **Speech Recognition**, and **GPS-based anomaly detection** to identify potential distress situations during a trip.

Instead of relying on a single signal, SafeHop fuses multiple independent sources of information to reduce false alarms and improve reliability.

---

## Features

### Face Emotion Detection
- Real-time webcam monitoring
- Detects facial emotions using DeepFace
- Identifies fear-based distress
- Captures evidence screenshot during confirmed incidents

### Voice Distress Detection
- Continuous microphone monitoring
- Detects emergency keywords such as:
  - Help
  - Please
  - Save me
  - Emergency
  - Call Police
  - Don't touch me

### GPS Monitoring
- Planned route tracking
- Route deviation detection
- Unexpected stop detection
- Geofence monitoring
- GPS anomaly scoring

### Multi-Modal Decision Engine
SafeHop only triggers an emergency alert when **all three independent modules agree**.

```
Face Distress
        +
Voice Distress
        +
GPS Anomaly
        =
Emergency Alert
```

This significantly reduces false positives compared to traditional single-sensor systems.

---

# System Architecture

```
                  Webcam
                     │
             Face Emotion Detection
                     │
                     ▼

Microphone ──► Speech Recognition

                     ▼

              Shared System State
                     │
                     ▼
            Decision Engine (AND)
                     │
                     ▼
              Emergency Trigger
                     │
      ┌──────────────┴──────────────┐
      ▼                             ▼
 Screenshot                  Email Notification
```

---

# Technologies Used

### Artificial Intelligence
- DeepFace
- TensorFlow
- Keras

### Computer Vision
- OpenCV

### Speech Processing
- OpenAI Whisper / Vosk (depending on configuration)

### Audio Processing
- Librosa
- SoundDevice
- SoundFile

### GPS Analytics
- Route Tracking
- Geofence Detection
- Deviation Detection
- Stop Detection

### Backend
- Python
- Threading

---

# Project Structure

```
SafeHop
│
├── gps_data/
├── gps_modules/
│
├── safehop_gps_unified.py
├── safehop_alerts.py
├── safehop_audio_model.h5
├── safehop_emotion_model.h5
│
├── train_audio_model.py
├── train_model.py
├── live_voice_detection.py
│
└── README.md
```

---

# Detection Pipeline

## Face Module

Detects passenger facial emotions in real time.

Distress condition:

- Fear ≥ configured threshold

---

## Voice Module

Continuously listens for emergency phrases.

Examples:

- Help
- Please
- Save me
- Emergency
- Police

---

## GPS Module

Monitors trip behaviour including:

- Route deviation
- Unexpected stop
- Entering dangerous areas

---

## Emergency Logic

SafeHop **does not trigger alerts from a single module.**

An alert is generated only when:

- Face module detects distress
- Voice module detects distress
- GPS module detects abnormal behaviour

All three conditions must be satisfied within a configurable time window.

---

# Email Alerts

When an emergency is confirmed:

- Screenshot captured
- GPS status included
- Alert email generated
- Cooldown prevents repeated notifications

---

# Installation

Clone the repository

```bash
git clone https://github.com/Hibza-Kudari/SafeHop.git
cd SafeHop
```

Create virtual environment

```bash
python -m venv venv
```

Activate

Windows

```bash
venv\Scripts\activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run

```bash
python safehop_gps_unified.py
```

---

# Future Improvements

- Mobile application integration
- Live GPS tracking
- Cloud database
- SOS calling
- Driver behaviour monitoring
- Gesture recognition
- Edge AI deployment
- Android implementation
- Live dashboard
- Real-time map visualization

---

# Research Motivation

Passenger safety remains one of the biggest concerns in ride-sharing and taxi services.

SafeHop demonstrates how multiple AI modalities can work together to detect genuine emergency situations while reducing false alarms through decision-level sensor fusion.

---

# Developed By

**Hibza Kudari**

Artificial Intelligence & Machine Learning Engineering

St. Joseph Engineering College, Mangaluru

GitHub:
https://github.com/Hibza-Kudari

---

## License

This project was developed for educational and research purposes.
