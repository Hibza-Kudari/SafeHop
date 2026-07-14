"""
SafeHop — Unified Detection System (FACE + VOICE + GPS)
Runs FACE emotion detection (camera), VOICE distress detection (mic),
and GPS trip monitoring (route/geofence/stop tracking) AT THE SAME TIME,
in the same program, as three background-coordinated signals.

Alert logic — fully combined, single mail per decision:
  - FACE, VOICE, and GPS workers ONLY update shared state. None of
    them ever calls trigger_alert directly.
  - A single background thread, decision_monitor(), polls that shared
    state once a second and is the ONLY place in the whole program
    that ever sends a mail (via DecisionEngine.decide_and_fire).
  - Alert-worthy condition (VOICE + GPS required, FACE optional):
      * VOICE danger confirmed AND GPS danger confirmed (their two
        confirmations landing within ALL_CHANNELS_WINDOW seconds of
        each other). FACE danger, when also present, is added to the
        report but is NOT required — so both "VOICE+GPS" and
        "FACE+VOICE+GPS" fire.
      * FACE alone, VOICE alone, GPS alone, or FACE+VOICE without GPS
        does NOT trigger a mail.
  - Severity is always CRITICAL when it fires; there's no partial tier.
  - One shared ALERT_COOLDOWN so the admin isn't spammed by repeated
    triggers.

Put this file in the SAME folder as ALL of these:
    safehop_emotion_model.h5     (face model)
    safehop_audio_model.h5       (voice model)
    audio_classes.npy
    audio_norm_stats.npy
    safehop_alerts.py            (shared email/SMS alert module)
    gps_modules/                 (GPS module package — copied from gps-module-main/modules)
    gps_data/                    (trip + route CSVs — copied from gps-module-main/data)

Run:
    python safehop_gps_unified.py

Press 'q' in the camera window to quit (stops the voice thread and GPS thread too).
"""

import cv2
import threading
import time
import json
import queue
import ctypes

import sounddevice as sd
from vosk import Model as VoskModel, KaldiRecognizer, SetLogLevel
from deepface import DeepFace

from safehop_alerts import trigger_alert

from gps_modules.gps_reader import GPSReader
from gps_modules.map_visualizer import MapVisualizer
from gps_modules.route_tracker import RouteTracker
from gps_modules.stop_detector import StopDetector
from gps_modules.geofence_detector import GeofenceDetector
from gps_modules.gps_score_calculator import GPSScoreCalculator
from gps_modules.deviation_detector import DeviationDetector
from gps_modules.gps_result_builder import GPSResultBuilder
from gps_modules.event_logger import EventLogger

# Vosk prints a lot of low-level Kaldi logging to stderr on model load;
# silence it so the console stays readable during the live demo.
SetLogLevel(-1)

# ─────────────────────────────────────────────────────────────
#  FACE MODEL CONFIG
# ─────────────────────────────────────────────────────────────

# DeepFace very often labels a genuinely fearful face (wide eyes, open mouth)
# as "surprise", so BOTH count as face danger. Neutral/sad/happy/angry never do.
# FACE is only an optional bonus channel now (VOICE+GPS are what actually fire
# the alert), so being generous here is safe and won't cause false alarms.
FACE_DANGER_EMOTIONS = {"fear", "surprise"}
FACE_CONF_THRESH     = 70         # dominant fear/surprise must be >= this %
FACE_CONFIRM_N       = 2          # consecutive danger reads to confirm (hysteresis)
ANALYZE_EVERY_N      = 6          # run DeepFace on every Nth camera frame

# ─────────────────────────────────────────────────────────────
#  VOICE MODEL CONFIG
# ─────────────────────────────────────────────────────────────
VOICE_SAMPLE_RATE = 16000
VOICE_MODEL_PATH  = "vosk-model-small-en-us-0.15"  # offline real-time speech model
VOICE_BLOCKSIZE   = 8000        # ~0.5s of audio delivered per callback (low latency)
VOICE_DANGER_HOLD = 8           # seconds voice_danger stays latched after a phrase is heard
DISTRESS_PHRASES  = [
    "help",
    "please",
    "save me",
    "emergency",
    "call police",
    "don't touch me",
    "stop",
    "police",
    "danger",
]

# ─────────────────────────────────────────────────────────────
#  GPS CONFIG
# ─────────────────────────────────────────────────────────────
# Swap this for a live device feed later (e.g. a serial NMEA GPS reader
# via pyserial/pynmea2) — GPSReader just needs to keep returning dicts
# shaped like {"time", "latitude", "longitude", "speed"}.
GPS_TRIP_FILE = "gps_data/normal_trip.csv"
GPS_ROUTE_FILE     = "gps_data/planned_route.csv"
GPS_POLL_INTERVAL  = 2      # seconds between GPS readings
GPS_STOP_THRESHOLD = 10     # seconds stationary before flagged "unexpected"
GPS_DEVIATION_M    = 100    # meters off planned route before flagged
GPS_SCORE_THRESH   = 30     # gps_alert_score (0-100) that counts as "danger"
GPS_CONFIRM_N      = 2      # consecutive over-threshold readings to confirm


# ─────────────────────────────────────────────────────────────
#  SHARED ALERT CONFIG
# ─────────────────────────────────────────────────────────────
ALERT_COOLDOWN = 30   # seconds between alert emails (shared across all signals)

# ─────────────────────────────────────────────────────────────
#  SHARED STATE (written by all threads, read by display loop)
# ─────────────────────────────────────────────────────────────
state_lock = threading.Lock()
state = {
    "face_emotion": "",
    "face_confidence": 0.0,
    "face_danger": False,
    "face_danger_time": 0,
    "face_screenshot": None,

    "voice_label": "calm",
    "voice_confidence": 0.0,
    "voice_danger": False,
    "voice_danger_time": 0,

    "gps_location": None,
    "gps_speed": 0,
    "gps_score": 0,
    "gps_danger_zone": False,
    "gps_deviation": False,
    "gps_unexpected_stop": False,
    "gps_danger": False,
    "gps_danger_time": 0,
    "gps_reason": "",

    # Set to True ONLY by the decision engine at the moment it actually
    # sends the alert email — the overlay uses this so "ADMIN NOTIFIED"
    # is never shown before a mail has really been triggered.
    "alert_active": False,
    "alert_active_time": 0,

    # The most recent fully-rendered camera frame (person + FACE/VOICE/GPS
    # overlay). The decision engine grabs THIS at the instant all three go
    # red, so the emailed screenshot shows the person at the moment of alert.
    "latest_frame": None,
}

# How close together (in seconds) FACE, VOICE, and GPS danger confirmations
# must land for them to count as "at the same time". Each channel latches its
# danger flag True while its condition persists (fear >= 80% for FACE, score
# over threshold for GPS, a phrase within VOICE_DANGER_HOLD for VOICE), so this
# window is what lets three signals that turn dangerous a few seconds apart
# still be treated as one combined event.
ALL_CHANNELS_WINDOW = 10

face_consecutive_danger  = 0
gps_consecutive_danger   = 0

# Ensures only ONE DeepFace analysis runs at a time. Without this, the camera
# loop can spawn a new analysis thread every ANALYZE_EVERY_N frames faster than
# DeepFace finishes, piling up threads that all mutate face_consecutive_danger
# (a race) and starving the camera of CPU (low FPS).
face_analyzing = threading.Event()


# ─────────────────────────────────────────────────────────────
#  DISTRESS POPUP
#  A native Windows message box saying "DISTRESS DETECTED" plus the taxi's
#  GPS location. Shown in its own daemon thread so the message box (which is
#  modal and waits for OK) never blocks the camera / decision loops.
# ─────────────────────────────────────────────────────────────
def show_distress_popup(source, location, reason, speed):
    def _popup():
        try:
            if location:
                loc_line = f"Location : {location[0]:.6f}, {location[1]:.6f}"
            else:
                loc_line = "Location : unavailable"
            text = (
                "DISTRESS DETECTED\n\n"
                f"Signal   : {source}\n"
                f"{loc_line}\n"
                f"Status   : {reason or 'GPS anomaly'}\n"
                f"Speed    : {speed} km/h\n\n"
                "The service center has been notified by email."
            )
            # 0x00000010 = MB_ICONERROR, 0x00001000 = MB_SYSTEMMODAL (stays on top)
            ctypes.windll.user32.MessageBoxW(
                0, text, "SafeHop — DISTRESS ALERT", 0x00000010 | 0x00001000
            )
        except Exception as e:
            print(f"[POPUP ERROR] {e}")

    threading.Thread(target=_popup, daemon=True).start()

# ─────────────────────────────────────────────────────────────
#  DECISION ENGINE
#  Combines the three channel scores (VIDEO / AUDIO / GPS) into ONE
#  weighted final score out of 100:
#
#      final_score = video_score * VIDEO_WEIGHT
#                   + audio_score * AUDIO_WEIGHT
#                   + gps_score   * GPS_WEIGHT
#
#  If final_score crosses FINAL_SCORE_THRESHOLD, ONE alert mail is
#  sent to the service center. Each channel's own confirm-count
#  debouncing (in analyze_face / voice_worker / gps_worker) still
#  decides whether that channel currently HAS a score to contribute —
#  this class just combines whatever the three channels are reporting
#  right now and checks it against the threshold.
# ─────────────────────────────────────────────────────────────
class DecisionEngine:

    VIDEO_WEIGHT = 0.4   # face / camera channel
    AUDIO_WEIGHT = 0.4   # voice / mic channel
    GPS_WEIGHT   = 0.2   # GPS / location channel
    # NOTE: weights above now only shape the reported confidence % in the
    # alert email — they no longer gate whether an alert fires. Firing is
    # decided by VOICE+GPS both confirmed (FACE optional) — see evaluate().

    def __init__(self, cooldown=ALERT_COOLDOWN):
        self.cooldown = cooldown
        self.last_alert_time = 0
        self.lock = threading.Lock()

    def evaluate(self, s):
        """
        s: a snapshot (plain dict copy) of the shared `state`.

        ALERT RULE: GPS and VOICE are BOTH required; FACE is an optional
        extra signal. So an alert fires for either combination:
            * VOICE + GPS
            * VOICE + GPS + FACE
        FACE alone, VOICE alone, GPS alone, or FACE+VOICE (without GPS)
        do NOT fire. The two required confirmations (VOICE and GPS) must
        have landed within ALL_CHANNELS_WINDOW seconds of each other; a
        stale FACE reading never blocks the alert, it only enriches it.
        """
        face_danger  = s["face_danger"]
        voice_danger = s["voice_danger"]
        gps_danger   = s["gps_danger"]

        # ---- Each channel's own 0-100 score right now (for reporting only) ----
        # face_confidence, voice_confidence and gps_score are ALL on a 0-100
        # scale, so no extra scaling is applied to any of them here.
        video_score = s["face_confidence"]  if face_danger  else 0.0
        audio_score = s["voice_confidence"] if voice_danger else 0.0
        gps_score   = s["gps_score"]        if gps_danger   else 0.0

        # VOICE and GPS are the two mandatory channels; FACE is a bonus.
        required_confirmed = voice_danger and gps_danger

        within_window = False
        if required_confirmed:
            within_window = (
                abs(s["voice_danger_time"] - s["gps_danger_time"]) <= ALL_CHANNELS_WINDOW
            )

        should_alert = required_confirmed and within_window

        # ---- Weighted combination, kept only for the confidence % shown in the email ----
        final_score = (
            video_score * self.VIDEO_WEIGHT +
            audio_score * self.AUDIO_WEIGHT +
            gps_score   * self.GPS_WEIGHT
        )

        # ---- Severity: only fires (CRITICAL) once all three genuinely agree ----
        severity = "CRITICAL" if should_alert else "NONE"

        # ---- Human-readable source / emotion label ----
        active = []
        if video_score > 0:
            active.append("FACE")
        if audio_score > 0:
            active.append("VOICE")
        if gps_score > 0:
            active.append("GPS")
        source = "+".join(active) if active else "NONE"

        label_parts = []
        if video_score > 0:
            label_parts.append(s["face_emotion"] or "face-distress")
        if audio_score > 0:
            label_parts.append(s["voice_label"] or "voice-distress")
        if gps_score > 0:
            label_parts.append(s.get("gps_reason") or "gps-anomaly")
        emotion = "/".join(label_parts) if label_parts else "none"

        return {
            "video_score": round(video_score, 1),
            "audio_score": round(audio_score, 1),
            "gps_score": round(gps_score, 1),
            "final_score": round(final_score, 1),
            "active": active,
            "severity": severity,
            "should_alert": should_alert,
            "source": source,
            "emotion": emotion,
            "confidence": round(final_score, 1),
        }

    def decide_and_fire(self, s):
        """
        Evaluates the current combined state (FACE + VOICE + GPS
        together) and, if the weighted final_score crosses the
        threshold and we're not inside the cooldown window, fires ONE
        trigger_alert() call in a background thread to the service
        center. Returns the decision dict (with an added "fired" key)
        either way, so the caller/logs can see what happened.
        """
        decision = self.evaluate(s)

        if not decision["should_alert"]:
            decision["fired"] = False
            return decision

        now = time.time()
        with self.lock:
            if now - self.last_alert_time < self.cooldown:
                decision["fired"] = False
                decision["reason"] = "cooldown"
                return decision
            self.last_alert_time = now

        print(f"\n*** ALERT TRIGGERED — {decision['source']} — "
              f"final_score {decision['final_score']}/100 "
              f"(video={decision['video_score']} audio={decision['audio_score']} "
              f"gps={decision['gps_score']}) — severity {decision['severity']} — "
              f"{decision['emotion'].upper()} ***\n")

        # Screenshot for the email: capture the CURRENT full window (person +
        # the red FACE/VOICE/GPS overlay) right now, at the moment all three
        # matched. Fall back to the face crop from analyze_face if for some
        # reason no frame is available yet.
        screenshot_path = s.get("face_screenshot")
        frame_now = s.get("latest_frame")
        if frame_now is not None:
            try:
                window_shot = f"alert_{int(now)}.png"
                cv2.imwrite(window_shot, frame_now)
                screenshot_path = window_shot
            except Exception as shot_err:
                print(f"[ALERT SCREENSHOT ERROR] {shot_err}")

        # Taxi location for the popup and the email.
        location = s.get("gps_location")
        reason   = s.get("gps_reason")
        speed    = s.get("gps_speed", 0)
        gps_info = {
            "location": location,
            "reason": reason,
            "speed": speed,
        }

        # On-screen popup: "DISTRESS DETECTED" + the taxi's GPS location.
        show_distress_popup(decision["source"], location, reason, speed)

        threading.Thread(
            target=trigger_alert,
            args=(decision["source"], decision["emotion"], decision["final_score"]),
            kwargs={
                "severity": decision["severity"],
                "screenshot_path": screenshot_path,
                "gps_info": gps_info,
            },
            daemon=True
        ).start()

        # Mark the alert as actually sent so (and only so) the overlay may now
        # show "ADMIN NOTIFIED". This is set AFTER the mail thread is launched.
        with state_lock:
            state["alert_active"] = True
            state["alert_active_time"] = now

        decision["fired"] = True
        return decision


decision_engine = DecisionEngine()

# ─────────────────────────────────────────────────────────────
#  DECISION MONITOR — the ONE place that ever sends a mail
#  Runs continuously in its own thread, polling the shared state that
#  FACE / VOICE / GPS all write into. This is what makes the three
#  channels truly combined rather than each firing its own alert:
#  no worker thread ever calls trigger_alert directly — they only
#  update `state`, and this loop is the single point that reads all
#  three scores together and decides, by importance (severity), if
#  and what to send.
# ─────────────────────────────────────────────────────────────
DECISION_POLL_INTERVAL = 1  # seconds between combined evaluations

def decision_monitor(stop_event):
    print("[DECISION ENGINE] Monitor thread started.")
    while not stop_event.is_set():
        with state_lock:
            s = dict(state)
        decision_engine.decide_and_fire(s)
        time.sleep(DECISION_POLL_INTERVAL)
    print("[DECISION ENGINE] Monitor thread stopped.")

# ─────────────────────────────────────────────────────────────
#  FACE ANALYSIS (runs on a frame, called from main camera loop)
# ─────────────────────────────────────────────────────────────
def analyze_face(face_roi, frame_snapshot):
    global face_consecutive_danger

    try:
        # The face was ALREADY located by OpenCV's Haar cascade in the camera
        # loop; face_roi is that crop. detector_backend="skip" tells DeepFace
        # NOT to run its own face detector again — it just classifies the crop
        # we hand it. enforce_detection=False keeps it from erroring on a crop.
        result = DeepFace.analyze(
            face_roi,
            actions=["emotion"],
            enforce_detection=False,
            detector_backend="skip",
            silent=True,
        )

        dominant = result[0]["dominant_emotion"].lower()
        confidence = float(result[0]["emotion"][dominant])

        # Danger ONLY when the dominant emotion is fear AND >= 80%. Neutral/sad
        # (or a low-confidence fear) can never satisfy this.
        is_danger = dominant in FACE_DANGER_EMOTIONS and confidence >= FACE_CONF_THRESH

        # Hysteresis: +1 on danger (capped), -1 on non-danger. Once it reaches
        # FACE_CONFIRM_N it STAYS confirmed while fear persists (no reset-to-zero
        # that used to make face_danger flicker on/off every other frame).
        if is_danger:
            face_consecutive_danger = min(FACE_CONFIRM_N, face_consecutive_danger + 1)
        else:
            face_consecutive_danger = max(0, face_consecutive_danger - 1)

        confirmed = face_consecutive_danger >= FACE_CONFIRM_N

        # Capture exactly ONE screenshot at the moment this danger episode
        # starts (i.e. face_danger was False and just turned True).
        screenshot_path = None
        if confirmed:
            with state_lock:
                episode_already_open = state["face_danger"]
            if not episode_already_open:
                screenshot_path = f"alert_face_{int(time.time())}.png"
                try:
                    cv2.imwrite(screenshot_path, frame_snapshot)
                except Exception as shot_err:
                    print(f"[FACE SCREENSHOT ERROR] {shot_err}")
                    screenshot_path = None

        with state_lock:
            state["face_emotion"] = dominant
            state["face_confidence"] = round(confidence, 1)
            state["face_danger"] = confirmed
            if confirmed:
                state["face_danger_time"] = time.time()
                if screenshot_path:
                    state["face_screenshot"] = screenshot_path

    except Exception as e:
        print(f"[FACE ERROR] {e}")
    finally:
        # Release the single-flight guard so the camera loop may queue the
        # next analysis.
        face_analyzing.clear()

# ─────────────────────────────────────────────────────────────
#  VOICE ANALYSIS (runs continuously in its own background thread)
# ─────────────────────────────────────────────────────────────


def _match_distress_phrase(text):
    """Return the distress phrase found in `text`, or None. Apostrophes are
    ignored so Vosk output like 'dont touch me' still matches "don't touch me"."""
    norm = text.replace("'", "")
    for phrase in DISTRESS_PHRASES:
        if phrase.replace("'", "") in norm:
            return phrase
    return None


def voice_worker(stop_event):
    """
    Real-time speech recognition with Vosk (offline). Replaces the old Whisper
    implementation, which was slow, frequently returned blank text, and forced
    a record→save-wav→transcribe→delete round-trip every 3 seconds (missing any
    words spoken across chunk boundaries).

    Vosk streams audio continuously from the mic through a KaldiRecognizer and
    reports partial results as you speak, so keyword spotting is effectively
    instant and never drops words at a boundary.
    """
    print("[VOICE] Loading Vosk model...")
    try:
        model = VoskModel(VOICE_MODEL_PATH)
    except Exception as e:
        print(f"[VOICE ERROR] Could not load Vosk model at '{VOICE_MODEL_PATH}': {e}")
        print("[VOICE] Voice channel disabled — download the model folder "
              "'vosk-model-small-en-us-0.15' next to this script.")
        return

    recognizer = KaldiRecognizer(model, VOICE_SAMPLE_RATE)
    audio_q = queue.Queue()

    def audio_callback(indata, frames, time_info, status):
        # Called by sounddevice on its own thread; just hand the raw bytes off.
        if status:
            print(f"[VOICE] stream status: {status}")
        audio_q.put(bytes(indata))

    last_detect_time = 0.0
    held_phrase = ""

    try:
        with sd.RawInputStream(
            samplerate=VOICE_SAMPLE_RATE,
            blocksize=VOICE_BLOCKSIZE,
            dtype="int16",
            channels=1,
            callback=audio_callback,
        ):
            print("[VOICE] Real-time recognition started (Vosk).")
            while not stop_event.is_set():
                try:
                    data = audio_q.get(timeout=0.5)
                except queue.Empty:
                    # No audio this cycle — still let voice_danger expire below.
                    data = None

                text = ""
                if data is not None:
                    if recognizer.AcceptWaveform(data):
                        text = json.loads(recognizer.Result()).get("text", "")
                    else:
                        text = json.loads(recognizer.PartialResult()).get("partial", "")
                    text = text.lower().strip()

                if text:
                    phrase = _match_distress_phrase(text)
                    if phrase:
                        last_detect_time = time.time()
                        held_phrase = phrase
                        print(f"[VOICE] distress phrase detected: '{phrase}'  (heard: {text})")

                # voice_danger stays latched for VOICE_DANGER_HOLD seconds after
                # the last phrase, so it can overlap the FACE and GPS windows.
                voice_danger = (time.time() - last_detect_time) <= VOICE_DANGER_HOLD

                with state_lock:
                    if voice_danger:
                        state["voice_label"] = f"{held_phrase} detected"
                        state["voice_confidence"] = 100.0
                        state["voice_danger"] = True
                        state["voice_danger_time"] = last_detect_time
                    else:
                        state["voice_label"] = text or "listening"
                        state["voice_confidence"] = 0.0
                        state["voice_danger"] = False

    except Exception as e:
        print(f"[VOICE ERROR] {e}")

    print("[VOICE] recognition stopped.")

# ─────────────────────────────────────────────────────────────
#  GPS ANALYSIS (runs continuously in its own background thread)
# ─────────────────────────────────────────────────────────────
def gps_worker(stop_event):
    global gps_consecutive_danger
    print("[GPS] Tracking thread started.")

    gps              = GPSReader(GPS_TRIP_FILE)
    tracker          = RouteTracker(GPS_ROUTE_FILE)
    planned_route    = tracker.get_route_coordinates()
    actual_route     = []

    stop_detector      = StopDetector(stop_threshold=GPS_STOP_THRESHOLD)
    geofence           = GeofenceDetector()
    deviation_detector = DeviationDetector(threshold=GPS_DEVIATION_M)
    score_calculator   = GPSScoreCalculator()
    result_builder     = GPSResultBuilder()
    event_logger       = EventLogger()
    map_view           = MapVisualizer()

    while not stop_event.is_set():
        try:
            location = gps.get_next_location()
            if location is None:
                print("[GPS] Trip data exhausted — GPS thread idling.")
                break

            stop_result      = stop_detector.check_stop(location["speed"])
            geofence_result  = geofence.check_geofence(location)
            deviation_result = deviation_detector.check_deviation(location, tracker.get_route())
            gps_score        = score_calculator.calculate_score(
                deviation_result, stop_result, geofence_result
            )

            event_logger.check_events(
                location, deviation_result, stop_result, geofence_result, gps_score
            )

            gps_result = result_builder.build_result(
                location, deviation_result, stop_result, geofence_result, gps_score
            )
            result_builder.save_result(gps_result)

            current_location = (location["latitude"], location["longitude"])
            actual_route.append(current_location)
            try:
                map_view.create_map(
                    current_location=current_location,
                    planned_route=planned_route,
                    actual_route=actual_route
                )
            except Exception as map_err:
                print(f"[GPS MAP ERROR] {map_err}")

            # Hysteresis, same shape as FACE: +1 (capped) while the score is over
            # threshold, -1 otherwise. Once confirmed, gps_danger STAYS latched
            # while the anomaly persists — the old reset-to-zero made gps_danger
            # flicker off every other poll, which made all-three alignment nearly
            # impossible.
            is_over_thresh = gps_score >= GPS_SCORE_THRESH
            if is_over_thresh:
                gps_consecutive_danger = min(GPS_CONFIRM_N, gps_consecutive_danger + 1)
            else:
                gps_consecutive_danger = max(0, gps_consecutive_danger - 1)

            confirmed = gps_consecutive_danger >= GPS_CONFIRM_N

            reasons = []
            if geofence_result["inside_geofence"]:
                reasons.append("Danger Zone")
            if deviation_result["deviation"]:
                reasons.append("Route Deviation")
            if stop_result["unexpected_stop"]:
                reasons.append("Unexpected Stop")
            gps_reason = ", ".join(reasons) or "GPS Anomaly"

            with state_lock:
                state["gps_location"]         = current_location
                state["gps_speed"]            = int(location["speed"])
                state["gps_score"]            = int(gps_score)
                state["gps_danger_zone"]      = geofence_result["inside_geofence"]
                state["gps_deviation"]        = deviation_result["deviation"]
                state["gps_unexpected_stop"]  = stop_result["unexpected_stop"]
                state["gps_reason"]           = gps_reason
                state["gps_danger"]           = confirmed
                if confirmed:
                    state["gps_danger_time"] = time.time()
            # No firing here — the central decision_monitor loop is the only
            # place that ever sends a mail.

        except Exception as e:
            print(f"[GPS ERROR] {e}")

        time.sleep(GPS_POLL_INTERVAL)

    print("[GPS] Tracking thread stopped.")

# ─────────────────────────────────────────────────────────────
#  DISPLAY HELPERS
# ─────────────────────────────────────────────────────────────
def draw_overlay(frame):
    h, w = frame.shape[:2]
    with state_lock:
        s = dict(state)

    cv2.rectangle(frame, (0, 0), (w, 122), (20, 20, 20), -1)
    face_color  = (0, 0, 255) if s["face_danger"]  else (0, 200, 0)
    voice_color = (0, 0, 255) if s["voice_danger"] else (0, 200, 0)
    gps_color   = (0, 0, 255) if s["gps_danger"]   else (0, 200, 0)

    cv2.putText(frame, f"FACE:  {s['face_emotion'] or '...'} ({s['face_confidence']:.0f}%)",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, face_color, 2)
    # voice_confidence is already 0-100 — do NOT multiply by 100 again.
    cv2.putText(frame, f"VOICE: {s['voice_label'] or '...'} ({s['voice_confidence']:.0f}%)",
                (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, voice_color, 2)

    gps_summary = f"GPS:   {s['gps_reason'] or 'Normal'} (score {s['gps_score']}/100)"
    cv2.putText(frame, gps_summary, (10, 74),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, gps_color, 2)

    decision = decision_engine.evaluate(s)
    all_three_agree = decision["should_alert"]

    # "ADMIN NOTIFIED" is shown ONLY once the decision engine has actually sent
    # a mail (state["alert_active"]), never merely because the three channels
    # agree this instant. It stays up for the cooldown window after the send.
    admin_notified = (
        s["alert_active"] and (time.time() - s["alert_active_time"] < ALERT_COOLDOWN)
    )

    if admin_notified:
        status_text  = "Status: CRITICAL DISTRESS  --  ADMIN NOTIFIED"
        status_color = (0, 0, 255)
    elif all_three_agree:
        status_text  = "Status: CRITICAL DISTRESS"
        status_color = (0, 0, 255)
    else:
        status_text  = "Status: Monitoring"
        status_color = (0, 200, 0)

    cv2.putText(frame, status_text, (10, 108),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

    # Pulsing bottom banner only while a real notification is active. The tag
    # reflects which channels actually fired it (VOICE+GPS or FACE+VOICE+GPS).
    if admin_notified:
        pulse = int(time.time() * 3) % 2
        banner = (0, 0, 180) if pulse else (0, 0, 100)
        tag = decision["source"] if decision["source"] != "NONE" else "VOICE+GPS"
        cv2.rectangle(frame, (0, h - 40), (w, h), banner, -1)
        cv2.putText(frame, f"  CRITICAL DISTRESS ({tag}) — ADMIN NOTIFIED",
                    (10, h - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

# ─────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────
def main():
    # CAP_DSHOW is the fast DirectShow backend on Windows (the default MSMF
    # backend is slow to open and can cap the frame rate). A modest capture
    # resolution keeps the camera loop comfortably in the 20-30 FPS range.
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    stop_event = threading.Event()
    voice_thread    = threading.Thread(target=voice_worker, args=(stop_event,), daemon=True)
    gps_thread      = threading.Thread(target=gps_worker, args=(stop_event,), daemon=True)
    decision_thread = threading.Thread(target=decision_monitor, args=(stop_event,), daemon=True)
    voice_thread.start()
    gps_thread.start()
    decision_thread.start()

    print("=" * 55)
    print("  SafeHop — Unified Face + Voice + GPS Detection")
    print("=" * 55)
    print("  Press 'q' to quit\n")

    frame_count = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60))

            # Draw a box around every detected face...
            for (x, y, fw, fh) in faces:
                cv2.rectangle(frame, (x, y), (x + fw, y + fh), (0, 200, 0), 2)

            # ...but analyze only the LARGEST face, at most once every
            # ANALYZE_EVERY_N frames, and never while a previous DeepFace call
            # is still running (face_analyzing guards against thread pileup).
            if len(faces) and frame_count % ANALYZE_EVERY_N == 0 and not face_analyzing.is_set():
                x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                face_roi = frame[y:y + fh, x:x + fw]
                if face_roi.size:
                    face_analyzing.set()
                    threading.Thread(
                        target=analyze_face,
                        args=(face_roi.copy(), frame.copy()),
                        daemon=True
                    ).start()

            draw_overlay(frame)

            # Publish this fully-rendered frame so the decision engine can grab
            # it as the alert screenshot the instant all three channels match.
            # Copy first (outside the lock) so a backend that reuses its capture
            # buffer can't overwrite the stored frame mid-screenshot.
            frame_snapshot = frame.copy()
            with state_lock:
                state["latest_frame"] = frame_snapshot

            cv2.imshow('SafeHop — Unified Detection', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
    finally:
        stop_event.set()
        cap.release()
        cv2.destroyAllWindows()
        print("Session ended.")

if __name__ == "__main__":
    main()