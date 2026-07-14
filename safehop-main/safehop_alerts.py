"""
SafeHop — Shared Alert Module
Reusable email + SMS alert functions, used by both the voice
distress detector and (optionally) the face emotion detector.

SMS uses Twilio. To enable SMS:
  1. pip install twilio
  2. Sign up free at https://www.twilio.com/try-twilio
  3. Get: Account SID, Auth Token, a Twilio phone number (trial accounts
     get one free number + can text any number you verify in the console)
  4. Fill in the CONFIG section below

If you don't set up Twilio, SMS_ENABLED=False keeps email-only alerts
working with zero changes needed.
"""

import os
import time
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage

# ─────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────
ADMIN_EMAIL     = "hibzakudari171@gmail.com"   # service center / admin contact address
PASSENGER_NAME  = "Passenger 1"
RIDE_ID         = "RIDE-2025-001"

SAFEHOP_EMAIL   = "hibzakudari171@gmail.com"
SAFEHOP_APPPASS = "kwxc wnkr ayio kmxy"   # Gmail app password

# --- SMS (Twilio) ---
SMS_ENABLED         = False   # set True once Twilio is configured below
TWILIO_ACCOUNT_SID  = "your_account_sid_here"
TWILIO_AUTH_TOKEN   = "your_auth_token_here"
TWILIO_FROM_NUMBER  = "+1xxxxxxxxxx"     # the number Twilio gave you
ADMIN_PHONE_NUMBER  = "+91xxxxxxxxxx"    # number to alert (your own, for testing)

# ─────────────────────────────────────────────────────────────
#  EMAIL ALERT
# ─────────────────────────────────────────────────────────────
def send_email_alert(source, emotion, confidence, severity="HIGH", screenshot_path=None,
                     gps_info=None):
    """
    source: e.g. 'FACE', 'VOICE', 'GPS', 'FACE+VOICE', 'FACE+VOICE+GPS'
    emotion: combined label, e.g. 'fear/panic' or 'Danger Zone'
    confidence: 0-100 blended confidence
    severity: 'MEDIUM' | 'HIGH' | 'CRITICAL' — drives subject urgency
              and email priority header
    screenshot_path: optional image to attach (screenshot of the passenger)
    gps_info: optional dict with the taxi's live location, e.g.
              {"location": (lat, lon), "reason": "Route Deviation", "speed": 42}
    """
    try:
        msg            = MIMEMultipart()
        msg['From']    = f"SafeHop Safety System <{SAFEHOP_EMAIL}>"
        msg['To']      = ADMIN_EMAIL
        urgency_tag    = f"[{severity}]"
        msg['Subject'] = f"SafeHop ALERT {urgency_tag} — {source} Distress Detected [{RIDE_ID}]"

        # Mark HIGH/CRITICAL mail as high priority in the inbox
        if severity in ("HIGH", "CRITICAL"):
            msg['X-Priority'] = '1'
            msg['X-MSMail-Priority'] = 'High'
            msg['Importance'] = 'High'

        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

        # Build the taxi-location section (only if GPS info was supplied).
        gps_section = ""
        if gps_info:
            loc = gps_info.get("location")
            if loc:
                lat, lon = loc
                gps_section = (
                    "\nTaxi Location (live GPS)\n"
                    "--------------------------------\n"
                    f"Coordinates   : {lat:.6f}, {lon:.6f}\n"
                    f"GPS Status    : {gps_info.get('reason') or 'GPS anomaly'}\n"
                    f"Speed         : {gps_info.get('speed', 0)} km/h\n"
                    f"Map           : https://www.google.com/maps?q={lat:.6f},{lon:.6f}\n"
                )
            else:
                gps_section = (
                    "\nTaxi Location (live GPS)\n"
                    "--------------------------------\n"
                    f"GPS Status    : {gps_info.get('reason') or 'GPS anomaly'} "
                    "(coordinates unavailable)\n"
                )

        body = f"""
SafeHop Passenger Safety Alert
================================

DISTRESS DETECTED ({source})
Severity      : {severity}

Ride ID       : {RIDE_ID}
Passenger     : {PASSENGER_NAME}
Timestamp     : {timestamp}
Signal Source : {source}
Emotion       : {emotion.upper()}
Confidence    : {confidence:.1f}%
{gps_section}
This alert was automatically triggered by the SafeHop
anomaly detection system after combining the FACE, VOICE,
and GPS signals into a single decision.

Please check on the passenger immediately.

================================
SafeHop Intelligent Safety System
St Joseph Engineering College
        """
        msg.attach(MIMEText(body, 'plain'))

        if screenshot_path and os.path.exists(screenshot_path):
            with open(screenshot_path, 'rb') as f:
                img = MIMEImage(f.read(), name=os.path.basename(screenshot_path))
                msg.attach(img)

        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as server:
            server.login(SAFEHOP_EMAIL, SAFEHOP_APPPASS)
            server.sendmail(SAFEHOP_EMAIL, ADMIN_EMAIL, msg.as_string())

        print(f"[EMAIL SENT] {urgency_tag} {source} alert sent to {ADMIN_EMAIL} at {timestamp}")
        return True

    except Exception as e:
        print(f"[EMAIL ERROR] {e}")
        return False

# ─────────────────────────────────────────────────────────────
#  SMS ALERT (Twilio)
# ─────────────────────────────────────────────────────────────
def send_sms_alert(source, emotion, confidence, severity="HIGH"):
    if not SMS_ENABLED:
        print("[SMS SKIPPED] SMS_ENABLED is False — set up Twilio to enable.")
        return False

    # Save SMS credits for the alerts that matter — only text for
    # HIGH/CRITICAL, since MEDIUM (e.g. a lone GPS blip) is already
    # covered by email.
    if severity not in ("HIGH", "CRITICAL"):
        print(f"[SMS SKIPPED] Severity {severity} below SMS threshold (HIGH/CRITICAL only).")
        return False

    try:
        from twilio.rest import Client
        client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)

        timestamp = time.strftime("%H:%M:%S")
        body = (
            f"SafeHop ALERT [{severity}] [{RIDE_ID}]: {source} distress detected "
            f"({emotion.upper()}, {confidence:.0f}% confidence) at {timestamp}. "
            f"Please check on the passenger immediately."
        )

        message = client.messages.create(
            body=body,
            from_=TWILIO_FROM_NUMBER,
            to=ADMIN_PHONE_NUMBER
        )
        print(f"[SMS SENT] SID: {message.sid}")
        return True

    except Exception as e:
        print(f"[SMS ERROR] {e}")
        return False

# ─────────────────────────────────────────────────────────────
#  COMBINED HELPER
# ─────────────────────────────────────────────────────────────
def trigger_alert(source, emotion, confidence, severity="HIGH", screenshot_path=None,
                  gps_info=None):
    """
    Fire both email and SMS (if enabled/eligible). This is the ONLY
    function that should ever be called to send an alert — it's always
    invoked exactly once per fired decision, with the combined
    FACE+VOICE+GPS verdict already baked into source/emotion/severity.
    gps_info (optional) carries the taxi's live location into the email.
    """
    send_email_alert(source, emotion, confidence, severity, screenshot_path, gps_info)
    send_sms_alert(source, emotion, confidence, severity)
