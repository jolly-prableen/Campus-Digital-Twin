"""
Campus Digital Twin — Notification System
==========================================
Sends email alerts when anomalies are detected in the live stream.
Uses Python's built-in smtplib (no external dependencies).

Setup:
  1. Set ENABLE_NOTIFICATIONS = True
  2. Update SMTP credentials (use Gmail App Password, not real password)
  3. Add recipient emails to RECIPIENT_EMAILS

Note: Notification failures NEVER crash the pipeline — all sends are
wrapped in try/except. The system continues operating even if email
is down.
"""

import smtplib
import logging
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

logger = logging.getLogger("notifications")

# ---------------------------------------------------------------------
# CONFIG — edit these before enabling
# ---------------------------------------------------------------------
ENABLE_NOTIFICATIONS = False           # Set True to enable email alerts

SMTP_SERVER = "smtp.gmail.com"         # Gmail SMTP server
SMTP_PORT = 587                        # TLS port
SENDER_EMAIL = "campus.twin.alerts@gmail.com"   # placeholder — replace with real
SENDER_PASSWORD = "your_app_password"           # placeholder — use Gmail App Password

RECIPIENT_EMAILS = [
    "facility@vit.ac.in",              # placeholder — replace with real
]


# ---------------------------------------------------------------------
# Email builder
# ---------------------------------------------------------------------
def _build_alert_email(alert_data: dict) -> MIMEMultipart:
    """Build an HTML email for an anomaly alert."""
    building_id = alert_data.get("building_id", "Unknown")
    meter_type = alert_data.get("meter_type", "Unknown")
    timestamp = alert_data.get("timestamp", "Unknown")
    value = alert_data.get("value", 0)
    confidence = alert_data.get("confidence", 0)

    meter_label = "Electricity" if "electricity" in meter_type else "Water"
    unit = "kWh" if "electricity" in meter_type else "LPM"

    msg = MIMEMultipart("alternative")
    msg["Subject"] = f"Anomaly Detected: {building_id} {meter_label}"
    msg["From"] = SENDER_EMAIL
    msg["To"] = ", ".join(RECIPIENT_EMAILS)

    html = f"""
    <html>
    <body style="font-family: Arial, sans-serif; max-width: 600px; margin: 0 auto;">
        <div style="background-color: #d32f2f; color: white; padding: 20px; text-align: center;">
            <h2 style="margin: 0;">Anomaly Detected</h2>
        </div>
        <div style="padding: 20px; border: 1px solid #ddd;">
            <table style="width: 100%; border-collapse: collapse;">
                <tr>
                    <td style="padding: 8px; font-weight: bold; border-bottom: 1px solid #eee;">Building</td>
                    <td style="padding: 8px; border-bottom: 1px solid #eee;">{building_id}</td>
                </tr>
                <tr>
                    <td style="padding: 8px; font-weight: bold; border-bottom: 1px solid #eee;">Meter Type</td>
                    <td style="padding: 8px; border-bottom: 1px solid #eee;">{meter_label} ({meter_type})</td>
                </tr>
                <tr>
                    <td style="padding: 8px; font-weight: bold; border-bottom: 1px solid #eee;">Timestamp</td>
                    <td style="padding: 8px; border-bottom: 1px solid #eee;">{timestamp}</td>
                </tr>
                <tr>
                    <td style="padding: 8px; font-weight: bold; border-bottom: 1px solid #eee;">Value</td>
                    <td style="padding: 8px; border-bottom: 1px solid #eee;">{value:.2f} {unit}</td>
                </tr>
                <tr>
                    <td style="padding: 8px; font-weight: bold;">Confidence</td>
                    <td style="padding: 8px;">{confidence:.1%}</td>
                </tr>
            </table>
            <p style="margin-top: 20px; color: #666; font-size: 12px;">
                Campus Digital Twin — Automated Anomaly Alert
            </p>
        </div>
    </body>
    </html>
    """

    msg.attach(MIMEText(html, "html"))
    return msg


# ---------------------------------------------------------------------
# Send function — safe, never crashes
# ---------------------------------------------------------------------
def send_anomaly_email(alert_data: dict):
    """Send an email alert for a detected anomaly. Silently fails on any error."""
    if not ENABLE_NOTIFICATIONS:
        return

    try:
        msg = _build_alert_email(alert_data)

        with smtplib.SMTP(SMTP_SERVER, SMTP_PORT, timeout=10) as server:
            server.starttls()
            server.login(SENDER_EMAIL, SENDER_PASSWORD)
            server.sendmail(SENDER_EMAIL, RECIPIENT_EMAILS, msg.as_string())

        logger.info(f"Alert email sent for {alert_data.get('building_id')}/{alert_data.get('meter_type')}")

    except Exception as e:
        logger.error(f"Failed to send alert email: {type(e).__name__}: {e}")
