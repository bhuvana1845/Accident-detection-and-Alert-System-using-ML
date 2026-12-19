"""Emergency alerts through Twilio (SMS and/or voice call)."""
from twilio.rest import Client
from config import (TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM_NUMBER,
                    ALERT_TO_NUMBERS, ALERT_MODE)


def build_message(lat, lon, hospital, confidence):
    maps = f"https://www.google.com/maps/search/?api=1&query={lat},{lon}"
    return (f"ACCIDENT ALERT! Confidence {confidence*100:.0f}%. "
            f"Location: {lat:.5f},{lon:.5f} {maps} | "
            f"Nearest hospital: {hospital['name']} ({hospital['distance_km']:.1f} km), "
            f"Phone: {hospital['phone']}")


def send_alert(lat, lon, hospital, confidence, mode=ALERT_MODE):
    if not (TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN and TWILIO_FROM_NUMBER and ALERT_TO_NUMBERS):
        print("[alert] Twilio not configured - alert NOT sent.")
        print("[alert] Message would have been:", build_message(lat, lon, hospital, confidence))
        return False

    client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
    text = build_message(lat, lon, hospital, confidence)
    speech = (f"Emergency. An accident has been detected near latitude {lat:.3f}, longitude {lon:.3f}. "
              f"Nearest hospital is {hospital['name']}, {hospital['distance_km']:.1f} kilometres away.")
    ok = False
    for to in ALERT_TO_NUMBERS:
        try:
            if mode in ("sms", "both"):
                m = client.messages.create(body=text, from_=TWILIO_FROM_NUMBER, to=to)
                print(f"[alert] SMS sent to {to}: {m.sid}")
                ok = True
            if mode in ("call", "both"):
                c = client.calls.create(twiml=f"<Response><Say voice='alice'>{speech}</Say></Response>",
                                        from_=TWILIO_FROM_NUMBER, to=to)
                print(f"[alert] Call started to {to}: {c.sid}")
                ok = True
        except Exception as e:
            print(f"[alert] Failed for {to}: {e}")
    return ok
