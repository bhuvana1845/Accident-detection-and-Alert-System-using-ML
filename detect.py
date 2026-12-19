"""Detect accidents in an image, video file or webcam, then locate hospital + alert.

  python detect.py --source test.jpg
  python detect.py --source crash.mp4 --model mobilenet --lat 12.97 --lon 77.59
  python detect.py --source 0            (webcam, press q to quit)
"""
import argparse
import os
import time
import cv2
import tensorflow as tf
from config import *
from preprocess import preprocess_frame
from hospital import find_nearest_hospital
from alert import send_alert

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
CONSECUTIVE_NEEDED = 3      # video: frames in a row before alerting (reduces false alarms)
COOLDOWN_SEC = 300          # video: minimum gap between alerts


def accident_probability(model, frame):
    return 1.0 - float(model.predict(preprocess_frame(frame), verbose=0)[0][0])


def trigger_alert(lat, lon, conf, send):
    hospital = find_nearest_hospital(lat, lon)
    print(f"Accident! conf={conf:.2f} | nearest hospital: {hospital['name']} ({hospital['distance_km']:.2f} km)")
    if send:
        send_alert(lat, lon, hospital, conf)


def draw(frame, is_acc, conf):
    text = f"{'ACCIDENT' if is_acc else 'NON-ACCIDENT'} ({conf*100:.1f}%)"
    cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (0, 0, 255) if is_acc else (0, 200, 0), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--model", choices=["cnn", "mobilenet"], default="mobilenet")
    ap.add_argument("--lat", type=float, default=DEFAULT_LAT)
    ap.add_argument("--lon", type=float, default=DEFAULT_LON)
    ap.add_argument("--no-alert", action="store_true", help="detect only, do not send Twilio alerts")
    a = ap.parse_args()

    model = tf.keras.models.load_model(f"{MODEL_DIR}/{a.model}.keras")
    send = not a.no_alert

    # ---- single image ----
    if a.source.lower().endswith(IMG_EXT):
        frame = cv2.imread(a.source)
        if frame is None:
            raise SystemExit("Cannot read image.")
        conf = accident_probability(model, frame)
        is_acc = conf >= ACCIDENT_THRESHOLD
        print(f"{a.source}: {'ACCIDENT' if is_acc else 'NON-ACCIDENT'} ({conf:.2f})")
        if is_acc:
            trigger_alert(a.lat, a.lon, conf, send)
        else:
            print("No action.")
        draw(frame, is_acc, conf if is_acc else 1 - conf)
        cv2.imshow("Accident Detection", frame)
        cv2.waitKey(0)
        return

    # ---- video file / webcam ----
    cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
    if not cap.isOpened():
        raise SystemExit("Cannot open video source.")
    streak, last_alert = 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        conf = accident_probability(model, frame)
        is_acc = conf >= ACCIDENT_THRESHOLD
        streak = streak + 1 if is_acc else 0
        if streak >= CONSECUTIVE_NEEDED and time.time() - last_alert > COOLDOWN_SEC:
            trigger_alert(a.lat, a.lon, conf, send)
            last_alert = time.time()
        draw(frame, is_acc, conf if is_acc else 1 - conf)
        cv2.imshow("Accident Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
