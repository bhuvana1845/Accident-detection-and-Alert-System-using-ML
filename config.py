import os

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = int(os.getenv("EPOCHS", "15"))
SEED = 42

# dataset/accident/*.jpg  and  dataset/no_accident/*.jpg
DATASET_DIR = os.getenv("DATASET_DIR", "dataset")
MODEL_DIR = os.getenv("MODEL_DIR", "models")
HOSPITAL_DB = os.getenv("HOSPITAL_DB", "hospitals.db")

# Label convention (alphabetical order, same as Keras folder inference):
#   0 = accident, 1 = no_accident  ->  accident_prob = 1 - sigmoid_output
CLASS_NAMES = ["accident", "no_accident"]
ACCIDENT_THRESHOLD = float(os.getenv("ACCIDENT_THRESHOLD", "0.60"))

# Default (demo) location - used when no GPS is supplied
DEFAULT_LAT = float(os.getenv("ACCIDENT_LAT", "12.9719"))
DEFAULT_LON = float(os.getenv("ACCIDENT_LNG", "77.5937"))

# Twilio (set as environment variables, never hard-code)
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID", "")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN", "")
TWILIO_FROM_NUMBER = os.getenv("TWILIO_FROM_NUMBER", "")      # e.g. +1415XXXXXXX
ALERT_TO_NUMBERS = [n.strip() for n in os.getenv("ALERT_TO_NUMBERS", "").split(",") if n.strip()]
ALERT_MODE = os.getenv("ALERT_MODE", "sms")                    # sms | call | both
