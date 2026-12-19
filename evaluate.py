"""Accuracy, precision, recall, F1 + confusion matrix for every model in models/."""
from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay)
from config import *

val = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR, labels="inferred", label_mode="binary", class_names=CLASS_NAMES,
    validation_split=0.2, subset="validation", seed=SEED,
    image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, shuffle=False)

y_true = np.concatenate([y.numpy().ravel() for _, y in val]).astype(int)

print(f"{'model':<12}{'acc':>8}{'prec':>8}{'recall':>8}{'f1':>8}")
for path in sorted(Path(MODEL_DIR).glob("*.keras")):
    model = tf.keras.models.load_model(path)
    prob = model.predict(val, verbose=0).ravel()
    # Report metrics with ACCIDENT as the positive class
    y_t = (y_true == 0).astype(int)
    y_p = ((1 - prob) >= 0.5).astype(int)
    print(f"{path.stem:<12}{accuracy_score(y_t, y_p):8.3f}{precision_score(y_t, y_p, zero_division=0):8.3f}"
          f"{recall_score(y_t, y_p, zero_division=0):8.3f}{f1_score(y_t, y_p, zero_division=0):8.3f}")
    cm = confusion_matrix(y_t, y_p)
    ConfusionMatrixDisplay(cm, display_labels=["Non-Accident", "Accident"]).plot(cmap="Blues")
    plt.title(f"Confusion Matrix - {path.stem}")
    plt.savefig(f"confusion_{path.stem}.png", dpi=150, bbox_inches="tight")
    plt.close()
