"""OpenCV preprocessing + augmentation (used for inference and for optional offline augmentation)."""
import random
import cv2
import numpy as np
from config import IMAGE_SIZE


def preprocess_frame(frame_bgr):
    """BGR frame from OpenCV -> (1, 224, 224, 3) float32 RGB in 0-255.
    Models contain their own rescaling, so we must NOT divide by 255 here."""
    img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)   # training used RGB
    img = cv2.resize(img, IMAGE_SIZE)
    return np.expand_dims(img.astype(np.float32), axis=0)


def augment_image(img):
    """Simple OpenCV augmentation: flip, small rotation, brightness."""
    if random.random() < 0.5:
        img = cv2.flip(img, 1)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-10, 10), 1.0)
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    return cv2.convertScaleAbs(img, alpha=random.uniform(0.8, 1.2), beta=random.randint(-20, 20))


def augment_folder(src, dst, copies=2):
    """Offline augmentation: python preprocess.py dataset/accident dataset/accident"""
    import os
    os.makedirs(dst, exist_ok=True)
    for name in os.listdir(src):
        img = cv2.imread(os.path.join(src, name))
        if img is None:
            continue
        for i in range(copies):
            cv2.imwrite(os.path.join(dst, f"aug{i}_{name}"), augment_image(img))


if __name__ == "__main__":
    import sys
    augment_folder(sys.argv[1], sys.argv[2])
