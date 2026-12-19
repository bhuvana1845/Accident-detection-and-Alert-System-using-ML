"""Train the custom CNN or MobileNetV2:  python train.py --model cnn|mobilenet"""
import argparse
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers, models
from config import *


def load_data():
    kw = dict(labels="inferred", label_mode="binary", class_names=CLASS_NAMES,
              validation_split=0.2, seed=SEED, image_size=IMAGE_SIZE, batch_size=BATCH_SIZE)
    train = tf.keras.utils.image_dataset_from_directory(DATASET_DIR, subset="training", **kw)
    val = tf.keras.utils.image_dataset_from_directory(DATASET_DIR, subset="validation", **kw)
    return train.prefetch(tf.data.AUTOTUNE), val.prefetch(tf.data.AUTOTUNE)


def augmentation():
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal"), layers.RandomRotation(0.08),
        layers.RandomZoom(0.1), layers.RandomContrast(0.1)], name="augmentation")


def build_cnn():
    m = models.Sequential([
        layers.Input(shape=(*IMAGE_SIZE, 3)),
        augmentation(),
        layers.Rescaling(1 / 255.0),
        layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Flatten(), layers.Dense(128, activation="relu"),
        layers.Dropout(0.4), layers.Dense(1, activation="sigmoid"),
    ], name="cnn")
    return m


def build_mobilenet():
    base = tf.keras.applications.MobileNetV2(weights="imagenet", include_top=False,
                                             input_shape=(*IMAGE_SIZE, 3))
    base.trainable = False
    inp = layers.Input(shape=(*IMAGE_SIZE, 3))
    x = augmentation()(inp)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return tf.keras.Model(inp, out, name="mobilenet")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "mobilenet"], default="cnn")
    name = ap.parse_args().model

    Path(MODEL_DIR).mkdir(exist_ok=True)
    train_ds, val_ds = load_data()
    model = build_cnn() if name == "cnn" else build_mobilenet()
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.summary()

    path = f"{MODEL_DIR}/{name}.keras"
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=[
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(path, monitor="val_loss", save_best_only=True)])
    print("Saved", path)
