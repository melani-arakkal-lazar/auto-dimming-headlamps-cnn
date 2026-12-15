"""Train the CNN on a folder of labelled night-time road images:

    data/
      clear/      images without oncoming vehicles
      oncoming/   images with oncoming headlights

    python train.py --data data --epochs 25
"""
import argparse

import matplotlib.pyplot as plt
import tensorflow as tf

from headlamps.model import CLASSES, build_cnn


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--img-size", type=int, default=128)
    p.add_argument("--out", default="headlamp_cnn.keras")
    args = p.parse_args()
    size = (args.img_size, args.img_size)

    common = dict(directory=args.data, validation_split=0.2, seed=42, image_size=size,
                  batch_size=32, class_names=CLASSES, label_mode="categorical")
    train = tf.keras.utils.image_dataset_from_directory(subset="training", **common)
    val = tf.keras.utils.image_dataset_from_directory(subset="validation", **common)

    augment = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomBrightness(0.2),
        tf.keras.layers.RandomZoom(0.1),
    ])
    norm = lambda x, y: (x / 255.0, y)
    train = train.map(lambda x, y: (augment(x, training=True), y)).map(norm).prefetch(tf.data.AUTOTUNE)
    val = val.map(norm).prefetch(tf.data.AUTOTUNE)

    model = build_cnn(size + (3,))
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(train, validation_data=val, epochs=args.epochs, callbacks=[
        tf.keras.callbacks.ModelCheckpoint(args.out, monitor="val_accuracy", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
    ])

    plt.plot(history.history["accuracy"], label="train")
    plt.plot(history.history["val_accuracy"], label="validation")
    plt.xlabel("epoch"); plt.ylabel("accuracy"); plt.legend(); plt.title("Training accuracy")
    plt.savefig("accuracy.png", dpi=120)
    print(f"Best validation accuracy: {max(history.history['val_accuracy']):.4f}")


if __name__ == "__main__":
    main()
