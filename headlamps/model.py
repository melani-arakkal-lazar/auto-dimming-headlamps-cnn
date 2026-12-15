"""13-layer CNN that classifies a night-time road image as 'oncoming vehicle' or 'clear road'.

Layers: 3 x (Conv-Conv-MaxPool) feature blocks = 9 layers,
then Dropout, Flatten, Dense(128) + Dense(2, softmax) head = 4 layers.
"""
import tensorflow as tf
from tensorflow.keras import layers

CLASSES = ["clear", "oncoming"]


def build_cnn(input_shape=(128, 128, 3), num_classes=2):
    model = tf.keras.Sequential(name="headlamp_cnn")
    model.add(layers.Input(shape=input_shape))
    for filters in (32, 64, 128):
        model.add(layers.Conv2D(filters, 3, padding="same", activation="relu"))
        model.add(layers.Conv2D(filters, 3, padding="same", activation="relu"))
        model.add(layers.MaxPooling2D())
    model.add(layers.Dropout(0.4))
    model.add(layers.Flatten())
    model.add(layers.Dense(128, activation="relu"))
    model.add(layers.Dense(num_classes, activation="softmax"))
    return model
