"""Train baseline CNN or fine-tune EfficientNet-B0, with imbalance fixes.
Example: python -m ml.train --model efficientnet --class-weight --augment --label-smoothing 0.1
"""
import argparse, json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras import layers
from .common import LABELS, MODELS, REPORTS, SIZES
from .data import load_fer, class_weights

def build(kind, weights="imagenet"):
    if kind == "baseline":
        net = keras.Sequential([keras.Input((48, 48, 1))])
        for f in (32, 64, 128):
            net.add(layers.Conv2D(f, 3, padding="same", activation="relu"))
            net.add(layers.BatchNormalization())
            net.add(layers.MaxPooling2D())
            net.add(layers.Dropout(0.25))
        net.add(layers.Flatten())
        net.add(layers.Dense(256, activation="relu"))
        net.add(layers.Dropout(0.5))
        net.add(layers.Dense(len(LABELS), activation="softmax"))
        return net, None
    base = keras.applications.EfficientNetB0(include_top=False, weights=weights,
                                             input_shape=(224, 224, 3), pooling="avg")
    base.trainable = False
    inp = keras.Input((224, 224, 3))
    x = layers.Dropout(0.3)(base(inp, training=False))
    return keras.Model(inp, layers.Dense(len(LABELS), activation="softmax")(x)), base

def dataset(x, y, kind, batch, train=False, augment=False):
    ds = tf.data.Dataset.from_tensor_slices((x[..., None], keras.utils.to_categorical(y, len(LABELS))))
    if train:
        ds = ds.shuffle(len(x), seed=42)
    aug = keras.Sequential([layers.RandomFlip("horizontal"), layers.RandomRotation(0.05),
                            layers.RandomTranslation(0.08, 0.08), layers.RandomZoom(0.1)])
    def prep(img, lab):
        img = tf.cast(img, tf.float32)
        if kind == "baseline":
            return img / 255.0, lab
        img = tf.image.resize(img, (SIZES[kind],) * 2)
        return tf.image.grayscale_to_rgb(img), lab
    ds = ds.map(prep, num_parallel_calls=tf.data.AUTOTUNE).batch(batch)
    if train and augment:
        ds = ds.map(lambda a, b: (aug(a, training=True), b))
    return ds.prefetch(tf.data.AUTOTUNE)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(SIZES), required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--class-weight", action="store_true")
    p.add_argument("--augment", action="store_true")
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--ferplus", action="store_true")
    p.add_argument("--name")
    a = p.parse_args()
    keras.utils.set_random_seed(42)
    name = a.name or a.model
    data = load_fer(a.ferplus)
    train = dataset(*data["train"], a.model, a.batch, True, a.augment)
    val = dataset(*data["val"], a.model, a.batch)
    model, base = build(a.model)
    weights = class_weights(data["train"][1]) if a.class_weight else None
    path = MODELS / f"{name}.keras"
    best = keras.callbacks.ModelCheckpoint(str(path), monitor="val_loss", save_best_only=True)
    history = {}

    def fit(lr, epochs):
        model.compile(keras.optimizers.Adam(lr),
                      keras.losses.CategoricalCrossentropy(label_smoothing=a.label_smoothing),
                      metrics=["accuracy"])
        stop = keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)
        h = model.fit(train, validation_data=val, epochs=epochs, class_weight=weights,
                      callbacks=[best, stop, keras.callbacks.ReduceLROnPlateau(patience=3)])
        for k, v in h.history.items():
            history.setdefault(k, []).extend(map(float, v))

    fit(1e-3, a.epochs if base is None else min(5, a.epochs))
    if base is not None:  # stage 2: unfreeze the top of the backbone
        base.trainable = True
        for layer in base.layers[:-60]:
            layer.trainable = False
        fit(1e-5, a.epochs)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key in zip(axes, ["loss", "accuracy"]):
        ax.plot(history[key], label="train")
        ax.plot(history["val_" + key], label="validation")
        ax.set_title(key); ax.set_xlabel("epoch"); ax.legend()
    fig.tight_layout(); fig.savefig(REPORTS / f"{name}_curves.png")
    config = {**vars(a), "name": name}
    (REPORTS / f"{name}_config.json").write_text(json.dumps(config, indent=2))
    print("Saved", path)

if __name__ == "__main__":
    main()
