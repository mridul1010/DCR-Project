# train_mnist_to_folder.py
import numpy as np
import tensorflow as tf
from pathlib import Path
import os

# ---------- Change this to your target folder ----------
PROJECT_DIR = Path(r"C:\Users\TANISH\Desktop\new minor\py-server").resolve()
PROJECT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = PROJECT_DIR / "model.keras"
LABEL_MAP_PATH = PROJECT_DIR / "label_map.npy"
# -------------------------------------------------------

def get_mnist_data():
    # load (will download if necessary)
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    return (x_train, y_train), (x_test, y_test)

def build_model():
    model = tf.keras.models.Sequential([
        tf.keras.layers.Flatten(input_shape=(28, 28)),
        tf.keras.layers.Dense(512, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(10, activation="softmax")
    ])
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model

def train_model(x_train, y_train, x_test, y_test, epochs=8):
    # normalize
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    model = build_model()

    class StopAtHighAcc(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            if logs and logs.get("accuracy") is not None and logs.get("accuracy") > 0.995:
                print("Reached target accuracy, stopping early.")
                self.model.stop_training = True

    model.fit(x_train, y_train, epochs=epochs, batch_size=128,
              validation_data=(x_test, y_test), callbacks=[StopAtHighAcc()])
    return model

def main():
    print("Project folder:", PROJECT_DIR)
    model = None
    if MODEL_PATH.exists():
        try:
            model = tf.keras.models.load_model(str(MODEL_PATH))
            print("Loaded existing model from:", MODEL_PATH)
        except Exception as e:
            print("Failed to load existing model:", e)
            model = None

    if model is None:
        print("Loading MNIST data...")
        (x_train, y_train), (x_test, y_test) = get_mnist_data()
        print("Training model (this may take a few minutes)...")
        model = train_model(x_train, y_train, x_test, y_test, epochs=8)
        print("Training finished. Saving model to:", MODEL_PATH)
        model.save(str(MODEL_PATH))
        # save label map 0..9
        labels = np.array([str(i) for i in range(10)], dtype=object)
        np.save(str(LABEL_MAP_PATH), labels)
        print("Saved label map to:", LABEL_MAP_PATH)
    else:
        # ensure label_map exists
        if not LABEL_MAP_PATH.exists():
            labels = np.array([str(i) for i in range(10)], dtype=object)
            np.save(str(LABEL_MAP_PATH), labels)
            print("Wrote missing label map to:", LABEL_MAP_PATH)

    print("Done. Model and label_map are in:", PROJECT_DIR)

if __name__ == "__main__":
    main()
