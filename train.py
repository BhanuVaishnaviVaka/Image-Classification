"""CodeNova Task 4: Fashion-MNIST MLP baseline vs CNN.
Run: python train.py
GPU optional. Data downloaded by Keras automatically.
"""
import json
import random
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split

SEED = 42
tf.keras.utils.set_random_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
RESULTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

def load_data():
    (x_train_full, y_train_full), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_full, y_train_full, test_size=10000, random_state=SEED,
        stratify=y_train_full
    )
    def prep(images):
        return images.astype("float32")[..., np.newaxis] / 255.0
    return (prep(x_train), y_train, prep(x_val), y_val,
            prep(x_test), y_test)

def baseline_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax"),
    ], name="mlp_baseline")
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model

def cnn_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),
        tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(10, activation="softmax")
    ], name="fashion_cnn")
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model

def plot_history(history):
    for metric in ("accuracy", "loss"):
        plt.figure(figsize=(7, 4))
        plt.plot(history.history[metric], label="Train")
        plt.plot(history.history["val_" + metric], label="Validation")
        plt.xlabel("Epoch")
        plt.ylabel(metric.title())
        plt.title("CNN " + metric.title())
        plt.legend()
        plt.grid(alpha=.3)
        plt.tight_layout()
        plt.savefig(RESULTS / (metric + "_curve.png"), dpi=180)
        plt.close()

def save_predictions(x_test, y_test, predictions, predicted):
    rng = np.random.default_rng(SEED)
    indices = rng.choice(len(x_test), size=15, replace=False)
    fig, axs = plt.subplots(3, 5, figsize=(14, 9))
    for ax, i in zip(axs.flat, indices):
        ax.imshow(x_test[i, :, :, 0], cmap="gray")
        confidence = float(np.max(predictions[i])) * 100
        ax.set_title("True: {}\nPred: {} ({:.1f}%)".format(
            CLASSES[int(y_test[i])], CLASSES[int(predicted[i])], confidence
        ), fontsize=9, color=("green" if predicted[i] == y_test[i] else "red"))
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(RESULTS / "sample_predictions.png", dpi=180)
    plt.close(fig)

def main():
    x_train, y_train, x_val, y_val, x_test, y_test = load_data()
    baseline = baseline_model()
    baseline.fit(
        x_train, y_train, epochs=10, batch_size=64,
        validation_data=(x_val, y_val),
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss",
                   patience=3, restore_best_weights=True)]
    )
    cnn = cnn_model()
    history = cnn.fit(
        x_train, y_train, epochs=20, batch_size=64,
        validation_data=(x_val, y_val),
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss",
                   patience=4, restore_best_weights=True)]
    )
    plot_history(history)
    baseline_loss, baseline_acc = baseline.evaluate(x_test, y_test, verbose=0)
    cnn_loss, cnn_acc = cnn.evaluate(x_test, y_test, verbose=0)
    comparison = pd.DataFrame([
        {"model": "MLP", "test_accuracy": float(baseline_acc), "test_loss": float(baseline_loss)},
        {"model": "CNN", "test_accuracy": float(cnn_acc), "test_loss": float(cnn_loss)},
    ])
    comparison.to_csv(RESULTS / "model_comparison.csv", index=False)
    plt.figure(figsize=(6, 4))
    plt.bar(comparison["model"], comparison["test_accuracy"])
    plt.ylim(0, 1)
    plt.ylabel("Test accuracy")
    plt.tight_layout()
    plt.savefig(RESULTS / "model_comparison.png", dpi=180)
    plt.close()
    probabilities = cnn.predict(x_test, verbose=0)
    predicted = probabilities.argmax(axis=1)
    report = classification_report(y_test, predicted, labels=list(range(10)),
                                   target_names=CLASSES, output_dict=True,
                                   zero_division=0)
    pd.DataFrame(report).T.to_csv(RESULTS / "classification_report.csv")
    ConfusionMatrixDisplay(
        confusion_matrix(y_test, predicted, labels=list(range(10))),
        display_labels=CLASSES
    ).plot(cmap="Blues", xticks_rotation=45, values_format="d")
    plt.title("CNN Confusion Matrix")
    plt.tight_layout()
    plt.savefig(RESULTS / "confusion_matrix.png", dpi=180)
    plt.close()
    pd.DataFrame({
        "index": np.arange(len(y_test)),
        "true_label": [CLASSES[int(i)] for i in y_test],
        "predicted_label": [CLASSES[int(i)] for i in predicted],
        "confidence": probabilities.max(axis=1),
        "correct": predicted == y_test,
    }).to_csv(RESULTS / "prediction_logs.csv", index=False)
    save_predictions(x_test, y_test, probabilities, predicted)
    cnn.save(MODELS / "fashion_cnn.keras")
    baseline.save(MODELS / "baseline_mlp.keras")
    with (MODELS / "class_names.json").open("w") as f:
        json.dump(CLASSES, f, indent=2)
    metrics = {"mlp_test_accuracy": float(baseline_acc),
               "cnn_test_accuracy": float(cnn_acc),
               "cnn_macro_f1": float(report["macro avg"]["f1-score"]),
               "cnn_training_epochs": len(history.history["loss"])}
    with (RESULTS / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    print("Finished. Verified test metrics:", json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
