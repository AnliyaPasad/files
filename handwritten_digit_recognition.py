"""
============================================================
  HANDWRITTEN DIGIT RECOGNITION USING CNN
  Roll No : 711524CS006 | Batch: 41
  3rd Year Project — AI/ML
  Dataset : MNIST | Libraries: TensorFlow, Keras, PyTorch
============================================================
"""

# ─────────────────────────────────────────────
# SECTION 1: IMPORTS
# ─────────────────────────────────────────────
import numpy as np
import matplotlib.pyplot as plt
import os

# TensorFlow / Keras
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

print("TensorFlow version:", tf.__version__)
print("PyTorch version:", torch.__version__)


# ─────────────────────────────────────────────
# SECTION 2: LOAD & PREPROCESS MNIST DATASET
# ─────────────────────────────────────────────
def load_and_preprocess():
    """Load MNIST and preprocess for CNN input."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    # Normalize pixel values to [0, 1]
    x_train = x_train.astype("float32") / 255.0
    x_test  = x_test.astype("float32")  / 255.0

    # Reshape to (samples, height, width, channels)
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test  = x_test.reshape(-1, 28, 28, 1)

    # One-hot encode labels
    y_train_cat = to_categorical(y_train, 10)
    y_test_cat  = to_categorical(y_test,  10)

    print(f"Training samples : {x_train.shape[0]}")
    print(f"Testing  samples : {x_test.shape[0]}")
    print(f"Input shape      : {x_train.shape[1:]}")

    return x_train, y_train, y_train_cat, x_test, y_test, y_test_cat


# ─────────────────────────────────────────────
# SECTION 3: VISUALIZE SAMPLE IMAGES
# ─────────────────────────────────────────────
def visualize_samples(x_train, y_train):
    """Display a grid of 25 sample MNIST images."""
    plt.figure(figsize=(10, 10))
    for i in range(25):
        plt.subplot(5, 5, i + 1)
        plt.imshow(x_train[i].reshape(28, 28), cmap="gray")
        plt.title(f"Label: {y_train[i]}", fontsize=9)
        plt.axis("off")
    plt.suptitle("MNIST Sample Images", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("mnist_samples.png", dpi=150)
    plt.show()
    print("Saved: mnist_samples.png")


# ─────────────────────────────────────────────
# SECTION 4: MODEL A — SIMPLE CNN (Keras)
# ─────────────────────────────────────────────
def build_simple_cnn():
    """
    Simple CNN Architecture:
      Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Flatten → Dense(128) → Output
    """
    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),

        # Block 1
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        # Block 2
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        # Classifier Head
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(10, activation="softmax")
    ], name="Simple_CNN")

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.summary()
    return model


# ─────────────────────────────────────────────
# SECTION 5: MODEL B — DEEP CNN (Keras)
# ─────────────────────────────────────────────
def build_deep_cnn():
    """
    Deep CNN Architecture:
      3 Conv blocks with BatchNorm + Dropout, then Dense layers.
      Deeper feature extraction for higher accuracy.
    """
    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),

        # Block 1
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 3
        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.Dropout(0.25),

        # Classifier Head
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(10, activation="softmax")
    ], name="Deep_CNN")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.summary()
    return model


# ─────────────────────────────────────────────
# SECTION 6: TRAIN KERAS MODEL
# ─────────────────────────────────────────────
def train_keras_model(model, x_train, y_train_cat, x_test, y_test_cat, epochs=15):
    """Train a Keras model with early stopping and LR scheduling."""
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6)
    ]
    history = model.fit(
        x_train, y_train_cat,
        epochs=epochs,
        batch_size=64,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1
    )
    test_loss, test_acc = model.evaluate(x_test, y_test_cat, verbose=0)
    print(f"\n{model.name} — Test Accuracy: {test_acc * 100:.2f}%  |  Test Loss: {test_loss:.4f}")
    return history, test_acc


# ─────────────────────────────────────────────
# SECTION 7: PLOT TRAINING HISTORY
# ─────────────────────────────────────────────
def plot_history(history, model_name):
    """Plot accuracy and loss curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"{model_name} — Training History", fontsize=13, fontweight="bold")

    ax1.plot(history.history["accuracy"],     label="Train Accuracy")
    ax1.plot(history.history["val_accuracy"], label="Val Accuracy")
    ax1.set_title("Accuracy"); ax1.set_xlabel("Epoch"); ax1.legend()

    ax2.plot(history.history["loss"],     label="Train Loss")
    ax2.plot(history.history["val_loss"], label="Val Loss")
    ax2.set_title("Loss"); ax2.set_xlabel("Epoch"); ax2.legend()

    plt.tight_layout()
    fname = f"{model_name.replace(' ', '_')}_history.png"
    plt.savefig(fname, dpi=150)
    plt.show()
    print(f"Saved: {fname}")


# ─────────────────────────────────────────────
# SECTION 8: CONFUSION MATRIX
# ─────────────────────────────────────────────
def plot_confusion_matrix(model, x_test, y_test, model_name):
    """Compute and plot confusion matrix."""
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

    y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(9, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(range(10)))
    disp.plot(ax=ax, colorbar=True, cmap="Blues")
    ax.set_title(f"{model_name} — Confusion Matrix", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fname = f"{model_name.replace(' ', '_')}_cm.png"
    plt.savefig(fname, dpi=150)
    plt.show()
    print(f"Saved: {fname}")


# ─────────────────────────────────────────────
# SECTION 9: PYTORCH CNN MODEL
# ─────────────────────────────────────────────
class PyTorchCNN(nn.Module):
    """
    PyTorch CNN for MNIST digit recognition.
    Architecture: 2 Conv blocks → FC layers → Softmax output.
    """
    def __init__(self):
        super(PyTorchCNN, self).__init__()
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.classifier(x)
        return x


def train_pytorch_model(x_train, y_train, x_test, y_test, epochs=10):
    """Train the PyTorch CNN on MNIST."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nPyTorch using device: {device}")

    # Convert numpy → torch tensors
    X_tr = torch.tensor(x_train.reshape(-1, 1, 28, 28), dtype=torch.float32)
    Y_tr = torch.tensor(y_train, dtype=torch.long)
    X_te = torch.tensor(x_test.reshape(-1, 1, 28, 28),  dtype=torch.float32)
    Y_te = torch.tensor(y_test,  dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_tr, Y_tr), batch_size=64, shuffle=True)
    test_loader  = DataLoader(TensorDataset(X_te, Y_te), batch_size=256)

    model     = PyTorchCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    train_accs, val_accs = [], []

    for epoch in range(1, epochs + 1):
        model.train()
        correct, total = 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out  = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            preds    = out.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total   += yb.size(0)
        scheduler.step()

        # Validation
        model.eval()
        v_correct, v_total = 0, 0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                v_correct += (out.argmax(dim=1) == yb).sum().item()
                v_total   += yb.size(0)

        t_acc = correct   / total   * 100
        v_acc = v_correct / v_total * 100
        train_accs.append(t_acc)
        val_accs.append(v_acc)
        print(f"Epoch {epoch:2d}/{epochs} — Train Acc: {t_acc:.2f}%  |  Val Acc: {v_acc:.2f}%")

    print(f"\nPyTorch CNN — Final Test Accuracy: {val_accs[-1]:.2f}%")

    # Plot
    plt.figure(figsize=(7, 4))
    plt.plot(range(1, epochs + 1), train_accs, label="Train Accuracy", marker="o")
    plt.plot(range(1, epochs + 1), val_accs,   label="Val Accuracy",   marker="s")
    plt.title("PyTorch CNN — Accuracy", fontweight="bold")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy (%)"); plt.legend()
    plt.tight_layout()
    plt.savefig("pytorch_cnn_accuracy.png", dpi=150)
    plt.show()
    print("Saved: pytorch_cnn_accuracy.png")

    return model, val_accs[-1]


# ─────────────────────────────────────────────
# SECTION 10: PREDICT & DISPLAY RESULTS
# ─────────────────────────────────────────────
def predict_and_display(model, x_test, y_test, model_name, n=10):
    """Show n test predictions with true vs predicted labels."""
    indices = np.random.choice(len(x_test), n, replace=False)
    samples = x_test[indices]
    preds   = np.argmax(model.predict(samples, verbose=0), axis=1)
    true    = y_test[indices]

    plt.figure(figsize=(15, 3))
    for i in range(n):
        plt.subplot(1, n, i + 1)
        plt.imshow(samples[i].reshape(28, 28), cmap="gray")
        color = "green" if preds[i] == true[i] else "red"
        plt.title(f"P:{preds[i]}\nT:{true[i]}", fontsize=8, color=color)
        plt.axis("off")
    plt.suptitle(f"{model_name} — Predictions (Green=Correct, Red=Wrong)",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    fname = f"{model_name.replace(' ', '_')}_predictions.png"
    plt.savefig(fname, dpi=150)
    plt.show()
    print(f"Saved: {fname}")


# ─────────────────────────────────────────────
# SECTION 11: COMPARE MODELS
# ─────────────────────────────────────────────
def compare_models(results: dict):
    """Bar chart comparing test accuracy across models."""
    names = list(results.keys())
    accs  = [results[n] * 100 for n in names]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(names, accs, color=["#4A90E2", "#E25C4A", "#50C878"], edgecolor="black")
    for bar, acc in zip(bars, accs):
        plt.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() - 1.5,
                 f"{acc:.2f}%", ha="center", va="top",
                 fontsize=11, fontweight="bold", color="white")
    plt.ylim(95, 100)
    plt.title("Model Comparison — Test Accuracy", fontsize=13, fontweight="bold")
    plt.ylabel("Accuracy (%)")
    plt.tight_layout()
    plt.savefig("model_comparison.png", dpi=150)
    plt.show()
    print("Saved: model_comparison.png")


# ─────────────────────────────────────────────
# MAIN EXECUTION
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  HANDWRITTEN DIGIT RECOGNITION — MNIST")
    print("  Roll No: 711524CS006 | Batch: 41")
    print("=" * 60 + "\n")

    # ── Load Data ──────────────────────────────
    x_train, y_train, y_train_cat, x_test, y_test, y_test_cat = load_and_preprocess()
    visualize_samples(x_train, y_train)

    results = {}

    # ── Model A: Simple CNN (Keras) ─────────────
    print("\n[1/3] Training Simple CNN (Keras/TensorFlow)...")
    simple_cnn = build_simple_cnn()
    hist_s, acc_s = train_keras_model(simple_cnn, x_train, y_train_cat, x_test, y_test_cat, epochs=15)
    plot_history(hist_s, "Simple CNN")
    predict_and_display(simple_cnn, x_test, y_test, "Simple CNN")
    plot_confusion_matrix(simple_cnn, x_test, y_test, "Simple CNN")
    results["Simple CNN (Keras)"] = acc_s

    # ── Model B: Deep CNN (Keras) ──────────────
    print("\n[2/3] Training Deep CNN (Keras/TensorFlow)...")
    deep_cnn = build_deep_cnn()
    hist_d, acc_d = train_keras_model(deep_cnn, x_train, y_train_cat, x_test, y_test_cat, epochs=20)
    plot_history(hist_d, "Deep CNN")
    predict_and_display(deep_cnn, x_test, y_test, "Deep CNN")
    plot_confusion_matrix(deep_cnn, x_test, y_test, "Deep CNN")
    results["Deep CNN (Keras)"] = acc_d

    # ── Model C: PyTorch CNN ────────────────────
    print("\n[3/3] Training CNN (PyTorch)...")
    pt_model, acc_pt = train_pytorch_model(x_train, y_train, x_test, y_test, epochs=10)
    results["CNN (PyTorch)"] = acc_pt / 100  # normalize to 0–1

    # ── Save Keras Models ───────────────────────
    simple_cnn.save("simple_cnn_mnist.h5")
    deep_cnn.save("deep_cnn_mnist.h5")
    torch.save(pt_model.state_dict(), "pytorch_cnn_mnist.pth")
    print("\nModels saved: simple_cnn_mnist.h5 | deep_cnn_mnist.h5 | pytorch_cnn_mnist.pth")

    # ── Final Comparison ────────────────────────
    compare_models(results)

    print("\n" + "=" * 60)
    print("  PROJECT COMPLETE")
    print(f"  Simple CNN Accuracy : {results['Simple CNN (Keras)'] * 100:.2f}%")
    print(f"  Deep   CNN Accuracy : {results['Deep CNN (Keras)'] * 100:.2f}%")
    print(f"  PyTorch CNN Accuracy: {results['CNN (PyTorch)'] * 100:.2f}%")
    print("=" * 60)
