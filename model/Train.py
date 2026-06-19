"""
Brain Tumor Detector — Model Training
======================================
Uses VGG16 transfer learning to classify MRI scans as tumor / no tumor.

Usage:
    python model/train.py

Requirements:
    - dataset/yes/  → MRI images WITH tumor
    - dataset/no/   → MRI images WITHOUT tumor

Output:
    - model/brain_tumor_model.h5   (best weights)
    - model/training_history.png   (accuracy & loss curves)
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving plots
import matplotlib.pyplot as plt

# ── Make sure project root is on the path ────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.preprocess import load_dataset

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG16
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)

# ── Config ────────────────────────────────────────────────────────────────────
DATASET_DIR  = os.path.join(ROOT, "dataset")
MODEL_PATH   = os.path.join(ROOT, "model", "brain_tumor_model.h5")
HISTORY_PATH = os.path.join(ROOT, "model", "training_history.png")
IMG_SIZE     = 224
BATCH_SIZE   = 32
EPOCHS       = 30
RANDOM_SEED  = 42


# ── 1. Load data ──────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  Brain Tumor Detector — Training")
print("="*55)

X, y = load_dataset(DATASET_DIR)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=RANDOM_SEED,
    stratify=y,
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train,
    test_size=0.15,
    random_state=RANDOM_SEED,
    stratify=y_train,
)

print(f"\nSplit  →  train: {len(X_train)}  |  val: {len(X_val)}  |  test: {len(X_test)}")


# ── 2. Data augmentation ──────────────────────────────────────────────────────
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.1),
], name="augmentation")


# ── 3. Build model (VGG16 + custom head) ─────────────────────────────────────
print("\nBuilding model ...")

base_model = VGG16(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
)
base_model.trainable = False  # freeze base initially

inputs  = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x       = data_augmentation(inputs)
x       = base_model(x, training=False)
x       = layers.GlobalAveragePooling2D()(x)
x       = layers.Dense(256, activation="relu")(x)
x       = layers.Dropout(0.5)(x)
x       = layers.Dense(64, activation="relu")(x)
x       = layers.Dropout(0.3)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)

model = models.Model(inputs, outputs, name="BrainTumorDetector")

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="binary_crossentropy",
    metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
)

model.summary()


# ── 4. Callbacks ──────────────────────────────────────────────────────────────
callbacks = [
    ModelCheckpoint(
        MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1,
    ),
    EarlyStopping(
        monitor="val_accuracy",
        patience=8,
        restore_best_weights=True,
        verbose=1,
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=1e-7,
        verbose=1,
    ),
]


# ── 5. Phase 1 — train head only ──────────────────────────────────────────────
print("\n[Phase 1] Training classification head ...")

history1 = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=15,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1,
)


# ── 6. Phase 2 — fine-tune top VGG16 blocks ──────────────────────────────────
print("\n[Phase 2] Fine-tuning top VGG16 layers ...")

base_model.trainable = True
# Freeze all layers except the last two conv blocks
for layer in base_model.layers[:-8]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="binary_crossentropy",
    metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
)

history2 = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1,
)


# ── 7. Evaluate ───────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  Evaluation on held-out test set")
print("="*55)

loss, acc, auc = model.evaluate(X_test, y_test, verbose=0)
print(f"  Loss     : {loss:.4f}")
print(f"  Accuracy : {acc:.2%}")
print(f"  AUC      : {auc:.4f}")

y_pred = (model.predict(X_test, verbose=0) > 0.5).astype(int).flatten()
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["No Tumor", "Tumor"]))

print("\nConfusion Matrix (rows=actual, cols=predicted):")
print(confusion_matrix(y_test, y_pred))


# ── 8. Plot training curves ───────────────────────────────────────────────────
def combine(h1, h2, key):
    v1 = h1.history.get(key, [])
    v2 = h2.history.get(key, [])
    return v1 + v2

epochs_range = range(1, len(combine(history1, history2, "accuracy")) + 1)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle("Brain Tumor Detector — Training History", fontsize=14)

for ax, (metric, val_metric, title) in zip(axes, [
    ("accuracy",     "val_accuracy",     "Accuracy"),
    ("loss",         "val_loss",         "Loss"),
    ("auc",          "val_auc",          "AUC"),
]):
    ax.plot(epochs_range, combine(history1, history2, metric),     label="Train")
    ax.plot(epochs_range, combine(history1, history2, val_metric), label="Val", linestyle="--")
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(HISTORY_PATH, dpi=120)
print(f"\nTraining curves saved → {HISTORY_PATH}")
print(f"Model saved           → {MODEL_PATH}")
print("\nDone! Run the app with:  streamlit run app.py")