"""Training and evaluation script for the ECG Heartbeat LSTM classifier."""

import argparse
import json
import os
import random
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import Conv1D, Dense, Dropout, Input, LSTM, MaxPooling1D
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = os.path.join(BASE_DIR, "data")
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "ecg_rnn_model.h5")
DEFAULT_METRICS_PATH = os.path.join(BASE_DIR, "training_metrics.json")

DATASET_FILES = (
    "mitbih_train.csv",
    "mitbih_test.csv",
    "ptbdb_normal.csv",
    "ptbdb_abnormal.csv",
)


def set_seeds(seed: int) -> None:
    """Set random seeds for reproducible preprocessing and model initialization."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_and_preprocess_data(
    data_dir: str = DEFAULT_DATA_DIR,
    val_split: float = 0.2,
    seed: int = 42,
):
    """Load MIT-BIH and PTB ECG datasets and return stratified train/val splits."""
    missing = [
        fname
        for fname in DATASET_FILES
        if not os.path.isfile(os.path.join(data_dir, fname))
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing dataset file(s) in '{data_dir}': {', '.join(missing)}.\n"
            "Download the Kaggle ECG Heartbeat Categorization Dataset "
            "(shayanfazeli/heartbeat) and place the CSV files in 'data/'."
        )

    frames = [
        pd.read_csv(os.path.join(data_dir, fname), header=None, dtype=np.float32)
        for fname in DATASET_FILES
    ]
    data = pd.concat(frames, axis=0, ignore_index=True)
    data = data.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    X = data.iloc[:, :-1].to_numpy(dtype=np.float32)
    y_raw = data.iloc[:, -1].to_numpy(dtype=np.float32)
    y = np.where(y_raw == 0.0, 0, 1).astype(np.int32)

    X = X.reshape((X.shape[0], X.shape[1], 1))

    return train_test_split(
        X, y, test_size=val_split, random_state=seed, stratify=y
    )


def build_lstm_model(n_timesteps: int = 187, learning_rate: float = 1e-3) -> Sequential:
    """Build the Conv1D + two-layer LSTM binary classification model."""
    model = Sequential(
        [
            Input(shape=(n_timesteps, 1)),
            Conv1D(64, kernel_size=5, padding="same", activation="relu"),
            MaxPooling1D(pool_size=2),
            Conv1D(64, kernel_size=3, padding="same", activation="relu"),
            MaxPooling1D(pool_size=2),
            LSTM(128, return_sequences=True),
            Dropout(0.2),
            LSTM(64),
            Dropout(0.2),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def evaluate_model(model: Sequential, X_val: np.ndarray, y_val: np.ndarray, batch_size: int):
    """Compute binary classification metrics on the validation set."""
    y_prob = model.predict(X_val, batch_size=batch_size, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(np.int32)

    cm = confusion_matrix(y_val, y_pred)
    metrics = {
        "validation_samples": int(len(y_val)),
        "accuracy": float(accuracy_score(y_val, y_pred)),
        "precision": float(precision_score(y_val, y_pred, zero_division=0)),
        "recall": float(recall_score(y_val, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_val, y_pred, zero_division=0)),
        "confusion_matrix": cm.tolist(),
    }

    print("\nValidation Classification Report (0=Normal, 1=Abnormal):")
    print(classification_report(y_val, y_pred, target_names=["Normal", "Abnormal"], digits=4))
    print("Confusion Matrix [[TN, FP], [FN, TP]]:")
    print(cm)
    return metrics


def train(args: argparse.Namespace) -> None:
    """Run data loading, training, evaluation, and artifact saving."""
    set_seeds(args.seed)

    print(f"Loading dataset from: {args.data_dir}")
    X_train, X_val, y_train, y_val = load_and_preprocess_data(
        data_dir=args.data_dir,
        val_split=args.val_split,
        seed=args.seed,
    )
    print(
        f"Dataset ready -> Train: {X_train.shape[0]} samples, "
        f"Val: {X_val.shape[0]} samples, Timesteps: {X_train.shape[1]}"
    )

    model = build_lstm_model(n_timesteps=X_train.shape[1], learning_rate=args.lr)
    model.summary()

    class_weight = None
    if not args.no_class_weight:
        weights = compute_class_weight(
            class_weight="balanced", classes=np.array([0, 1]), y=y_train
        )
        class_weight = {0: float(weights[0]), 1: float(weights[1])}
        print(f"Using balanced class weights: {class_weight}")

    model_dir = os.path.dirname(os.path.abspath(args.model_path))
    if model_dir:
        os.makedirs(model_dir, exist_ok=True)

    callbacks = [
        ModelCheckpoint(
            filepath=args.model_path,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        X_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_data=(X_val, y_val),
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1,
    )

    # Ensure the best checkpoint is loaded for final evaluation
    best_model = tf.keras.models.load_model(args.model_path)
    metrics = evaluate_model(best_model, X_val, y_val, batch_size=args.batch_size)
    metrics["epochs_trained"] = len(history.history.get("loss", []))
    metrics["batch_size"] = args.batch_size
    metrics["train_samples"] = int(X_train.shape[0])
    metrics["model_path"] = os.path.basename(args.model_path)

    with open(args.metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved trained model to: {args.model_path}")
    print(f"Saved evaluation metrics to: {args.metrics_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the LSTM ECG Heartbeat Classifier."
    )
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Directory with CSV files.")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH, help="Output .h5 model path.")
    parser.add_argument("--metrics-path", default=DEFAULT_METRICS_PATH, help="Output metrics JSON path.")
    parser.add_argument("--epochs", type=int, default=10, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=256, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial Adam learning rate.")
    parser.add_argument("--val-split", type=float, default=0.2, help="Validation fraction.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--no-class-weight",
        action="store_true",
        help="Disable balanced class weighting during training.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
