
"""
Trains a TensorFlow text classifier that predicts a document's category.

Architecture rationale (be ready to explain this in the interview):
- TextVectorization: turns raw text into integer token sequences in-graph,
  so the same preprocessing runs identically at train and inference time -
  no separate tokenizer drift.
- Embedding + GlobalAveragePooling1D: a lightweight "bag of embeddings"
  approach. It's not as powerful as a transformer, but for short document
  snippets and a small label set it trains in seconds and is easy to
  reason about and debug - appropriate for this project's scope.
- Dropout(0.3): regularization given the small dataset size, to reduce
  overfitting to the seed snippets.
"""
import pickle

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras import layers, models

from config.settings import settings
from src.ml.dataset_prep import load_dataset, CATEGORIES

VOCAB_SIZE = 5000
MAX_LEN = 100


def build_and_train_classifier():
    texts, labels = load_dataset()

    label_encoder = LabelEncoder()
    label_encoder.fit(CATEGORIES)
    y = label_encoder.transform(labels)

    x_train, x_val, y_train, y_val = train_test_split(
        texts, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorize_layer = layers.TextVectorization(
        max_tokens=VOCAB_SIZE,
        output_mode="int",
        output_sequence_length=MAX_LEN,
    )
    vectorize_layer.adapt(x_train)

    num_classes = len(CATEGORIES)

    model = models.Sequential([
        layers.Input(shape=(1,), dtype=tf.string),
        vectorize_layer,
        layers.Embedding(VOCAB_SIZE, 64, mask_zero=True),
        layers.GlobalAveragePooling1D(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    history = model.fit(
        tf.constant(x_train), np.array(y_train),
        validation_data=(tf.constant(x_val), np.array(y_val)),
        epochs=15,
        batch_size=8,
        verbose=2,
    )

    val_loss, val_acc = model.evaluate(tf.constant(x_val), np.array(y_val), verbose=0)


    print(f"Validation accuracy: {val_acc:.3f} | Validation loss: {val_loss:.3f}")

    model.save(settings.model_path)
    with open(settings.tokenizer_path, "wb") as f:
        pickle.dump({"label_encoder": label_encoder, "categories": CATEGORIES}, f)

    return model, history


if __name__ == "__main__":
    build_and_train_classifier()