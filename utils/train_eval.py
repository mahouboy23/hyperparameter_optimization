# utils/train_eval.py
import time
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
import numpy as np

def train_and_evaluate(model_fn, train_ds, val_ds, test_ds, hparams, verbose=0):
    """
    model_fn: function that returns a compiled model (callable)
    hparams: dict with keys learning_rate, dropout_rate, epochs, patience
    Returns a dict with val_accuracy, test_accuracy, train_time, history (optional)
    """
    # Build model
    model = model_fn(learning_rate=hparams['learning_rate'], dropout_rate=hparams['dropout_rate'])

    # Callbacks
    es = EarlyStopping(monitor='val_loss', patience=int(hparams['patience']), restore_best_weights=True, verbose=0)

    start = time.time()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=int(hparams['epochs']),
        callbacks=[es],
        verbose=verbose
    )
    duration = time.time() - start

    val_loss, val_acc = model.evaluate(val_ds, verbose=0)
    test_loss, test_acc = model.evaluate(test_ds, verbose=0)

    # best validation accuracy observed
    best_val_acc = max(history.history.get('val_accuracy', [val_acc]))

    return {
        'val_accuracy': float(best_val_acc),
        'test_accuracy': float(test_acc),
        'train_time_s': float(duration),
        'history': history.history
    }
