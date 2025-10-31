# data/download_eurosat.py
import tensorflow as tf
import tensorflow_datasets as tfds
from utils.config import IMG_SIZE, BATCH_SIZE
import math

def load_eurosat_rgb(split_ratios=(0.7, 0.15, 0.15), shuffle_seed=42):
    """
    Returns: (train_ds, val_ds, test_ds), info
    Each dataset yields (image, label) pairs. Images are resized to IMG_SIZE and normalized to [0,1].
    """
    ds, info = tfds.load('eurosat/rgb', split='train', with_info=True)
    total = info.splits['train'].num_examples

    # Compute exact counts
    train_count = int(total * split_ratios[0])
    val_count = int(total * split_ratios[1])
    test_count = total - train_count - val_count

    ds = ds.shuffle(1024, seed=shuffle_seed)
    train_ds = ds.take(train_count)
    rest = ds.skip(train_count)
    val_ds = rest.take(val_count)
    test_ds = rest.skip(val_count)

    def _prep(x):
        image = tf.image.resize(x['image'], IMG_SIZE)
        image = tf.cast(image, tf.float32) / 255.0
        label = x['label']
        return image, label

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.map(_prep, num_parallel_calls=autotune).batch(BATCH_SIZE).prefetch(autotune)
    val_ds = val_ds.map(_prep, num_parallel_calls=autotune).batch(BATCH_SIZE).prefetch(autotune)
    test_ds = test_ds.map(_prep, num_parallel_calls=autotune).batch(BATCH_SIZE).prefetch(autotune)

    return (train_ds, val_ds, test_ds), info
