# utils/config.py
RANDOM_SEED = 42
IMG_SIZE = (64, 64)
BATCH_SIZE = 64
NUM_CLASSES = 10

# Search bounds (as specified in the paper)
HYPERPARAM_BOUNDS = {
    "learning_rate": (1e-4, 1e-2),
    "dropout_rate": (0.2, 0.5),
    "epochs": (5, 15),   # integer
    "patience": (2, 5),  # integer
}
