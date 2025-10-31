# Setup Instructions

## Environment & Dependencies

Recommended: Python 3.9+ and a virtual environment.

1. Create and activate venv:
   ```
   python -m venv venv
   source venv/bin/activate   # Linux / macOS
   venv\Scripts\activate    # Windows (PowerShell)
   ```

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

3. GPU (optional): If you have an NVIDIA GPU, install matching CUDA and cuDNN and a GPU-enabled TensorFlow.
   See: https://www.tensorflow.org/install

## EuroSAT dataset (two options)

### Option A (recommended) — Automatic via TensorFlow Datasets (TFDS)
The code uses TFDS which will automatically download and cache EuroSAT:
```
import tensorflow_datasets as tfds
tfds.load('eurosat/rgb')
```
TFDS default cache location: `~/tensorflow_datasets/`. No manual download required.

### Option B — Manual download
1. Download from the EuroSAT GitHub mirror: https://github.com/phelber/eurosat
2. Place the extracted images under `data/raw/eurosat/` and adapt the `data/download_eurosat.py` loader
   to point to that path if you prefer a local file input pipeline.

## Run examples

- Run GA:
  ```
  python main.py --algo ga --pop_size 8 --generations 6
  ```

- Run PSO:
  ```
  python main.py --algo pso --swarm_size 8 --iterations 8
  ```

Results will be stored in the `results/` folder (CSV + plots).

## Notes

- For quicker runs on CPU-only machines: reduce population/swarm sizes and epochs.
- For reproducibility: adjust RANDOM_SEED in `utils/config.py`.
