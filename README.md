# Hyperparameter Optimization for CNN (EuroSAT)

Comparative study of GA and PSO for CNN hyperparameter optimization on the EuroSAT dataset.

This repository reproduces the experiments described in the user's thesis and paper.
It contains:
- a small CNN model (Keras/TensorFlow)
- two hyperparameter optimizers: Genetic Algorithm (GA) and Particle Swarm Optimization (PSO)
- scripts to load EuroSAT (RGB), train and evaluate, and compare results.

## Quick start

1. Create virtual environment and install requirements:
   ```
   python -m venv venv
   source venv/bin/activate   # or venv\Scripts\activate on Windows
   pip install -r requirements.txt
   ```

2. Run GA (example):
   ```
   python main.py --algo ga --pop_size 8 --generations 6
   ```

3. Run PSO (example):
   ```
   python main.py --algo pso --swarm_size 8 --iterations 8
   ```

Results (CSV + PNG) are written to the `results/` directory.

## Dataset

The code uses TensorFlow Datasets to download EuroSAT RGB automatically:
```
import tensorflow_datasets as tfds
tfds.load('eurosat/rgb')
```
TFDS will store the dataset under `~/tensorflow_datasets/` by default. See `setup_instructions.md` for manual/download options.

## References

- Original project/paper (figshare): https://figshare.com/articles/thesis/Projet_de_Recherche_Optimisation_d_Hyperparam_tres/30505892?file=59218727

## Author / Repository
- GitHub: mahouboy23
- Description: Comparative study of GA and PSO for CNN hyperparameter optimization on EuroSAT dataset
