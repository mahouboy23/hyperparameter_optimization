# main.py
import argparse
import os
import json
from models.cnn_model import build_cnn
from data.download_eurosat import load_eurosat_rgb
from utils.train_eval import train_and_evaluate
from utils.config import HYPERPARAM_BOUNDS, RANDOM_SEED
from optimizers.genetic_algorithm import run_ga
from optimizers.particle_swarm_optimization import run_pso
from utils.plot_results import comparison_plot, save_history_plot
import numpy as np
import random
import tensorflow as tf
import pandas as pd

# Reproducibility
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

def evaluate_wrapper(train_ds, val_ds, test_ds):
    def inner(hparams):
        # model builder expects (learning_rate, dropout_rate)
        def model_fn(learning_rate, dropout_rate):
            return build_cnn(input_shape=(64,64,3), learning_rate=learning_rate, dropout_rate=dropout_rate)
        res = train_and_evaluate(model_fn, train_ds, val_ds, test_ds, hparams, verbose=0)
        return res
    return inner

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--algo', choices=['ga','pso'], required=True, help='Which optimizer to run')
    parser.add_argument('--pop_size', type=int, default=8)
    parser.add_argument('--generations', type=int, default=6)
    parser.add_argument('--swarm_size', type=int, default=8)
    parser.add_argument('--iterations', type=int, default=8)
    parser.add_argument('--out_dir', type=str, default='results')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(RANDOM_SEED)

    print("Loading EuroSAT RGB dataset (this may take a minute)...")
    (train_ds, val_ds, test_ds), info = load_eurosat_rgb()
    evaluator = evaluate_wrapper(train_ds, val_ds, test_ds)

    if args.algo == 'ga':
        print("Running Genetic Algorithm...")
        df = run_ga(evaluator, HYPERPARAM_BOUNDS, pop_size=args.pop_size, generations=args.generations, verbose=True)
        out_csv = os.path.join(args.out_dir, 'ga_results.csv')
        df.to_csv(out_csv, index=False)
        print(f"Saved GA results to {out_csv}")
    else:
        print("Running Particle Swarm Optimization...")
        df = run_pso(evaluator, HYPERPARAM_BOUNDS, swarm_size=args.swarm_size, iterations=args.iterations, verbose=True)
        out_csv = os.path.join(args.out_dir, 'pso_results.csv')
        df.to_csv(out_csv, index=False)
        print(f"Saved PSO results to {out_csv}")

    # If both exist, try to plot comparison; otherwise attempt to plot single history if possible.
    ga_path = os.path.join(args.out_dir, 'ga_results.csv')
    pso_path = os.path.join(args.out_dir, 'pso_results.csv')
    try:
        if os.path.exists(ga_path) and os.path.exists(pso_path):
            ga_df = pd.read_csv(ga_path)
            pso_df = pd.read_csv(pso_path)
            comparison_plot(ga_df, pso_df, os.path.join(args.out_dir, 'comparison_plot.png'))
            print("Saved comparison_plot.png")
    except Exception as e:
        print("Plotting skipped (error):", e)

if __name__ == '__main__':
    main()
