# utils/plot_results.py
import matplotlib.pyplot as plt
import pandas as pd
import os

def save_history_plot(history, out_path):
    # history: dict from model.fit().history
    plt.figure()
    if 'accuracy' in history:
        plt.plot(history['accuracy'], label='train_acc')
    if 'val_accuracy' in history:
        plt.plot(history['val_accuracy'], label='val_acc')
    if 'loss' in history:
        plt.plot(history['loss'], label='train_loss')
    if 'val_loss' in history:
        plt.plot(history['val_loss'], label='val_loss')
    plt.legend()
    plt.xlabel('epoch')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def comparison_plot(ga_df, pso_df, out_path):
    # show best val_accuracy per generation/iteration
    ga_best = ga_df.groupby('generation')['val_accuracy'].max().reset_index()
    pso_best = pso_df.groupby('iteration')['val_accuracy'].max().reset_index()
    plt.figure()
    plt.plot(ga_best['generation'], ga_best['val_accuracy'], marker='o', label='GA best per gen')
    plt.plot(pso_best['iteration'], pso_best['val_accuracy'], marker='o', label='PSO best per it')
    plt.xlabel('generation / iteration')
    plt.ylabel('best validation accuracy')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
