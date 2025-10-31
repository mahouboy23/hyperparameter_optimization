# optimizers/genetic_algorithm.py
import random
import numpy as np
import pandas as pd
from tqdm import trange

def _random_individual(bounds):
    return {
        'learning_rate': 10 ** random.uniform(np.log10(bounds['learning_rate'][0]), np.log10(bounds['learning_rate'][1])),
        'dropout_rate': random.uniform(bounds['dropout_rate'][0], bounds['dropout_rate'][1]),
        'epochs': random.randint(bounds['epochs'][0], bounds['epochs'][1]),
        'patience': random.randint(bounds['patience'][0], bounds['patience'][1])
    }

def _crossover(a, b):
    child = {}
    child['learning_rate'] = random.choice([a['learning_rate'], b['learning_rate']])
    child['dropout_rate'] = (a['dropout_rate'] + b['dropout_rate']) / 2.0
    child['epochs'] = random.choice([a['epochs'], b['epochs']])
    child['patience'] = random.choice([a['patience'], b['patience']])
    return child

def _mutate(ind, bounds, mutation_rate=0.2):
    if random.random() < mutation_rate:
        ind['learning_rate'] *= 10 ** random.uniform(-0.5, 0.5)
        ind['learning_rate'] = min(max(ind['learning_rate'], bounds['learning_rate'][0]), bounds['learning_rate'][1])
    if random.random() < mutation_rate:
        ind['dropout_rate'] += random.uniform(-0.05, 0.05)
        ind['dropout_rate'] = min(max(ind['dropout_rate'], bounds['dropout_rate'][0]), bounds['dropout_rate'][1])
    if random.random() < mutation_rate:
        ind['epochs'] = int(np.clip(ind['epochs'] + random.randint(-2, 2), bounds['epochs'][0], bounds['epochs'][1]))
    if random.random() < mutation_rate:
        ind['patience'] = int(np.clip(ind['patience'] + random.randint(-1, 1), bounds['patience'][0], bounds['patience'][1]))
    return ind

def run_ga(evaluate_fn, bounds, pop_size=10, generations=6, elitism=2, mutation_rate=0.2, verbose=False):
    """
    evaluate_fn(individual) -> dict with 'val_accuracy' and other info
    Returns a pandas DataFrame of evaluated individuals over generations.
    """
    population = [_random_individual(bounds) for _ in range(pop_size)]
    records = []

    for g in trange(generations, desc='GA generations'):
        # Evaluate each
        evaluated = []
        for ind in population:
            res = evaluate_fn(ind)
            rec = dict(ind)
            rec.update(res)
            rec['generation'] = g
            evaluated.append(rec)
            records.append(rec)

        # sort by val_accuracy desc
        evaluated.sort(key=lambda x: x['val_accuracy'], reverse=True)

        if verbose:
            best = evaluated[0]
            print(f"Gen {g} best val_acc {best['val_accuracy']:.4f}")

        # Keep elites
        next_pop = [ {k:v for k,v in evaluated[i].items() if k in ['learning_rate','dropout_rate','epochs','patience']} for i in range(min(elitism, len(evaluated)))]

        # Create rest by crossover & mutation
        while len(next_pop) < pop_size:
            # tournament selection
            a = random.choice(evaluated)
            b = random.choice(evaluated)
            parent1 = a if a['val_accuracy'] > b['val_accuracy'] else b
            c = random.choice(evaluated)
            d = random.choice(evaluated)
            parent2 = c if c['val_accuracy'] > d['val_accuracy'] else d
            child = _crossover(parent1, parent2)
            child = _mutate(child, bounds, mutation_rate=mutation_rate)
            next_pop.append(child)
        population = next_pop

    df = pd.DataFrame(records)
    return df
