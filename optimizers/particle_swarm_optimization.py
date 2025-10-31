# optimizers/particle_swarm_optimization.py
import numpy as np
import pandas as pd
from tqdm import trange
import random

def _init_swarm(bounds, swarm_size):
    swarm = []
    for _ in range(swarm_size):
        pos = {
            'learning_rate': 10 ** random.uniform(np.log10(bounds['learning_rate'][0]), np.log10(bounds['learning_rate'][1])),
            'dropout_rate': random.uniform(bounds['dropout_rate'][0], bounds['dropout_rate'][1]),
            'epochs': random.randint(bounds['epochs'][0], bounds['epochs'][1]),
            'patience': random.randint(bounds['patience'][0], bounds['patience'][1])
        }
        vel = {
            'learning_rate': 0.0,
            'dropout_rate': 0.0,
            'epochs': 0.0,
            'patience': 0.0
        }
        swarm.append({'pos': pos, 'vel': vel, 'pbest': dict(pos), 'pbest_score': -np.inf})
    return swarm

def _clip(pos, bounds):
    pos['learning_rate'] = float(np.clip(pos['learning_rate'], bounds['learning_rate'][0], bounds['learning_rate'][1]))
    pos['dropout_rate'] = float(np.clip(pos['dropout_rate'], bounds['dropout_rate'][0], bounds['dropout_rate'][1]))
    pos['epochs'] = int(np.clip(round(pos['epochs']), bounds['epochs'][0], bounds['epochs'][1]))
    pos['patience'] = int(np.clip(round(pos['patience']), bounds['patience'][0], bounds['patience'][1]))
    return pos

def run_pso(evaluate_fn, bounds, swarm_size=10, iterations=8, w=0.5, c1=1.0, c2=1.0, verbose=False):
    swarm = _init_swarm(bounds, swarm_size)
    gbest = None
    gbest_score = -np.inf
    records = []

    for it in trange(iterations, desc='PSO iterations'):
        for particle in swarm:
            pos = particle['pos']
            # evaluate
            res = evaluate_fn(_clip(dict(pos), bounds))
            rec = dict(pos)
            rec.update(res)
            rec['iteration'] = it
            records.append(rec)

            score = res['val_accuracy']
            # update pbest
            if score > particle['pbest_score']:
                particle['pbest'] = dict(pos)
                particle['pbest_score'] = score
            # update gbest
            if score > gbest_score:
                gbest = dict(pos)
                gbest_score = score

        # update velocities and positions
        for particle in swarm:
            for k in ['learning_rate', 'dropout_rate', 'epochs', 'patience']:
                r1 = random.random()
                r2 = random.random()
                vel = particle['vel'][k]
                pbest_val = particle['pbest'][k]
                gbest_val = gbest[k]
                new_vel = w * vel + c1 * r1 * (pbest_val - particle['pos'][k]) + c2 * r2 * (gbest_val - particle['pos'][k])
                particle['vel'][k] = new_vel
                particle['pos'][k] = particle['pos'][k] + new_vel

            # clip
            particle['pos'] = _clip(particle['pos'], bounds)

    df = pd.DataFrame(records)
    return df
