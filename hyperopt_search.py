"""
hyperopt_search.py
==================
Optimisation des hyperparamètres de Sumo-Net GCN sur METABRIC via Hyperopt
"""

import numpy as np
import json
import torch
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK
from hyperopt.pyll import scope

# Importer la fonction d'entraînement depuis train_GCN.py
import sys
sys.path.insert(0, '.')
from train_GCN import train_single_fold, set_seed, DEVICE


# PARAMÈTRES DE LA RECHERCHE

N_TRIALS  = 50    
FOLD_IDX  = 0     
CV_DIR    = "cv_splits"
SEED      = 42

space = {
    
    'layers_x':     scope.int(hp.quniform('layers_x',     1, 5, 1)),
    'layers_mixed': scope.int(hp.quniform('layers_mixed', 1, 4, 1)),
    'nodes_x':      hp.choice('nodes_x',     [16, 32, 64, 128]),
    'nodes_mixed':  hp.choice('nodes_mixed', [16, 32, 64, 128]),

    
    'dropout':      hp.uniform('dropout',      0.0, 0.5),
    'weight_decay': hp.loguniform('weight_decay', np.log(1e-5), np.log(1e-1)),

    
    'lr':           hp.loguniform('lr', np.log(5e-4), np.log(5e-2)),
    'epochs':       scope.int(hp.quniform('epochs', 100, 400, 50)),

    
    'gcn_k':        hp.choice('gcn_k', [3, 5, 10, 15]),

    
    'batch_size':      50,
    'use_gcn':         True,
    'gcn_threshold':   None,
    'gcn_hidden':      32,
    'monotone_method': 'original',
    'moe_beta':           1.0,
    'moe_negative_slope': 0.01,
    'kan_n_knots':        8,
    'kan_order':          3,
    'kan_t_min':          0.0,
    'kan_t_max':          1.0,
    'use_lsuv_init':      False,
}



# FONCTION OBJECTIF

def objective(params):
    """Entraîne sur fold 0, retourne la val loss du meilleur checkpoint."""
    set_seed(SEED)

    
    params['layers_x']     = int(params['layers_x'])
    params['layers_mixed'] = int(params['layers_mixed'])
    params['epochs']       = int(params['epochs'])

    try:
        result = train_single_fold(FOLD_IDX, params, cv_dir=CV_DIR)
        val_loss = result['best_val_loss']
        test_ll  = result['test_likelihood']
        print(f"  → val={val_loss:.4f} | test_LL={test_ll:.4f} | "
              f"layers_x={params['layers_x']} layers_m={params['layers_mixed']} "
              f"nodes_x={params['nodes_x']} nodes_m={params['nodes_mixed']} "
              f"lr={params['lr']:.5f} k={params['gcn_k']} "
              f"drop={params['dropout']:.2f} wd={params['weight_decay']:.5f} "
              f"ep={params['epochs']}")
        return {'loss': val_loss, 'status': STATUS_OK,
                'test_ll': test_ll, 'params': params}
    except Exception as e:
        print(f"  → ECHEC : {e}")
        return {'loss': float('inf'), 'status': STATUS_OK}



# MAIN

if __name__ == '__main__':
    print(f"[HYPEROPT] Démarrage : {N_TRIALS} essais sur fold {FOLD_IDX}")
    print("=" * 70)

    trials = Trials()
    best = fmin(
        fn=objective,
        space=space,
        algo=tpe.suggest,
        max_evals=N_TRIALS,
        trials=trials,
        rstate=np.random.default_rng(SEED),
    )

    
    best_trial = min(trials.results, key=lambda x: x['loss'])
    best_params = best_trial['params']

    print("\n" + "=" * 70)
    print("[HYPEROPT] MEILLEURS PARAMÈTRES TROUVÉS :")
    print("=" * 70)
    for k, v in sorted(best_params.items()):
        if k not in ('moe_beta', 'moe_negative_slope',
                     'kan_n_knots', 'kan_order', 'kan_t_min', 'kan_t_max',
                     'use_lsuv_init', 'batch_size'):
            print(f"  {k:20s} = {v}")

    print(f"\n  → best val loss : {best_trial['loss']:.6f}")
    print(f"  → test LL       : {best_trial['test_ll']:.6f}")

    
    with open('best_params.json', 'w') as f:
        json.dump(best_params, f, indent=2)
    print("\n[OK] Paramètres sauvegardés dans best_params.json")

    
    print("\n" + "=" * 70)
    print("CONFIG = {")
    keys = ['layers_mixed', 'layers_x', 'nodes_mixed', 'nodes_x',
            'dropout', 'weight_decay', 'lr', 'epochs',
            'use_gcn', 'gcn_k', 'gcn_threshold', 'gcn_hidden',
            'monotone_method']
    for k in keys:
        v = best_params.get(k)
        if isinstance(v, str):
            print(f"    '{k}': '{v}',")
        elif isinstance(v, float):
            print(f"    '{k}': {v:.6f},")
        else:
            print(f"    '{k}': {v},")
    print("    ...")
    print("}")
