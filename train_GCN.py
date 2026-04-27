import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import tqdm
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd

from nets.nets import (
    build_knn_graph,
    survival_net_basic,
    log_objective_mean,
    init_by_weight_rescaling,
    MONOTONE_METHODS,
)


# CONFIG
SEED   = 42
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

CONFIG = {
    'batch_size' : 50, 
    'layers_mixed': 4,
    'layers_x': 3,
    'nodes_mixed': 32,
    'nodes_x': 16,
    'dropout': 0.258996,
    'weight_decay': 0.000049,
    'lr': 0.009863,
    'epochs': 300,

    # GCN (remplace le MLP covariate_net)
    'use_gcn': True, # True pour activer le GCN
    'gcn_k': 3, # nb voisins kNN (None si on utilise threshold)
    'gcn_threshold': None, # seuil de distance euclidienne (None pour mode kNN)
    'gcn_hidden': 32, # ignoré (GCN 1 couche), conservé pour compatibilité

    # Méthode de monotonie — choisir parmi : 'original', 'moe', 'kan'
    'monotone_method': 'original',

    #  Paramètres MOE 
    'moe_beta':           1.0,
    'moe_negative_slope': 0.01,

    #  Paramètres KAN 
    'kan_n_knots': 8,
    'kan_order':   3,
    'kan_t_min':   0.0,
    'kan_t_max':   1.0,

    #  Init LSUV 
    'use_lsuv_init': False,
}


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class NpySurvivalDataset(Dataset):
    def __init__(self, X, durations, events):
        self.X     = torch.from_numpy(X.astype(np.float32))
        self.y     = torch.from_numpy(durations.astype(np.float32)).view(-1, 1)
        self.delta = torch.from_numpy(events.astype(np.float32)).view(-1, 1)
        self.unique_cat_cols = []

    def __len__(self): return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], [], self.y[idx], self.delta[idx]


def load_fold_data(fold_idx, cv_dir="cv_splits"):
    X_train = np.load(f"{cv_dir}/X_train_fold{fold_idx}.npy")
    X_val   = np.load(f"{cv_dir}/X_val_fold{fold_idx}.npy")
    X_test  = np.load(f"{cv_dir}/X_test_fold{fold_idx}.npy")
    d_train = np.load(f"{cv_dir}/dur_train_fold{fold_idx}.npy")
    d_val   = np.load(f"{cv_dir}/dur_val_fold{fold_idx}.npy")
    d_test  = np.load(f"{cv_dir}/dur_test_fold{fold_idx}.npy")
    e_train = np.load(f"{cv_dir}/evt_train_fold{fold_idx}.npy")
    e_val   = np.load(f"{cv_dir}/evt_val_fold{fold_idx}.npy")
    e_test  = np.load(f"{cv_dir}/evt_test_fold{fold_idx}.npy")

    # Normalisation dans [0,1] 
    t_max   = d_train.max()
    d_train = d_train / t_max
    d_val   = d_val   / t_max
    d_test  = d_test  / t_max
    print(f"[FOLD {fold_idx}] t_max={t_max:.2f} → "
          f"train [{d_train.min():.3f},{d_train.max():.3f}] "
          f"val [{d_val.min():.3f},{d_val.max():.3f}] "
          f"test [{d_test.min():.3f},{d_test.max():.3f}]")

    return X_train, X_val, X_test, d_train, d_val, d_test, e_train, e_val, e_test, t_max


def make_loader(X, d, e, batch_size, shuffle, full_batch=False):
    ds = NpySurvivalDataset(X, d, e)
    bs = len(ds) if full_batch else batch_size
    loader = DataLoader(ds, batch_size=bs, shuffle=shuffle, drop_last=False)
    return loader, ds


def _subgraph_reindex(graph, node_mask, n_total):
    """
    Extrait le sous-graphe induit par node_mask et reindexe les noeuds 0..N_sub-1
    Conserve les poids des aretes
    """
    if graph is None:
        return None
    edge_index, edge_weight = graph
    idx = torch.where(node_mask)[0]
    if idx.numel() == 0:
        return None
    src, dst = edge_index[0], edge_index[1]
    keep = torch.isin(src, idx) & torch.isin(dst, idx)
    if keep.sum() == 0:
        loops  = torch.arange(idx.numel(), device=edge_index.device)
        ei_sub = torch.stack([loops, loops])
        ew_sub = torch.ones(idx.numel(), device=edge_index.device)
        return ei_sub, ew_sub
    ei_sub = edge_index[:, keep]
    ew_sub = edge_weight[keep]
    remap  = torch.full((n_total,), -1, dtype=torch.long, device=edge_index.device)
    remap[idx] = torch.arange(idx.numel(), device=edge_index.device)
    return remap[ei_sub], ew_sub


def compute_loss(model, X, y, delta, x_cat, device, edge_index=None):
    X     = X.to(device)
    delta = delta.to(device)
    y     = y.to(device).requires_grad_(True)
    mask  = (delta == 1).squeeze(1)

    X_f = X[mask]
    y_f = y[mask].requires_grad_(True) if mask.sum() > 0 else y[mask]

    S = model.forward_cum(X, y, mask, x_cat, edge_index=edge_index)
    if S.numel() == 0:
        S = S.detach()

    if mask.sum() > 0:
        graph_f = _subgraph_reindex(edge_index, mask, X.shape[0])
        f = model(X_f, y_f, [], edge_index=graph_f)
        if f.numel() == 0:
            f = f.detach()
    else:
        f = torch.tensor([], device=device)

    return log_objective_mean(S, f)


def compute_right_censored_likelihood(model, loader, device, t_max=1.0,
                                      get_edge_index=None):
    """
    RC-LL normalisee par le nombre de patients.
    """
    model.eval()
    total_ll, n = 0.0, 0

    for X, x_cat, y, delta in loader:
        X     = X.to(device)
        y     = y.to(device).requires_grad_(True)
        delta = delta.to(device)
        mask  = (delta == 1).squeeze(1)

        edge_index = get_edge_index(X) if get_edge_index is not None else None

        # log f pour les evenements : sous-graphe réindexé
        if mask.sum() > 0:
            graph_ev = _subgraph_reindex(edge_index, mask, X.shape[0])
            log_f    = model(X[mask], y[mask].requires_grad_(True), [],
                             edge_index=graph_ev)
            total_ll += log_f.sum().item()

        # log S pour les censurés
        if (~mask).sum() > 0:
            m0    = (~mask)  # masque : True = censure = a garder
            log_S = model.forward_cum(X, y, mask, [], edge_index=edge_index)
            total_ll += log_S.sum().item()

        n += X.shape[0]

    return total_ll / n


def kaplan_meier_estimator(durations, events):
    order    = np.argsort(durations)
    d_s, e_s = durations[order], events[order]
    cens     = 1 - e_s
    n_risk   = len(durations)
    S, km    = 1.0, {0.0: 1.0}
    for t in np.unique(d_s):
        mask_t  = (d_s == t)
        S      *= (1 - np.sum(cens[mask_t]) / n_risk)
        km[t]   = S
        n_risk -= np.sum(mask_t)

    def G(t):
        if t <= 0:
            return 1.0
        ts = np.array(sorted(km.keys()))
        if t >= ts[-1]:
            return km[ts[-1]]
        return km[ts[np.searchsorted(ts, t, 'right') - 1]]
    return G


def compute_bll_at_time(model, loader, device, t, G_func, get_edge_index=None):
    model.eval()
    scores = []
    for X, x_cat, y, delta in loader:
        X     = X.to(device)
        y_obs = y.clone()
        delta = delta.to(device)
        t_t   = torch.full_like(y, t).to(device)
        m0    = torch.zeros(X.shape[0], dtype=torch.bool, device=device)
        edge_index = get_edge_index(X) if get_edge_index is not None else None
        with torch.no_grad():
            lS_t = model.forward_cum(X, t_t, m0, x_cat, edge_index=edge_index)
        S_t       = torch.exp(lS_t).cpu()
        lS_t      = lS_t.cpu()
        delta_cpu = delta.squeeze().cpu()
        ev_before = ((y_obs.squeeze() <= t) & (delta_cpu == 1))
        for i in range(len(X)):
            sc = 0.0
            z  = y_obs[i].item()
            if ev_before[i]:
                Gz = G_func(z)
                if Gz > 0:
                    sc += (torch.log(1 - S_t[i] + 1e-8) / Gz).item()
            if z >= t:
                Gt = G_func(t)
                if Gt > 0:
                    sc += (lS_t[i] / Gt).item()
            scores.append(sc)
    return np.mean(scores) if scores else 0.0


def compute_ibll(model, loader, device, durations, events,
                 t1=0, t2=None, n_points=10, get_edge_index=None):
    t1 = np.min(durations)
    if t2 is None:
        t2 = np.max(durations)
    G = kaplan_meier_estimator(durations, events)
    return np.mean([
        compute_bll_at_time(model, loader, device, t, G, get_edge_index)
        for t in np.linspace(t1, t2, n_points)
    ])


def build_model(x_c, train_ds, config):
    layers_x  = [config['nodes_x']]     * config['layers_x']
    layers_m  = [config['nodes_mixed']] * config['layers_mixed']
    method    = config['monotone_method']
    kan_t_min = config.get('kan_t_min', 0.0)
    kan_t_max = config.get('kan_t_max', 1.0)

    model = survival_net_basic(
        d_in_x=x_c,
        cat_size_list=train_ds.unique_cat_cols,
        d_in_y=1, d_out=1,
        layers_x=layers_x, layers_t=[1], layers=layers_m,
        bounding_op=torch.relu, transformation=torch.tanh,
        direct_dif="autograd", objective="S_mean",
        dropout=config['dropout'], eps=None,
        use_gcn=config.get('use_gcn', False),
        gcn_k=config.get('gcn_k', 5),
        gcn_hidden=config.get('gcn_hidden', 32),
        monotone_method=method,
        moe_beta=config.get('moe_beta', 1.0),
        moe_negative_slope=config.get('moe_negative_slope', 0.01),
        kan_n_knots=config.get('kan_n_knots', 8),
        kan_order=config.get('kan_order', 3),
        kan_t_min=kan_t_min,
        kan_t_max=kan_t_max,
    )
    return model


def train_single_fold(fold_idx, config, cv_dir="cv_splits"):
    set_seed(SEED)

    X_train, X_val, X_test, d_train, d_val, d_test, e_train, e_val, e_test, t_max = load_fold_data(fold_idx, cv_dir)

    if config['monotone_method'] == 'kan':
        config = dict(config)
        config['kan_t_min'] = float(np.min(d_train))
        config['kan_t_max'] = float(np.max(d_train))
        print(f"[KAN] t_range : [{config['kan_t_min']:.3f}, {config['kan_t_max']:.3f}]")

    use_gcn       = config.get('use_gcn', False)
    gcn_k         = config.get('gcn_k', None)
    gcn_threshold = config.get('gcn_threshold', None)

    # En mode GCN : full-batch 
    train_loader, train_ds = make_loader(X_train, d_train, e_train,
                                         config['batch_size'], True,
                                         full_batch=use_gcn)
    val_loader, val_ds     = make_loader(X_val, d_val, e_val,
                                         config['batch_size'], False,
                                         full_batch=use_gcn)
    test_loader, test_ds   = make_loader(X_test, d_test, e_test,
                                         config['batch_size'], False,
                                         full_batch=use_gcn)

    # Construction des graphes GCN 
    if use_gcn:
        _graph_mode = f'threshold={gcn_threshold}' if gcn_threshold is not None else f'k={gcn_k}'
        X_train_t = torch.from_numpy(X_train.astype('float32')).to(DEVICE)
        ei_train, ew_train = build_knn_graph(
            X_train_t, k=gcn_k, threshold=gcn_threshold, device=DEVICE)
        graph_train = (ei_train, ew_train)
        print(f'[GCN] Graphe train : {X_train.shape[0]} noeuds, '
              f'{ei_train.shape[1]} aretes ({_graph_mode})')

        X_val_t  = torch.from_numpy(X_val.astype('float32')).to(DEVICE)
        X_full_t = torch.cat([X_train_t, X_val_t], dim=0)
        ei_full, ew_full = build_knn_graph(
            X_full_t, k=gcn_k, threshold=gcn_threshold, device=DEVICE)
        n_train  = X_train.shape[0]
        print(f'[GCN] Graphe inductif val : {X_full_t.shape[0]} noeuds, '
              f'{ei_full.shape[1]} aretes ({_graph_mode})')

        X_test_t      = torch.from_numpy(X_test.astype('float32')).to(DEVICE)
        X_full_test_t = torch.cat([X_train_t, X_test_t], dim=0)
        ei_test, ew_test = build_knn_graph(
            X_full_test_t, k=gcn_k, threshold=gcn_threshold, device=DEVICE)
        print(f'[GCN] Graphe inductif test : {X_full_test_t.shape[0]} noeuds, '
              f'{ei_test.shape[1]} aretes ({_graph_mode})')

        def _get_ei(X_b):
            ei, ew = build_knn_graph(
                X_b.to(DEVICE), k=gcn_k, threshold=gcn_threshold, device=DEVICE)
            return ei, ew
        # Pour le test : sous-graphe induit par les noeuds [n_train:]
        # ei_test est sur n_train+n_test noeuds, on garde seulement les aretes entre noeuds test et on reindexe 
        n_test  = X_test.shape[0]
        _n_full_test = n_train + n_test
        test_node_ids = torch.arange(n_train, _n_full_test, device=DEVICE)
        src_t, dst_t  = ei_test[0], ei_test[1]
        keep_t = (src_t >= n_train) & (dst_t >= n_train)
        if keep_t.sum() == 0:
            loops  = torch.arange(n_test, device=DEVICE)
            _ei_test_sub = torch.stack([loops, loops])
            _ew_test_sub = torch.ones(n_test, device=DEVICE)
        else:
            _ei_test_sub = ei_test[:, keep_t] - n_train
            _ew_test_sub = ew_test[keep_t]
        def _get_ei_test(X_b):
            return (_ei_test_sub, _ew_test_sub)
    else:
        graph_train = ei_full = None
        n_train  = 0
        _get_ei  = None
        _get_ei_test = None

    x_c   = train_ds.X.shape[1]
    model = build_model(x_c, train_ds, config).to(DEVICE)

    if config.get('use_lsuv_init', False):
        print(f"[FOLD {fold_idx}] Init LSUV")
        X_s = train_ds.X[:32].to(DEVICE)
        y_s = train_ds.y[:32].to(DEVICE)
        init_by_weight_rescaling(model, X_s, y_s, device=DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])

    layers_x = [config['nodes_x']]     * config['layers_x']
    layers_m = [config['nodes_mixed']] * config['layers_mixed']
    print(f"\n[ARCHITECTURE FOLD {fold_idx}]")
    print(f"  Methode : {config['monotone_method'].upper()}")
    print(f"  Input: {x_c} → X-net: {layers_x} → middle: {layers_m} → 1")
    print(f"  Dropout: {config['dropout']} | Weight Decay: {config['weight_decay']} | "
          f"Batch Size: {'full' if use_gcn else config['batch_size']}")

    best_val = float("inf")
    history  = {'train_losses': [], 'val_losses': [],
                 'val_likelihoods': [], 'val_ibll': []}
    ibll     = float('nan')

    for epoch in range(1, config['epochs'] + 1):
        # Training 
        model.train()
        t_losses = []
        for X, x_cat, y, delta in tqdm.tqdm(
                train_loader, desc=f"Fold {fold_idx} E{epoch}/{config['epochs']}"):
            try:
                graph_batch = graph_train if use_gcn else None
                loss = compute_loss(model, X, y, delta, x_cat, DEVICE,
                                    edge_index=graph_batch)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                t_losses.append(loss.item())
            except Exception:
                continue

        train_loss = np.mean(t_losses) if t_losses else float('nan')

        # Validation 
        model.eval()
        v_losses = []
        for X, x_cat, y, delta in val_loader:
            try:
                # On construit le graphe sur le batch val courant
                graph_vb = _get_ei(X) if use_gcn else None
                v_losses.append(
                    compute_loss(model, X, y, delta, x_cat, DEVICE,
                                 edge_index=graph_vb).item())
            except Exception:
                continue

        val_loss = np.mean(v_losses) if v_losses else float('nan')

        val_ll = compute_right_censored_likelihood(
            model, val_loader, DEVICE, t_max=t_max, get_edge_index=_get_ei)

        if epoch % 10 == 0 or epoch == 1:
            ibll = compute_ibll(model, val_loader, DEVICE, d_val, e_val,
                                t1=0, t2=None, n_points=10, get_edge_index=_get_ei)
            history['val_ibll'].append(ibll)

        history['train_losses'].append(train_loss)
        history['val_losses'].append(val_loss)
        history['val_likelihoods'].append(val_ll)

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), f"best_sumo_fold{fold_idx}.pt")

        if epoch % 10 == 0 or epoch == 1:
            print(f"[F{fold_idx} E{epoch:03d}] "
                  f"train={train_loss:.6f} | val={val_loss:.6f} | "
                  f"best={best_val:.6f} | RC-LL={val_ll:.6f} | IBLL={ibll:.6f}")

    # Evaluation finale sur le test set avec le meilleur modèle 
    model.load_state_dict(torch.load(f'best_sumo_fold{fold_idx}.pt',
                                     map_location=DEVICE))
    model.eval()
    test_ll   = compute_right_censored_likelihood(
        model, test_loader, DEVICE, t_max=t_max,
        get_edge_index=_get_ei_test)
    test_ibll = compute_ibll(
        model, test_loader, DEVICE, d_test, e_test,
        t1=0, t2=None, n_points=10, get_edge_index=_get_ei_test)
    print(f"[F{fold_idx}] TEST  RC-LL={test_ll:.6f} | IBLL={test_ibll:.6f}")

    return {
        'fold':               fold_idx,
        'best_val_loss':      best_val,
        'test_likelihood':    test_ll,
        'test_ibll':          test_ibll,
        'history':            history,
    }


def plot_fold_results(fold_results, save_path="cv_results_plot.png"):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    for i, r in enumerate(fold_results):
        ax = axes[i]
        ep = range(1, len(r['history']['train_losses']) + 1)
        ax.plot(ep, r['history']['train_losses'], 'b-', label='Train', linewidth=2)
        ax.plot(ep, r['history']['val_losses'],   'r-', label='Val',   linewidth=2)
        ax.set_title(f'Fold {i+1}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    ax      = axes[5]
    max_e   = max(len(r['history']['val_losses']) for r in fold_results)
    arr     = np.array([
        np.pad(r['history']['val_losses'],
               (0, max_e - len(r['history']['val_losses'])),
               constant_values=np.nan)
        for r in fold_results])
    ep = range(1, max_e + 1)
    ax.plot(ep, np.nanmean(arr, 0), 'r-', label='Mean Val', linewidth=2)
    ax.fill_between(ep,
                    np.nanmean(arr, 0) - np.nanstd(arr, 0),
                    np.nanmean(arr, 0) + np.nanstd(arr, 0),
                    alpha=0.3, color='red')
    ax.set_title('Moyenne 5 folds')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Plot enregistré dans : {save_path}")
    plt.close()


def main():
    set_seed(SEED)
    method = CONFIG['monotone_method']
    print(f"Methode de monotonie : {method.upper()}")
    print(f"Methodes disponibles : {MONOTONE_METHODS}")

    results_dir = Path("cv_results")
    results_dir.mkdir(exist_ok=True)

    fold_results = []
    for fold_idx in range(5):
        print(f"\n{'='*70}\n[FOLD {fold_idx+1}/5]\n{'='*70}")
        fold_results.append(train_single_fold(fold_idx, CONFIG, cv_dir="cv_splits"))

    vl  = [r['best_val_loss']   for r in fold_results]
    ll  = [r['test_likelihood'] for r in fold_results]
    ibl = [r['test_ibll']       for r in fold_results]

    print(f"\n{'='*70}\n[5-FOLD CV — {method.upper()}]\n{'='*70}")
    for i, r in enumerate(fold_results):
        print(f"  Fold {i}: best_val={r['best_val_loss']:.6f} | "
              f"test_LL={r['test_likelihood']:.6f} | "
              f"test_IBLL={r['test_ibll']:.6f}")
    print(f"\n  Mean best_val : {np.mean(vl):.6f} ± {np.std(vl):.6f}")
    print(f"  Mean test LL  : {np.mean(ll):.6f} ± {np.std(ll):.6f}  "
          f"(METABRIC ref : -0.142 ± 0.042)")
    print(f"  Mean test IBLL: {np.mean(ibl):.6f} ± {np.std(ibl):.6f}  "
          f"(METABRIC ref : -0.485 ± 0.015)")

    pd.DataFrame({
        'fold':            [r['fold'] for r in fold_results],
        'best_val_loss':   vl,
        'test_likelihood': ll,
        'test_IBLL':       ibl,
    }).to_csv(results_dir / f"cv_summary_{method}.csv", index=False)

    plot_fold_results(fold_results,
                      save_path=results_dir / f"cv_results_{method}.png")
    print(f"Terminé — resultats dans cv_results/cv_summary_{method}.csv")


if __name__ == "__main__":
    main()
