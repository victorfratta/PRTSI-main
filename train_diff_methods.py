import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import tqdm
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd

from nets.nets import (
    survival_net_basic,
    log_objective_mean,
    init_by_weight_rescaling,
    MONOTONE_METHODS,
)


# CONFIGURATION

SEED   = 42
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

CONFIG = {
    'layers_mixed': 2,
    'layers_x':     2,
    'nodes_mixed':  16,
    'nodes_x':      16,
    'dropout':      0.25,
    'weight_decay': 0.05,
    'batch_size':   50,
    'lr':           1e-2,
    'epochs':       100,


    # Méthode de monotonie à choisir parmi : 'original', 'moe', 'kan'

    'monotone_method': 'moe',

    # --- Paramètres MOE ---
    'moe_beta':           1.0,
    'moe_negative_slope': 0.01,

    # --- Paramètres KAN ---
    # n_knots : nombre de noeuds internes des splines
    # order   : ordre des B-splines 
    # t_min/max : plage du temps normalisé 
    'kan_n_knots': 8,
    'kan_order':   3,
    'kan_t_min':   0.0,   
    'kan_t_max':   1.0,   

    # --- Init LSUV (pour 'moe') ---
    'use_lsuv_init': False,  # True uniquement avec 'moe'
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
    d_train = np.load(f"{cv_dir}/dur_train_fold{fold_idx}.npy")
    d_val   = np.load(f"{cv_dir}/dur_val_fold{fold_idx}.npy")
    e_train = np.load(f"{cv_dir}/evt_train_fold{fold_idx}.npy")
    e_val   = np.load(f"{cv_dir}/evt_val_fold{fold_idx}.npy")

    t_max   = d_train.max()
    d_train = d_train / t_max
    d_val   = d_val   / t_max
    print(f"[FOLD {fold_idx}] t_max={t_max:.2f} → train [{d_train.min():.3f},{d_train.max():.3f}] val [{d_val.min():.3f},{d_val.max():.3f}]")

    return X_train, X_val, d_train, d_val, e_train, e_val, t_max


def make_loader(X, d, e, batch_size, shuffle):
    ds     = NpySurvivalDataset(X, d, e)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)
    return loader, ds


def compute_loss(model, X, y, delta, x_cat, device):
    X     = X.to(device)
    delta = delta.to(device)
    y     = y.to(device).requires_grad_(True)
    mask  = (delta == 1).squeeze(1)

    X_f = X[mask]
    y_f = y[mask].requires_grad_(True) if mask.sum() > 0 else y[mask]

    S = model.forward_cum(X, y, mask, x_cat)
    if S.numel() == 0: S = S.detach()

    if mask.sum() > 0:
        f = model(X_f, y_f, [])
        if f.numel() == 0: f = f.detach()
    else:
        f = torch.tensor([], device=device)

    return log_objective_mean(S, f)


def compute_right_censored_likelihood(model, loader, device, t_max=1.0):
    """
    LL right-censored normalisée
    """
    model.eval()
    total_ll, n, n_events = 0.0, 0, 0
    log_tmax = float(np.log(t_max)) if t_max > 1.0 else 0.0

    for X, x_cat, y, delta in loader:
        X = X.to(device); y = y.to(device).requires_grad_(True); delta = delta.to(device)
        mask = (delta == 1).squeeze(1)

        if mask.sum() > 0:
            log_f = model(X[mask], y[mask].requires_grad_(True), [])
            total_ll += (log_f - log_tmax).sum().item()
            n_events += mask.sum().item()

        if (~mask).sum() > 0:
            m0    = torch.zeros(X[~mask].shape[0], dtype=torch.bool, device=device)
            log_S = model.forward_cum(X[~mask], y[~mask], m0, [])
            total_ll += log_S.sum().item()

        n += X.shape[0]

    return total_ll / n


def kaplan_meier_estimator(durations, events):
    order  = np.argsort(durations)
    d_s, e_s = durations[order], events[order]
    cens   = 1 - e_s
    n_risk = len(durations)
    S, km  = 1.0, {0.0: 1.0}
    for t in np.unique(d_s):
        mask_t = (d_s == t)
        S      *= (1 - np.sum(cens[mask_t]) / n_risk)
        km[t]   = S
        n_risk -= np.sum(mask_t)
    def G(t):
        if t <= 0: return 1.0
        ts = np.array(sorted(km.keys()))
        if t >= ts[-1]: return km[ts[-1]]
        return km[ts[np.searchsorted(ts, t, 'right') - 1]]
    return G


def compute_bll_at_time(model, loader, device, t, G_func):
    model.eval()
    scores = []
    for X, x_cat, y, delta in loader:
        X = X.to(device); y_obs = y.clone(); delta = delta.to(device)
        t_t  = torch.full_like(y, t).to(device).requires_grad_(True)
        m0   = torch.zeros(X.shape[0], dtype=torch.bool, device=device)
        lS_t = model.forward_cum(X, t_t, m0, x_cat)
        S_t  = torch.exp(lS_t)
        ev_before = ((y_obs.squeeze() <= t) & (delta.squeeze() == 1))
        for i in range(len(X)):
            sc, z, d = 0.0, y_obs[i].item(), delta[i].item()
            if ev_before[i]:
                Gz = G_func(z)
                if Gz > 0: sc += (torch.log(1 - S_t[i] + 1e-8) / Gz).item()
            if z >= t:
                Gt = G_func(t)
                if Gt > 0: sc += (lS_t[i] / Gt).item()
            scores.append(sc)
    return np.mean(scores) if scores else 0.0


def compute_ibll(model, loader, device, durations, events, t1=0, t2=None, n_points=100):
    t1 = np.min(durations)
    if t2 is None: t2 = np.max(durations)
    G  = kaplan_meier_estimator(durations, events)
    return np.mean([compute_bll_at_time(model, loader, device, t, G)
                    for t in np.linspace(t1, t2, n_points)])


def build_model(x_c, train_ds, config):
    """Construit le modèle selon la méthode choisie."""
    layers_x = [config['nodes_x']]     * config['layers_x']
    layers_m = [config['nodes_mixed']] * config['layers_mixed']
    method   = config['monotone_method']

    # Pour KAN : ajuster t_min/t_max sur les données réelles si non définis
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

    X_train, X_val, d_train, d_val, e_train, e_val, t_max = load_fold_data(fold_idx, cv_dir)

    # Pour KAN : calculer t_min/t_max sur les données d'entraînement
    if config['monotone_method'] == 'kan':
        config = dict(config)  
        config['kan_t_min'] = float(np.min(d_train))
        config['kan_t_max'] = float(np.max(d_train))
        print(f"[KAN] t_range ajusté : [{config['kan_t_min']:.3f}, {config['kan_t_max']:.3f}]")

    train_loader, train_ds = make_loader(X_train, d_train, e_train, config['batch_size'], True)
    val_loader,   val_ds   = make_loader(X_val,   d_val,   e_val,   config['batch_size'], False)

    x_c   = train_ds.X.shape[1]
    model = build_model(x_c, train_ds, config).to(DEVICE)

    # Init LSUV (pour 'moe')
    if config.get('use_lsuv_init', False):
        print(f"\n[FOLD {fold_idx}] Init LSUV...")
        X_s = train_ds.X[:32].to(DEVICE)
        y_s = train_ds.y[:32].to(DEVICE)
        init_by_weight_rescaling(model, X_s, y_s, device=DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])

    layers_x = [config['nodes_x']]     * config['layers_x']
    layers_m = [config['nodes_mixed']] * config['layers_mixed']
    print(f"\n[ARCHITECTURE {fold_idx}]")
    print(f"  Méthode : {config['monotone_method'].upper()}")
    print(f"  Input: {x_c} → X-net: {layers_x} → middle: {layers_m}")
    print(f"  Dropout: {config['dropout']} | Weight Decay: {config['weight_decay']} | Batch Size: {config['batch_size']}")

    best_val, history = float("inf"), {
        'train_losses': [], 'val_losses': [], 'val_likelihoods': [], 'val_ibll': []}

    for epoch in range(1, config['epochs'] + 1):
        # Training
        model.train()
        t_losses = []
        for X, x_cat, y, delta in tqdm.tqdm(
                train_loader, desc=f"Fold {fold_idx} E{epoch}/{config['epochs']}"):
            try:
                loss = compute_loss(model, X, y, delta, x_cat, DEVICE)
                optimizer.zero_grad(); loss.backward(); optimizer.step()
                t_losses.append(loss.item())
            except Exception: continue

        train_loss = np.mean(t_losses) if t_losses else float('nan')

        # Validation
        model.eval()
        v_losses = []
        for X, x_cat, y, delta in val_loader:
            try:
                v_losses.append(compute_loss(model, X, y, delta, x_cat, DEVICE).item())
            except Exception: continue

        val_loss = np.mean(v_losses) if v_losses else float('nan')
        val_ll   = compute_right_censored_likelihood(model, val_loader, DEVICE, t_max=t_max)

        if epoch % 10 == 0 or epoch == 1:
            ibll = compute_ibll(model, val_loader, DEVICE, d_val, e_val,
                                t1=0, t2=None, n_points=10)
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
                  f"best={best_val:.6f} | RC-LL={val_ll:.6f} | "
                  f"IBLL={ibll:.6f}")

    final_ibll = compute_ibll(model, val_loader, DEVICE, d_val, e_val,
                              t1=0, t2=None, n_points=10)
    return {
        'fold': fold_idx, 'best_val_loss': best_val,
        'final_val_likelihood': history['val_likelihoods'][-1],
        'final_val_ibll': final_ibll, 'history': history
    }


def plot_fold_results(fold_results, save_path="cv_results_plot.png"):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    for i, r in enumerate(fold_results):
        ax = axes[i]
        ep = range(1, len(r['history']['train_losses']) + 1)
        ax.plot(ep, r['history']['train_losses'], 'b-', label='Train', linewidth=2)
        ax.plot(ep, r['history']['val_losses'],   'r-', label='Val',   linewidth=2)
        ax.set_title(f'Fold {i+1}'); ax.legend(); ax.grid(True, alpha=0.3)
    ax = axes[5]
    max_e = max(len(r['history']['val_losses']) for r in fold_results)
    arr   = np.array([np.pad(r['history']['val_losses'],
                             (0, max_e - len(r['history']['val_losses'])),
                             constant_values=np.nan)
                      for r in fold_results])
    ep = range(1, max_e + 1)
    ax.plot(ep, np.nanmean(arr, 0), 'r-', label='Mean Val', linewidth=2)
    ax.fill_between(ep, np.nanmean(arr,0)-np.nanstd(arr,0),
                        np.nanmean(arr,0)+np.nanstd(arr,0), alpha=0.3, color='red')
    ax.set_title('Moyenne 5 folds'); ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[INFO] Plot → {save_path}")
    plt.close()


def main():
    set_seed(SEED)
    method = CONFIG['monotone_method']
    print(f"Device: {DEVICE}")
    print(f"Méthode de monotonie : {method.upper()}")
    print(f"Méthodes disponibles : {MONOTONE_METHODS}")

    results_dir = Path("cv_results")
    results_dir.mkdir(exist_ok=True)

    fold_results = []
    for fold_idx in range(5):
        print(f"\n{'='*70}\n[FOLD {fold_idx+1}/5]\n{'='*70}")
        fold_results.append(train_single_fold(fold_idx, CONFIG, cv_dir="cv_splits"))

    vl  = [r['best_val_loss']       for r in fold_results]
    ll  = [r['final_val_likelihood'] for r in fold_results]
    ibl = [r['final_val_ibll']       for r in fold_results]

    print(f"\n{'='*70}\n[5-FOLD CV — {method.upper()}]\n{'='*70}")
    for i, r in enumerate(fold_results):
        print(f"  Fold {i}: loss={r['best_val_loss']:.6f} | "
              f"LL={r['final_val_likelihood']:.6f} | IBLL={r['final_val_ibll']:.6f}")
    print(f"\n  Mean loss : {np.mean(vl):.6f} ± {np.std(vl):.6f}")
    print(f"  Mean LL   : {np.mean(ll):.6f} ± {np.std(ll):.6f}  "
          f"(METABRIC ref : -0.142 ± 0.042)")
    print(f"  Mean IBLL : {np.mean(ibl):.6f} ± {np.std(ibl):.6f}  "
          f"(METABRIC ref : -0.485 ± 0.015)")

    pd.DataFrame({
        'fold': [r['fold'] for r in fold_results],
        'best_val_loss': vl, 'final_val_likelihood': ll, 'final_val_IBLL': ibl
    }).to_csv(results_dir / f"cv_summary_{method}.csv", index=False)

    plot_fold_results(fold_results, save_path=results_dir / f"cv_results_{method}.png")


if __name__ == "__main__":
    main()