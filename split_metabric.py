import numpy as np
import pandas as pd
from pycox.datasets import metabric
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from pathlib import Path

SEED = 42


def load_metabric_df() -> pd.DataFrame:
    df = metabric.read_df()
    if "duration" not in df.columns or "event" not in df.columns:
        raise ValueError(f"Colonnes manquantes. Colonnes: {list(df.columns)}")
    return df


def prepare_data(df: pd.DataFrame):
    df = df.copy()
    df = df.dropna(subset=["duration", "event"])
    df = df[df["duration"] > 0]

    durations = df["duration"].to_numpy(dtype=np.float32)
    events    = df["event"].to_numpy(dtype=np.int64)

    X_df = df.drop(columns=["duration", "event"])
    X_df = pd.get_dummies(X_df, dummy_na=True)
    X    = X_df.to_numpy(dtype=np.float32)

    return X, durations, events, list(X_df.columns)


def create_cv_splits(X, durations, events, n_splits=5):
    """
    Crée les splits 5-fold selon la procédure de l'article :
    - Fold TEST    = fold k
    - Fold VAL     = fold (k+1) % n_splits
    - Folds TRAIN  = les 3 folds restants
    """
    skf          = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                   random_state=SEED)
    all_fold_idx = [test_idx
                    for _, test_idx in skf.split(X, events)]

    cv_splits = []
    for k in range(n_splits):

        test_idx  = all_fold_idx[k]
        val_idx   = all_fold_idx[(k + 1) % n_splits]
        train_idx = np.concatenate([
            all_fold_idx[j]
            for j in range(n_splits)
            if j != k and j != (k + 1) % n_splits
        ])

        # Normalisation
        scaler  = StandardScaler()
        X_train = scaler.fit_transform(X[train_idx]).astype(np.float32)
        X_val   = scaler.transform(X[val_idx]).astype(np.float32)
        X_test  = scaler.transform(X[test_idx]).astype(np.float32)

        cv_splits.append({
            'fold'   : k,
            'X_train': X_train,  'X_val': X_val,  'X_test': X_test,
            'd_train': durations[train_idx],
            'd_val'  : durations[val_idx],
            'd_test' : durations[test_idx],
            'e_train': events[train_idx],
            'e_val'  : events[val_idx],
            'e_test' : events[test_idx],
            'scaler' : scaler
        })

    return cv_splits


def save_cv_splits(cv_splits, output_dir="cv_splits"):
    Path(output_dir).mkdir(exist_ok=True)

    for split in cv_splits:
        k = split['fold']
        for subset in ['train', 'val', 'test']:
            np.save(f"{output_dir}/X_{subset}_fold{k}.npy",
                    split[f'X_{subset}'])
            np.save(f"{output_dir}/dur_{subset}_fold{k}.npy",
                    split[f'd_{subset}'])
            np.save(f"{output_dir}/evt_{subset}_fold{k}.npy",
                    split[f'e_{subset}'])

    print(f" {len(cv_splits)} folds sauvegardés dans '{output_dir}/'")


def main():
    df                        = load_metabric_df()
    X, durations, events, _   = prepare_data(df)

    print(f"Dataset : {X.shape[0]} patients, {X.shape[1]} features")
    print(f"Event ratio : {events.mean():.3f}")

    print("\nCréation des 5 folds (train/val/test)...")
    cv_splits = create_cv_splits(X, durations, events, n_splits=5)

    print(f"  {'Fold':<6} {'Train':>8} {'Val':>8} {'Test':>8} "
          f"{'EvtR Train':>12} {'EvtR Val':>10} {'EvtR Test':>10}")
    print("  " + "-" * 66)

    for s in cv_splits:
        k = s['fold']
        print(f"  {k:<6} "
              f"{len(s['e_train']):>8} "
              f"{len(s['e_val']):>8} "
              f"{len(s['e_test']):>8} "
              f"{s['e_train'].mean():>12.3f} "
              f"{s['e_val'].mean():>10.3f} "
              f"{s['e_test'].mean():>10.3f}")

    save_cv_splits(cv_splits)
    print("\n Splits sauvegardés.")


if __name__ == "__main__":
    main()