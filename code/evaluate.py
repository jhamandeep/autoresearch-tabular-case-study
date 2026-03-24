#!/usr/bin/env python3
"""
evaluate.py — FIXED. Do not modify.
Loads a 50K subsample, runs train.py pipeline, prints OOF AUC.
"""
import time, sys, os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

# ── Load data ──
SEED = 42
SAMPLE_SIZE = 50000  # 50K for fast iteration (~30 sec per experiment)

data_dir = os.path.dirname(os.path.abspath(__file__))
train_path = os.path.join(data_dir, "train.csv")
orig_path = os.path.join(data_dir, "WA_Fn-UseC_-Telco-Customer-Churn.csv")

if not os.path.exists(train_path):
    print(f"ERROR: {train_path} not found. Copy train.csv to this folder.")
    sys.exit(1)

print(f"Loading data...")
train_full = pd.read_csv(train_path)
train_full["Churn"] = train_full["Churn"].map({"No": 0, "Yes": 1}).astype(int)
train_full["TotalCharges"] = pd.to_numeric(train_full["TotalCharges"], errors="coerce").fillna(0)

# Subsample for speed
np.random.seed(SEED)
idx = np.random.choice(len(train_full), min(SAMPLE_SIZE, len(train_full)), replace=False)
train = train_full.iloc[idx].reset_index(drop=True)
y = train["Churn"].values

orig = None
if os.path.exists(orig_path):
    orig = pd.read_csv(orig_path)
    orig["Churn"] = orig["Churn"].map({"No": 0, "Yes": 1}).fillna(0).astype(int)
    orig["TotalCharges"] = pd.to_numeric(orig["TotalCharges"], errors="coerce")
    orig["TotalCharges"].fillna(orig["TotalCharges"].median(), inplace=True)
    if "customerID" in orig.columns:
        orig.drop(columns=["customerID"], inplace=True)

print(f"Data: {len(train):,} rows ({SAMPLE_SIZE:,} subsample), {train['Churn'].mean():.1%} churn")

# ── Run pipeline from train.py ──
t0 = time.time()
try:
    from train import build_features, get_model_configs, train_fold
except ImportError as e:
    print(f"ERROR: Cannot import from train.py: {e}")
    print("train.py must define: build_features(train, orig), get_model_configs(), train_fold(Xtr, ytr, Xva, yva, Xte, config)")
    sys.exit(1)

# Build features
train, feature_cols, cat_cols = build_features(train, orig)
configs = get_model_configs()

# K-fold evaluation
N_FOLDS = 5  # fixed for fast evaluation
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

all_oof = {}
for cfg_name, cfg in configs.items():
    all_oof[cfg_name] = np.zeros(len(train))

for fi, (tri, vai) in enumerate(skf.split(train, y)):
    Xtr = train.iloc[tri].copy()
    ytr = y[tri]
    Xva = train.iloc[vai].copy()
    yva = y[vai]

    for cfg_name, cfg in configs.items():
        try:
            va_pred = train_fold(Xtr, ytr, Xva, yva, None, cfg, feature_cols, cat_cols)
            all_oof[cfg_name][vai] = va_pred
        except Exception as e:
            print(f"  ERROR in {cfg_name} fold {fi}: {e}")
            all_oof[cfg_name][vai] = 0.5

# ── Score ──
elapsed = time.time() - t0
print(f"\nResults ({elapsed:.1f}s):")
best_name, best_auc = None, 0
for cfg_name, oof in all_oof.items():
    auc = roc_auc_score(y, oof)
    print(f"  {cfg_name:20s}: {auc:.6f}")
    if auc > best_auc:
        best_auc = auc
        best_name = cfg_name

# Rank blend if multiple models
if len(all_oof) > 1:
    from scipy.stats import rankdata
    blend = np.mean([rankdata(oof) / len(y) for oof in all_oof.values()], axis=0)
    blend_auc = roc_auc_score(y, blend)
    print(f"  {'rank_blend':20s}: {blend_auc:.6f}")
    if blend_auc > best_auc:
        best_auc = blend_auc
        best_name = "rank_blend"

print(f"\n{'='*40}")
print(f"  BEST: {best_name} = {best_auc:.6f}")
print(f"  TIME: {elapsed:.1f}s")
print(f"{'='*40}")
