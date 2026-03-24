"""
train.py — THE FILE THE AGENT MODIFIES
Must export: build_features(), get_model_configs(), train_fold()
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from itertools import combinations
from sklearn.model_selection import StratifiedKFold

TARGET = "Churn"

# ============================================================================
# HYPERPARAMETERS — Agent modifies these
# ============================================================================

XGB_PARAMS = dict(
    n_estimators=10000,     # more rounds for low learning rate
    learning_rate=0.003,    # try: 0.003, 0.005, 0.01, 0.02, 0.05
    max_depth=4,            # try: 3, 4, 5, 6, 7, 8
    subsample=0.85,         # try: 0.6, 0.7, 0.8, 0.9
    colsample_bytree=0.09,  # try: 0.2, 0.3, 0.4, 0.5, 0.6, 0.8
    min_child_weight=1,     # try: 1, 3, 5, 8, 10, 15, 20
    reg_alpha=3.0,          # try: 0, 0.5, 1, 2, 5, 10
    reg_lambda=1.0,         # try: 0, 0.5, 1, 2, 5, 10
    gamma=0.0,              # try: 0, 0.1, 0.5, 1.0, 2.0
    early_stopping_rounds=200,
    objective="binary:logistic",
    eval_metric="auc",
    verbosity=0,
    tree_method="hist",     # use "hist" for CPU, "hist" + device="cuda" for GPU
    random_state=42,
)

ALL_CATS = ["gender","SeniorCitizen","Partner","Dependents","PhoneService",
            "MultipleLines","InternetService","OnlineSecurity","OnlineBackup",
            "DeviceProtection","TechSupport","StreamingTV","StreamingMovies",
            "Contract","PaperlessBilling","PaymentMethod"]
BASE_NUMS = ["tenure","MonthlyCharges","TotalCharges"]
TOP_CATS = ["Contract","InternetService","PaymentMethod",
            "OnlineSecurity","TechSupport","PaperlessBilling"]

# Feature flags — agent can toggle these on/off
USE_FREQ_ENCODING = True
USE_ARITHMETIC = True
USE_SERVICE_COUNTS = True
USE_ORIG_PROBA = True
USE_DIGIT_FEATURES = True
USE_CUSTOM_DOMAIN = True
USE_NGRAMS = True
USE_DISTRIBUTION = True
USE_QUANTILE_DIST = True
INNER_FOLDS = 5            # try: 3, 5, 7
TE_STATS = ["min","max"]  # try adding "mean", "median"

# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

def build_features(train, orig=None):
    """Build features. Returns (train_df, feature_col_names, cat_col_names)"""
    new_nums = []
    cat_cols = []

    # Frequency encoding
    if USE_FREQ_ENCODING:
        freq_src = [train] + ([orig] if orig is not None else [])
        for col in BASE_NUMS:
            pool = pd.concat([df[col] for df in freq_src])
            freq = pool.value_counts(normalize=True)
            train[f"FREQ_{col}"] = train[col].map(freq).fillna(0).astype("float32")
            new_nums.append(f"FREQ_{col}")

    # Arithmetic
    if USE_ARITHMETIC:
        train["charges_deviation"] = (train["TotalCharges"] - train["tenure"] * train["MonthlyCharges"]).astype("float32")
        train["monthly_to_total_ratio"] = (train["MonthlyCharges"] / (train["TotalCharges"] + 1)).astype("float32")
        train["avg_monthly_charges"] = (train["TotalCharges"] / (train["tenure"] + 1)).astype("float32")
        new_nums += ["charges_deviation", "monthly_to_total_ratio", "avg_monthly_charges"]

    # Service counts
    if USE_SERVICE_COUNTS:
        svc = ["PhoneService","MultipleLines","OnlineSecurity","OnlineBackup",
               "DeviceProtection","TechSupport","StreamingTV","StreamingMovies"]
        train["service_count"] = (train[svc] == "Yes").sum(axis=1).astype("float32")
        train["has_internet"] = (train["InternetService"] != "No").astype("float32")
        train["has_phone"] = (train["PhoneService"] == "Yes").astype("float32")
        new_nums += ["service_count", "has_internet", "has_phone"]

    # ORIG_proba
    if USE_ORIG_PROBA and orig is not None:
        for col in ALL_CATS + BASE_NUMS:
            if col in orig.columns:
                tmp = orig.groupby(col)[TARGET].mean()
                feat = f"ORIG_proba_{col}"
                train[feat] = train[col].map(tmp).fillna(0.5).astype("float32")
                new_nums.append(feat)

    # WoE features from orig
    if USE_ORIG_PROBA and orig is not None:
        for col in ALL_CATS:
            if col in orig.columns:
                grp = orig.groupby(col)[TARGET]
                pos = grp.sum()
                neg = grp.count() - pos
                total_pos = orig[TARGET].sum()
                total_neg = len(orig) - total_pos
                woe = np.log((pos / total_pos + 0.0001) / (neg / total_neg + 0.0001))
                feat = f"WOE_{col}"
                train[feat] = train[col].map(woe).fillna(0).astype("float32")
                new_nums.append(feat)

    # Distribution features
    if USE_DISTRIBUTION and orig is not None:
        ch_tc = orig.loc[orig[TARGET]==1, "TotalCharges"].values
        nc_tc = orig.loc[orig[TARGET]==0, "TotalCharges"].values
        tc = train["TotalCharges"].values
        train["pctrank_nonchurner_TC"] = (np.searchsorted(np.sort(nc_tc), tc) / len(nc_tc)).astype("float32")
        train["pctrank_churner_TC"] = (np.searchsorted(np.sort(ch_tc), tc) / len(ch_tc)).astype("float32")
        train["pctrank_churn_gap_TC"] = (train["pctrank_churner_TC"] - train["pctrank_nonchurner_TC"]).astype("float32")
        new_nums += ["pctrank_nonchurner_TC", "pctrank_churner_TC", "pctrank_churn_gap_TC"]

    # Quantile distances
    if USE_QUANTILE_DIST and orig is not None:
        for col_name in ["TotalCharges", "tenure"]:
            ch_v = orig.loc[orig[TARGET]==1, col_name].values
            nc_v = orig.loc[orig[TARGET]==0, col_name].values
            pfx = col_name[:2].upper()
            for ql, qv in [("q05", 0.05), ("q10", 0.10), ("q25", 0.25), ("q50", 0.50), ("q75", 0.75), ("q90", 0.90), ("q95", 0.95)]:
                chq = np.quantile(ch_v, qv); ncq = np.quantile(nc_v, qv)
                train[f"dist_ch_{pfx}_{ql}"] = np.abs(train[col_name] - chq).astype("float32")
                train[f"dist_nc_{pfx}_{ql}"] = np.abs(train[col_name] - ncq).astype("float32")
                new_nums += [f"dist_ch_{pfx}_{ql}", f"dist_nc_{pfx}_{ql}"]

    # Custom domain
    if USE_CUSTOM_DOMAIN:
        train["ContractEncoded"] = train["Contract"].map({"Month-to-month":0,"One year":1,"Two year":2})
        train["InternetEncoded"] = train["InternetService"].map({"No":0,"DSL":1,"Fiber optic":2}).fillna(0)
        train["IsAutoPay"] = train["PaymentMethod"].isin(["Bank transfer (automatic)","Credit card (automatic)"]).astype(int)
        train["IsElecCheck"] = (train["PaymentMethod"] == "Electronic check").astype(int)
        train["TenureLog"] = np.log1p(train["tenure"]).astype("float32")
        train["ChargePerService"] = (train["MonthlyCharges"] / (train.get("service_count", 1) + 1)).astype("float32")
        train["ChargePerTenure"] = (train["MonthlyCharges"] / (train["tenure"] + 1)).astype("float32")
        train["TenureContract"] = (train["tenure"] * train["ContractEncoded"]).astype("float32")
        train["mc_x_tenure"] = (train["MonthlyCharges"] * train["tenure"]).astype("float32")
        new_nums += ["ContractEncoded","InternetEncoded","IsAutoPay","IsElecCheck","TenureLog",
                     "ChargePerService","ChargePerTenure","TenureContract",
                     "mc_x_tenure"]

    # Digit features
    if USE_DIGIT_FEATURES:
        for col, prefix in [("tenure","t"), ("MonthlyCharges","mc"), ("TotalCharges","tc")]:
            v = train[col]
            train[f"{prefix}_mod10"] = v % 10
            train[f"{prefix}_first_digit"] = v.astype(int).astype(str).str[0].astype(int)
            new_nums += [f"{prefix}_mod10", f"{prefix}_first_digit"]

    # N-grams
    if USE_NGRAMS:
        for c1, c2 in combinations(TOP_CATS, 2):
            col = f"BG_{c1}_{c2}"
            train[col] = (train[c1].astype(str) + "_" + train[c2].astype(str)).astype("category")
            cat_cols.append(col)

    # Num-as-category for TE (disabled — too many unique values)
    num_as_cat = []

    all_feature_cols = BASE_NUMS + ALL_CATS + new_nums + num_as_cat + cat_cols
    all_cat_cols = ALL_CATS + num_as_cat + cat_cols

    return train, all_feature_cols, all_cat_cols


def get_model_configs():
    """Return dict of model configs. Agent can add/remove models."""
    configs = {
        "xgb": {
            "type": "xgb",
            "params": XGB_PARAMS.copy(),
        },
    }
    # CatBoost tried but underperforms (~0.79) on TE-encoded features
    # configs["catboost"] = {
    #     "type": "catboost",
    #     "iterations": 3000,
    #     "learning_rate": 0.05,
    #     "depth": 8,
    # }
    return configs


def train_fold(Xtr, ytr, Xva, yva, Xte, config, feature_cols, cat_cols):
    """Train one fold, return validation predictions."""
    te_rm = cat_cols[:]

    # Target encoding (fold-safe: computed from Xtr only)
    for c in cat_cols:
        if c in Xtr.columns:
            te = Xtr.groupby(c, observed=False)[TARGET].mean()
            feat = f"TE_{c}"
            Xtr[feat] = Xtr[c].map(te).fillna(0.5).astype("float32")
            Xva[feat] = Xva[c].map(te).fillna(0.5).astype("float32")

    # TE stats
    for c in cat_cols:
        if c in Xtr.columns:
            for stat in TE_STATS:
                te = Xtr.groupby(c, observed=False)[TARGET].agg(stat)
                feat = f"TE_{c}_{stat}"
                Xtr[feat] = Xtr[c].map(te).fillna(0).astype("float32")
                Xva[feat] = Xva[c].map(te).fillna(0).astype("float32")

    # Drop raw categoricals
    drop = [c for c in te_rm + [TARGET, "id"] if c in Xtr.columns]
    Xtr_m = Xtr.drop(columns=drop, errors="ignore")
    Xva_m = Xva.drop(columns=drop, errors="ignore")

    # Ensure numeric
    for df in [Xtr_m, Xva_m]:
        for c in df.columns:
            if not pd.api.types.is_numeric_dtype(df[c]):
                df[c] = pd.to_numeric(df[c], errors="coerce")
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.fillna(0, inplace=True)

    cols = Xtr_m.columns.tolist()
    Xva_m = Xva_m[cols]

    if config["type"] == "xgb":
        params = config["params"]
        model = xgb.XGBClassifier(**params)
        model.fit(Xtr_m, ytr, eval_set=[(Xva_m, yva)], verbose=0)
        return model.predict_proba(Xva_m)[:, 1]

    elif config["type"] == "catboost":
        from catboost import CatBoostClassifier
        model = CatBoostClassifier(
            iterations=config.get("iterations", 2000),
            learning_rate=config.get("learning_rate", 0.04),
            depth=config.get("depth", 6),
            random_seed=42, verbose=0
        )
        model.fit(Xtr_m, ytr, eval_set=(Xva_m, yva), early_stopping_rounds=100, verbose=False)
        return model.predict_proba(Xva_m)[:, 1]

    else:
        raise ValueError(f"Unknown model type: {config['type']}")
