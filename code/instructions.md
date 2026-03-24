# ============================================================================
# AUTORESEARCH: instructions.md
# ============================================================================
# Put this file + train.py + evaluate.py + data files in one folder
# Then run: claude "Read instructions.md and start experimenting"
# ============================================================================

"""
INSTRUCTIONS FOR CLAUDE CODE AGENT
===================================

GOAL: Maximize OOF ROC AUC on customer churn prediction.
Current best: 0.91928 OOF (translates to ~0.9169 on Kaggle LB)
Target: 0.9200+ OOF

RULES:
1. You may ONLY modify train.py
2. Do NOT modify evaluate.py or the data files
3. Each experiment: modify train.py, run evaluate.py, check the score
4. If score IMPROVES: git commit with message describing what changed
5. If score WORSENS or STAYS SAME: git revert, try something different
6. Run experiments continuously until stopped

WHAT TO TRY (in order of expected impact):
- XGBoost hyperparameters: max_depth (3-8), learning_rate (0.003-0.05),
  subsample (0.6-0.9), colsample_bytree (0.2-0.8), min_child_weight (1-20),
  reg_alpha (0-10), reg_lambda (0-10), gamma (0-2)
- Feature engineering: add/remove features, try new interactions
- Target encoding: vary smoothing, inner folds, stats computed
- N-fold count: try 5, 10, 15, 20 folds
- Add CatBoost with native categoricals as second model
- Add LightGBM with different hyperparams as third model
- Ensemble weights between models
- Seed averaging: train same model with multiple seeds

HOW TO RUN:
  python evaluate.py

This will:
1. Load a 50K subsample of training data (fast, ~30 sec per experiment)
2. Run the pipeline defined in train.py
3. Print a single number: OOF AUC
4. That number is what you're optimizing

FILE STRUCTURE:
  instructions.md  <- this file (read-only)
  train.py         <- THE FILE YOU MODIFY (the search space)
  evaluate.py      <- scores train.py output (read-only)
  train.csv        <- competition training data (read-only)
  test.csv         <- competition test data (read-only)
  WA_Fn-UseC_-Telco-Customer-Churn.csv <- original dataset (read-only)
"""
