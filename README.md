# Subtractive Search in a Mature Tabular Pipeline
### A Case Study Using Autonomous Experimentation (Karpathy's Autoresearch)

[![Paper](https://img.shields.io/badge/Paper-PDF-red)](paper/autoresearch_paper_final.pdf)
[![Experiment Report](https://img.shields.io/badge/Report-Markdown-blue)](EXPERIMENT_REPORT.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## TL;DR

We applied [Karpathy's autoresearch](https://github.com/karpathy/autoresearch) pattern to a Kaggle XGBoost pipeline (594K rows, churn prediction). Over **116 autonomous experiments** across 3 sessions (~6-7 hours), the agent found **+0.014 AUC** improvement. **Half of this gain came from removing one feature group** that was never questioned across 16 prior manual iterations.

The finding itself is not surprising—target encoding continuous variables with thousands of unique values creates noise. What's notable is that a mature, actively-maintained pipeline carried this noise through 10 successive versions without anyone testing its removal.

**The contribution is behavioral, not algorithmic:** iterative ML workflows have an additive bias. Autonomous loops don't.

---

## Key Result

![AUC Progress](paper/figures/auc_progress.png)

*The red band at commit 16 (EXP 44) marks the single largest improvement: removing noisy target-encoded continuous variables. This one subtraction exceeded 43 prior hyperparameter tuning experiments combined.*

---

## Full Experiment Dashboard

![Dashboard](paper/figures/dashboard.png)

*116 experiments visualized. Top: committed (circles) vs reverted (crosses). Middle: success rates by category and score distribution. Bottom: per-experiment delta and hyperparameter evolution showing the discontinuity at EXP 44.*

---

## Numbers

| Metric | Value |
|--------|-------|
| Total experiments | 116 |
| Committed improvements | 37 (31.9%) |
| Reverted | 79 (68.1%) |
| Runtime | ~6-7 hours (3 sessions) |
| Baseline AUC (subsample) | 0.902892 |
| Final AUC (subsample) | 0.916721 |
| **Total gain** | **+0.013829** |
| Gain from feature removal | +0.0069 (~50%) |
| Gain from hyperparameter tuning | +0.0068 (~49%) |
| Gain from feature addition | +0.0001 (~1%) |
| Best Kaggle LB (manual pipeline) | 0.91760 |

---

## The Central Finding

### What was removed
The baseline pipeline included `CAT_tenure`, `CAT_MonthlyCharges`, `CAT_TotalCharges` — continuous variables cast to strings and target-encoded. With thousands of unique values, each "category" had 1-5 training samples. The resulting target statistics were noise.

### Why it wasn't caught manually
Three factors:
1. **Additive momentum** — each iteration built on the previous one; features from V7 were inherited through V16 without re-evaluation
2. **Conceptual plausibility** — target-encoding tenure "makes sense" conceptually; the error was implementation, not concept  
3. **No systematic ablation** — the manual workflow never ran feature group removal tests

### The architecture flip
After removing noise, the optimal XGBoost configuration changed fundamentally:

| Parameter | Before cleanup | After cleanup |
|-----------|---------------|--------------|
| `max_depth` | 8 | 4 |
| `min_child_weight` | 8 | 1 |
| `colsample_bytree` | 0.22 | 0.09 |
| `reg_alpha` | 3.5 | 3.0 |
| `reg_lambda` | 1.5 | 1.0 |

Noisy features required deep trees + heavy regularization. Clean features work better with shallow trees + minimal regularization. **These are different local optima.** Tuning hyperparameters on a noisy feature set converges to the wrong one.

---

## Transfer Gap (Important Negative Result)

The autoresearch ran on a **50K subsample**. When deployed on the full 594K dataset:

| Version | Full-data OOF AUC | Source |
|---------|-------------------|--------|
| V11 (manual best) | **0.91928** | Full-data tuned params |
| V18 (agent config) | 0.91809 | Subsample-tuned params |

The agent's hyperparameters (`depth=4`, `colsample=0.09`) were over-regularized for 12x more data. **Feature cleanup transferred; regularization parameters did not.** The agent found structural improvements while simultaneously overfitting the proxy evaluator.

---

## Limitations

- **One dataset, one pipeline.** No generalization claims.
- **Non-comparable evaluation.** Manual used full-data GPU; agent used 50K CPU subsample.
- **No alternative baselines.** Scripted backward elimination might find the same thing without an LLM agent.
- **Concentrated result.** 94% of improvement from one experiment. Later gains may be noise.
- **No variance estimates.** No repeated-seed analysis performed.

---

## Repository Structure

```
autoresearch-tabular-case-study/
├── README.md                          # This file
├── EXPERIMENT_REPORT.md               # Full 462-line experiment report (auto-generated)
├── paper/
│   ├── autoresearch_paper_final.pdf   # The paper (5 pages, two-column LaTeX)
│   ├── autoresearch_paper_final.tex   # LaTeX source
│   └── figures/
│       ├── auc_progress.png           # AUC trajectory (3-panel)
│       └── dashboard.png              # Full experiment dashboard (6-panel)
└── code/
    ├── train.py                       # Final optimized pipeline (agent's output)
    ├── evaluate.py                    # Fixed evaluator (50K subsample, 5-fold CV)
    └── instructions.md                # Agent instructions (autoresearch config)
```

---

## Reproducing the Experiments

### Prerequisites
- Python 3.8+
- `xgboost`, `pandas`, `numpy`, `scikit-learn`, `scipy`
- Competition data: [Kaggle PS-S6E3](https://www.kaggle.com/competitions/playground-series-s6e3)
- Original data: [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

### Run the optimized pipeline
```bash
# Place train.csv, test.csv, and WA_Fn-UseC_-Telco-Customer-Churn.csv in code/
cd code
python evaluate.py
# Expected output: OOF AUC ≈ 0.9167 (on 50K subsample)
```

### Run autoresearch yourself
```bash
cd code
git init && git add . && git commit -m "baseline"
claude --dangerously-skip-permissions \
  "Read instructions.md. Run autonomous experiments. 
   Modify train.py, run python evaluate.py.
   If AUC improves: git commit. If not: git revert.
   Do not ask for permission. Run 100 experiments."
```

---

## Competition Context

- **Competition:** [Kaggle Playground Series - Season 6, Episode 3](https://www.kaggle.com/competitions/playground-series-s6e3)
- **Task:** Binary customer churn prediction
- **Dataset:** 594,194 train rows, 254,655 test rows, 21 features
- **Metric:** ROC AUC
- **Public LB Rank 1:** 0.91758
- **Our best LB:** 0.91760

---

## Related Work

- [Karpathy's autoresearch](https://github.com/karpathy/autoresearch) — the original 630-line framework
- [Fortune: The Karpathy Loop](https://fortune.com/2026/03/17/andrej-karpathy-loop-autonomous-ai-agents-future/) — 700 experiments, 11% speedup
- [SkyPilot: Scaling autoresearch](https://blog.skypilot.co/scaling-autoresearch/) — 910 experiments on 16 GPUs
- [VentureBeat coverage](https://venturebeat.com/technology/andrej-karpathys-new-open-source-autoresearch-lets-you-run-hundreds-of-ai) — Shopify CEO's 19% gain

---

## Citation

```bibtex
@misc{jha2026autoresearch,
  title={Subtractive Search in a Mature Tabular Pipeline: 
         A Case Study Using Autonomous Experimentation},
  author={Mandeep Jha},
  year={2026},
  howpublished={\url{https://github.com/mandeepjha16/autoresearch-tabular-case-study}}
}
```

---

## License

MIT
