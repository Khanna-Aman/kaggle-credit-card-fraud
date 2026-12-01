# Experiment log

Every number here is ROC-AUC. "CV" is out-of-fold AUC on the frozen 5-fold split (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, saved by `src/folds.py`). Single models report the pooled out-of-fold AUC; stacks report the mean of the five held-out fold AUCs. Public and private scores are the Kaggle leaderboard values.

## Submissions

| # | File | What it is | CV | Public | Private | Private − CV |
|---|---|---|---|---|---|---|
| 1 | `sub01_lgb_raw_d2` | Depth-2 LightGBM, 24 raw columns | 0.94812 | 0.94843 | 0.94520 | −0.00292 |
| 2 | `sub02_lgb_fe_lean_l3_bag3` | 3-leaf LightGBM on the lean digit + BPE features, 3 seeds | 0.95072 | 0.95126 | 0.94787 | −0.00285 |
| 3 | `sub03_wide237_C01_zones` | Logistic stack, 237 members, C = 0.01, zones | 0.95262 | 0.95283 | 0.94952 | −0.00310 |
| 4 | `sub04_wide299_C01_zones` | Logistic stack, 299 members, C = 0.01, zones (**final pick 1**) | 0.95264 | 0.95286 | 0.94953 | −0.00311 |
| 5 | `sub05_wide299_C01_nozones` | Same stack without zones (**final pick 2**) | 0.95260 | 0.95283 | 0.94955 | −0.00305 |

Final leaderboard: **#101 of 3,769 (0.94953)**. Public leaderboard at the deadline: #938 (0.95286). Private #1 scored 0.95019.

CV ordered the submissions correctly from the baseline to the stacks. The three stacks sat within 0.00003 of each other on CV and on private, inside the noise, so their order among themselves carries no signal.

## Feature ablations (single shallow LightGBM)

| ID | Feature set | Features | CV | vs previous |
|---|---|---|---|---|
| M01 | Raw 24 columns (baseline) | 24 | 0.948122 | |
| FE1 | + group A: exact-value frequency, nested target encoding | 149 | 0.948868 | +0.000746 |
| FE2 | + group B: truncated-digit keys + GPT-2 BPE token encodings | 323 | 0.950459 | +0.001591 |
| FE3 | + group C: domain ratios, pairs, group aggregates | 415 | 0.950131 | −0.000328 |
| FE4 | + group D: original-dataset lookups and model | 464 | 0.949835 | −0.000296 |
| FE5 | A + B + D (no C) | 372 | 0.949566 | |
| FE6 | Lean: raw + 6 cents keys + 20 digit encodings, 4 leaves | 90 | 0.950330 | |
| FE7 | Lean + 18 BPE token encodings, 4 leaves | 108 | 0.950381 | +0.000051 |
| FE8 | Same, 3 leaves, smoothing 20 | 108 | 0.950528 | +0.000147 |
| FE9 | Same, 3 leaves, smoothing 100 | 108 | 0.950460 | −0.000068 |
| M02 | FE8 settings, 3 seeds, refit on all rows | 108 | 0.950715 | |

Groups C and D lowered CV, so every later model uses the lean set (`src/lean_ablate.py`).

## Own models (all on the same folds)

| Model | Script | CV |
|---|---|---|
| `lgb_raw_d2` | `train_lgb_baseline.py` | 0.948122 |
| `lgb_fe_lean_l3_bag3` | `train_lgb_fe.py` | 0.950715 |
| `glm_sparse_v1` | `train_glm.py` | 0.950149 |
| `lgb_glm_offset` | `train_lgb_suite.py` | 0.950429 |
| `lgb_extra_trees` | `train_lgb_suite.py` | 0.949873 |
| `xgb_fe_d2` | `train_xgb.py` | 0.950416 |
| `xgb_glm_offset` | `train_xgb.py` | 0.950403 |
| `xgb_lossguide` | `train_xgb.py` | 0.948714 |
| `cat_fe_d3` | `train_cat.py` | 0.950168 |
| `cat_glm_offset` | `train_cat.py` | 0.950442 |
| `nn_plr_v1` | `train_nn_plr.py` | 0.949721 |
| `realmlp_v1` | `train_pytabkit.py` | 0.949194 (rejected: OOF-vs-test gap 0.053) |
| `tabm_v1` | `train_pytabkit.py` | 0.949461 (trained after the final stack) |
| `lm_tf_v1` | `experiments/train_target_first_lm.py` | 0.943842 (fold 0 only, unfinished) |

## Member library audit (`src/build_library.py`)

Counts from the last build, which also includes `tabm_v1`.

| Step | Columns |
|---|---|
| Candidate columns from 32 public sources (of 37 downloaded) + 13 own models | 456 |
| Rejected: no matching test column | 47 |
| Rejected: too few unique values | 21 |
| Rejected: weak (AUC < 0.93) | 13 |
| Rejected: AUC < 0.5 | 7 |
| Rejected: OOF and test disagree (rank-correlation gap > 0.03) | 4 |
| Rejected: too high (AUC > 0.9521, a stack or a leak) | 4 |
| Rejected: a fold below 0.93 | 2 |
| Rejected: non-finite values | 1 |
| Passed every check | 357 |
| Removed as near-duplicates (rank correlation > 0.99995) | 40 |
| In the library | 317 |
| Excluded by name in `src/stack.py` (stacks, blends, meta-models) | 17 |
| Left for stacking | 300 |
| **Members in the submitted stack** (built before TabM was trained) | **299** (288 public, 11 own) |

## Stack experiments (`src/stack.py`)

| ID | Members | CV, fold mean | Change |
|---|---|---|---|
| S01 | 237 (public packs + 2 own) | 0.952622 | |
| S02 | 290 (6 more packs + 8 notebook outputs) | 0.952636 | +0.000014 |
| S03 | 299 (+ 9 more own models) | 0.952643 | +0.000007 |
| S04 | S03 without zones | 0.952603 | zones are worth +0.00004, better on 5 of 5 folds |
| S05 | 300 (+ TabM) | 0.952633 | −0.000010, not submitted |

Best single member: 0.951595 (a public GLM-boosted model). Plain mean of all members: 0.951009. The stack adds about +0.001 over the best single member.

Re-running `src/stack.py` gives the same CV to within 0.000002; the difference comes from the multi-threaded solver.

## What did not help

- **More members from the same model families.** The 237 → 290 → 299 → 300 steps each moved CV by about 0.00001, inside the noise.
- **Zones on the private board.** +0.00004 on CV, −0.00002 on private (sub04 vs sub05): noise in both directions.
- **A target-first transformer.** Fold 0 reached 0.9438 after 50 minutes on the Mac GPU, well below the tree models; not pursued.
