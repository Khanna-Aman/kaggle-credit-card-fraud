# Credit Card Fraud Detection: Kaggle Playground S6E11

**Finished #101 of 3,769 teams (top 2.7%) on the final leaderboard, up from #938 on the public one, by trusting cross-validation over the public score.**

[![CI](https://github.com/Khanna-Aman/kaggle-credit-card-fraud/actions/workflows/ci.yml/badge.svg)](https://github.com/Khanna-Aman/kaggle-credit-card-fraud/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green)](LICENSE)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/shakeup-dark.png">
  <img alt="Scatter plot of public versus private leaderboard rank for 3,769 teams. The public top 100 scatter to private ranks between #3 and #3,395; this solution moves from public #938 to private #101." src="docs/shakeup-light.png">
</picture>

> My entry in [Kaggle Playground Series S6E11: Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11) (November 2026). Independent participant work, not affiliated with or endorsed by Kaggle.

## In short

- **Task:** rank 299,984 card transactions by how likely each is to be fraud, scored by ROC-AUC. Training data: 699,960 labelled rows, 1.67% fraud, 24 columns, synthetic data generated from an original 20,000-row dataset.
- **Result:** private score 0.94953, rank #101 of 3,769. The winner scored 0.95019.
- **Method:** a heavily regularised logistic-regression stack over 299 sets of out-of-fold predictions: 11 models of my own and 288 shared publicly by other competitors. Every shared file was audited first, and anything leaky, inconsistent or fitted to the public leaderboard was rejected.
- **What decided it:** never choosing a submission by its public score. The public top 10 finished anywhere from private #64 to #1,907. Nine of the private top 10 came from public ranks #283 to #849, the same middle of the board where this solution sat.

## Why the public leaderboard misled

During the competition, Kaggle scores each submission on 20% of the test rows (about 60,000) and shows that score on the public leaderboard. Many teams submit dozens of times and keep whatever raises it, which fits the noise in those 60,000 rows. The final ranking uses the other 80%.

Public #1 scored 0.98888, far above anything achievable on held-out data. It finished #1,907. Of the public top 100, only 6 stayed in the private top 100, and 73 of the private top 100 came from outside the public top 500.

The defence is simple to state and hard to stick to: judge every change by cross-validation on the 699,960 labelled rows, and treat the public score only as a sanity check.

## How I kept the score honest

1. **One frozen split, used everywhere.** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, saved once by [`src/folds.py`](src/folds.py). The public prediction packs used the same split, so each out-of-fold prediction comes from a model that never saw that row's label. The stacker is then scored on whole folds it was not fitted on.
2. **Audit every shared file before trusting it.** [`src/build_library.py`](src/build_library.py) paired 456 candidate prediction columns (out-of-fold and test) from 32 public sources and my own models. It rejected:
   - columns that scored **higher than any honest single model** (AUC above 0.9521): the signature of a hidden stack or a leak;
   - columns whose **out-of-fold and test predictions disagree** (rank correlation with a reference model differs by more than 0.03): the signature of a test file tuned to the public leaderboard, or of a mismatched pair;
   - weak, broken, unpaired or near-duplicate columns, and any column with a fold below 0.93.

   [`src/stack.py`](src/stack.py) then drops derived files by name (stacks, blends, meta-models), so no member is itself a fitted combination. 299 members remained. Downloaded files are loaded only as arrays and tables, never executed or unpickled.
3. **A simple, heavily regularised stacker.** Logistic regression on logit-transformed ranks with C = 0.01, chosen by held-out CV. With about 300 correlated members, a more flexible combiner has more room to overfit than to gain.
4. **Label-safe post-processing.** "Zero-fraud zones" push down rows in feature regions (for example, very low merchant risk) where no fraud appears in training. The thresholds come only from the folds being fitted, and the zones improved all 5 held-out folds. A unit test checks that a zone never covers a known fraud from its fitting rows.
5. **Final picks by CV, with a hedge.** Pick 1: the best-CV stack, with zones. Pick 2: the same stack without zones, in case the zones failed on new data. No pick was based on public score.

### Did it hold up?

| Submission | CV | Public | Private | Private − CV |
|---|---|---|---|---|
| Depth-2 LightGBM baseline | 0.94812 | 0.94843 | 0.94520 | −0.00292 |
| Shallow LightGBM, digit + token features | 0.95072 | 0.95126 | 0.94787 | −0.00285 |
| Stack, 237 members, zones | 0.95262 | 0.95283 | 0.94952 | −0.00310 |
| **Stack, 299 members, zones (pick 1)** | **0.95264** | 0.95286 | **0.94953** | −0.00311 |
| Stack, 299 members, no zones (pick 2) | 0.95260 | 0.95283 | 0.94955 | −0.00305 |

Every submission dropped about 0.003 from CV to private, a uniform shift. CV therefore ranked them correctly from the baseline up to the stacks; the three stacks sat within 0.00003 of each other on both CV and private, inside the noise.

## What I built and what I reused

| | Built for this repo | Reused |
|---|---|---|
| **Models** | 11: LightGBM ×4, XGBoost ×3, CatBoost ×2, a sparse GLM, a neural net with periodic embeddings | 288 out-of-fold prediction sets published by 20 competitors ([credits](#credits)) |
| **Pipeline** | features, frozen folds, member audit, stacker, zones, submission checks | — |
| **Ideas** | | digit forensics, GPT-2 token encodings and GLM offsets were shared in public notebooks and discussions; the implementations here are my own |

To be direct about it: the public members carry most of the stack. Adding 9 of my models to 290 members raised CV by only 0.00001. What this repository shows is the work around those predictions: deciding which shared files are safe to use, combining them without leakage, and holding out against a misleading leaderboard.

## Features and own models

The data is synthetic, and the generator left traces in **how numbers were written**: the cents, the integer part, the leading digits. Target-encoding those digit keys, plus GPT-2 byte-pair tokens of each value as written in the CSV, lifted a single shallow LightGBM from 0.94812 to 0.95053 CV. Domain features and lookups into the original dataset *lowered* CV, so they were dropped.

| Model | CV (out-of-fold AUC) |
|---|---|
| LightGBM, 3 leaves, lean features, 3 seeds | 0.95072 |
| CatBoost, boosted from the GLM's logits | 0.95044 |
| LightGBM, boosted from the GLM's logits | 0.95043 |
| XGBoost, depth 2 | 0.95042 |
| Sparse joint GLM (splines + one-hot values, digits and tokens) | 0.95015 |
| MLP with periodic numerical embeddings (PyTorch, Apple GPU) | 0.94972 |
| Depth-2 LightGBM on raw columns (baseline) | 0.94812 |

The full log, including the ablations and what did not help, is in [`docs/results.md`](docs/results.md).

## Pipeline

```mermaid
flowchart LR
    A["Competition data<br/>699,960 labelled rows"] --> B["Frozen 5-fold split<br/>seed 42"]
    B --> C["11 own models<br/>out-of-fold + test predictions"]
    D["Public prediction packs<br/>untrusted: loaded as arrays only"] --> E["Member audit<br/>build_library.py"]
    C --> E
    E -->|"299 members"| F["Logistic stack, C = 0.01<br/>scored on held-out folds"]
    F --> G["Zero-fraud zones<br/>thresholds from fitting folds only"]
    G --> H["Rank-normalised submission<br/>make_sub.py"]
```

## Reproduce

Needs Python 3.12, a Kaggle account with an [API token](https://www.kaggle.com/docs/api), the competition rules accepted on kaggle.com, and about 8 GB of disk for the public packs.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

bash scripts/download_data.sh           # competition data + the original dataset
bash scripts/train_own_models.sh        # folds + own models (about 3.5 h on an Apple Silicon Mac)
bash scripts/download_public_packs.sh   # 37 public prediction sources
python src/build_library.py             # audit -> data/stack/{oof,test}.npy + members.csv
python src/stack.py --tag final --Cs 0.003,0.01,0.03 --save 0.01
python src/make_sub.py data/stack/stack_final_C0.01_test_zone.npy final_with_zones
```

The submitted stack was built before TabM was trained; to rebuild exactly those 299 members, delete `oof/tabm_v1_*` before `build_library.py`. Public packs can be updated by their authors, so a fresh download may differ slightly from the November 2026 versions.

**Checked before publishing:** running `src/make_sub.py` on the saved stack outputs reproduces both final submission files byte for byte, and re-running `src/stack.py` reproduces the held-out CV to within 0.000002.

## Repository layout

```
src/
  config.py, utils.py, folds.py     paths, helpers, the frozen split
  features.py, lean_ablate.py       feature engineering and the lean feature set
  train_*.py                        the 11 own models (plus RealMLP/TabM)
  build_library.py                  audit of own + public prediction columns
  stack.py                          logistic stack, zones, held-out CV
  make_sub.py                       writes and checks the submission file
experiments/                        EDA, feature ablations, early blends, an unfinished transformer
scripts/                            downloads, the training driver, the chart
tests/                              unit tests for the rank transforms and the zones
docs/                               experiment log, leaderboard data, chart
```

Competition data, downloaded packs, model outputs and submissions are not committed (see `.gitignore`).

## Lessons

- **On a small public split, the public score is a noisy, gameable metric.** A clean cross-validation setup, trusted even when it puts you at public #938, was worth 837 places here.
- **Audit shared work before stacking it.** An out-of-fold score that is too good, or out-of-fold and test predictions that disagree, flags a file that would have fitted the public board for me.
- **Know when a stack has saturated.** After about 240 diverse members, new members of known model families moved CV by about 0.00001. Only new information helps at that point, not more of the same models.

## Credits

The stack stands on prediction sets that these competitors published during the competition. Thank you.

<details>
<summary>The 27 public sources in the final stack (288 members)</summary>

| Source | Members |
|---|---|
| [goodpjw2008/s6e11-oof-bank](https://www.kaggle.com/datasets/goodpjw2008/s6e11-oof-bank) | 60 |
| [busyaprime/s6e11-33-own-members](https://www.kaggle.com/datasets/busyaprime/s6e11-33-own-members) | 52 |
| [alexchilton/s6e11-oof-predictions](https://www.kaggle.com/datasets/alexchilton/s6e11-oof-predictions) | 36 |
| [malyshevdanil/s6e11-pooled-stack-v9](https://www.kaggle.com/datasets/malyshevdanil/s6e11-pooled-stack-v9) | 25 |
| [mathsonchain/s6e11-fraud-oof-test-17-single-models](https://www.kaggle.com/datasets/mathsonchain/s6e11-fraud-oof-test-17-single-models) | 17 |
| [sadamtorres/ps-s6e11-tabpfn-gbdt-oof-test-pairs](https://www.kaggle.com/datasets/sadamtorres/ps-s6e11-tabpfn-gbdt-oof-test-pairs) | 13 |
| [xiffly/s6e11-eleven-models-oof-0-951227](https://www.kaggle.com/datasets/xiffly/s6e11-eleven-models-oof-0-951227) | 11 |
| [sometimessubodh/ps6e11-dataset](https://www.kaggle.com/datasets/sometimessubodh/ps6e11-dataset) | 10 |
| [megayak/s6e11-per-value-digit-te-shallow-tree-stack](https://www.kaggle.com/code/megayak/s6e11-per-value-digit-te-shallow-tree-stack) (notebook) | 8 |
| [dariushafshar/s6e11-golem-oof-library](https://www.kaggle.com/datasets/dariushafshar/s6e11-golem-oof-library) | 8 |
| [amanatar/s6e11-rank1-q17-meta-bundle](https://www.kaggle.com/datasets/amanatar/s6e11-rank1-q17-meta-bundle) | 7 |
| [wenimohamed/s6e11-diverse-bpe-realmlp-tabm-oof-pack](https://www.kaggle.com/datasets/wenimohamed/s6e11-diverse-bpe-realmlp-tabm-oof-pack) | 6 |
| [bizziberri/s6e11-digit-te-shallow-trees-oof](https://www.kaggle.com/datasets/bizziberri/s6e11-digit-te-shallow-trees-oof) | 6 |
| [davutkursun/s6e11-tfms-on-2xt4-do-they-add-to-the-stack](https://www.kaggle.com/code/davutkursun/s6e11-tfms-on-2xt4-do-they-add-to-the-stack) (notebook) | 5 |
| [goodpjw2008/s6e11-fraud-series-artifacts](https://www.kaggle.com/datasets/goodpjw2008/s6e11-fraud-series-artifacts) | 4 |
| [sameershaikh27/s6e11-fraud-glm-boost-on-ten-folds](https://www.kaggle.com/code/sameershaikh27/s6e11-fraud-glm-boost-on-ten-folds) (notebook) | 3 |
| [davutkursun/s6e11-one-xgboost-no-public-files-lb-0-9514](https://www.kaggle.com/code/davutkursun/s6e11-one-xgboost-no-public-files-lb-0-9514) (notebook) | 3 |
| [dariushafshar/s6e11-gpu-oof-members](https://www.kaggle.com/datasets/dariushafshar/s6e11-gpu-oof-members) | 3 |
| [queyrusi/fraud-shared-digit-cnn-weights](https://www.kaggle.com/datasets/queyrusi/fraud-shared-digit-cnn-weights) | 2 |
| [next2060/s6e11-next2060-oof](https://www.kaggle.com/datasets/next2060/s6e11-next2060-oof) | 2 |
| [megayak/s6e11-target-first-lm](https://www.kaggle.com/datasets/megayak/s6e11-target-first-lm) | 1 |
| [goodpjw2008/s6e11-target-first-gpt2-seed-2026](https://www.kaggle.com/datasets/goodpjw2008/s6e11-target-first-gpt2-seed-2026) | 1 |
| [goodpjw2008/s6e11-compact-lm-seed7](https://www.kaggle.com/datasets/goodpjw2008/s6e11-compact-lm-seed7) | 1 |
| [masayakawamata/s6e11-public-stack-v10-outputs](https://www.kaggle.com/datasets/masayakawamata/s6e11-public-stack-v10-outputs) | 1 |
| [masayakawamata/s6e11-tabpack-cpu-starter-predictions](https://www.kaggle.com/datasets/masayakawamata/s6e11-tabpack-cpu-starter-predictions) | 1 |
| [mayankraaz/s6e11-fraud-lab-reproducible-predictions](https://www.kaggle.com/datasets/mayankraaz/s6e11-fraud-lab-reproducible-predictions) | 1 |
| [yekenot/ps-s6-e11-realmlp-pytabkit](https://www.kaggle.com/code/yekenot/ps-s6-e11-realmlp-pytabkit) (notebook) | 1 |

</details>

Notebooks that shaped the approach: [Fraud Signal Lab: GPT-2 and GLM fusion](https://www.kaggle.com/code/malyshevdanil/fraud-signal-lab-gpt-2-and-glm-fusion) by malyshevdanil, [shallow-tree stack](https://www.kaggle.com/code/alexchilton/credit-card-fraud-lb-0-9550-shallow-tree-stack) by alexchilton, and [Will the top survive private?](https://www.kaggle.com/code/asteriospanoras/s6e11-lb-0-95799-will-the-top-survive-private) by asteriospanoras, which tested public-board fitting against held-out data. The original data is [uditjain13/credit-card-fraud-detection-2026](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026).

## License

Code: [Apache 2.0](LICENSE). The competition data is not included, per the competition rules. The public prediction packs belong to their authors and are not redistributed here; `scripts/download_public_packs.sh` fetches them from Kaggle.
