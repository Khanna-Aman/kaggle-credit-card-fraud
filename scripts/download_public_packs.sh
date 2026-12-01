#!/usr/bin/env bash
# Download the public out-of-fold (OOF) / test prediction packs that other Kagglers shared during the competition.
# They are untrusted data: each goes into its own folder, and build_library.py loads them only as arrays and tables
# (np.load with allow_pickle=False, read_csv, read_parquet). Nothing in them is executed.
# Authors can update their datasets, so a later download may differ from the versions used in November 2026.
set -euo pipefail
cd "$(dirname "$0")/.."
KAGGLE="${KAGGLE:-kaggle}"

DATASETS=(
  alexchilton/s6e11-frozen-public-banks
  alexchilton/s6e11-oof-predictions
  amanatar/s6e11-rank1-q17-meta-bundle
  amanatar/s6e11-sovereign-095423-simplex-and-oof-vault
  amanatar/s6e11-sovereign-oof-test-and-orthogonal-vault
  bizziberri/s6e11-digit-te-shallow-trees-oof
  busyaprime/s6e11-33-own-members
  dariushafshar/s6e11-golem-oof-library
  dariushafshar/s6e11-gpu-oof-members
  goodpjw2008/s6e11-compact-lm-seed7
  goodpjw2008/s6e11-fraud-series-artifacts
  goodpjw2008/s6e11-oof-bank
  goodpjw2008/s6e11-target-first-gpt2-seed-2026
  hosen42/s6e11-e1-inputs-public
  malyshevdanil/s6e11-cv-only-generalization-reserve
  malyshevdanil/s6e11-pooled-stack-v9
  masayakawamata/s6e11-gpt2-target-first-oof
  masayakawamata/s6e11-public-stack-v10-outputs
  masayakawamata/s6e11-tabpack-cpu-starter-predictions
  mathsonchain/s6e11-fraud-oof-test-17-single-models
  mayankraaz/s6e11-fraud-lab-reproducible-predictions
  megayak/s6e11-target-first-lm
  next2060/s6e11-next2060-oof
  queyrusi/fraud-shared-digit-cnn-weights
  sadamtorres/ps-s6e11-tabpfn-gbdt-oof-test-pairs
  sometimessubodh/ps6e11-dataset
  wenimohamed/s6e11-diverse-bpe-realmlp-tabm-oof-pack
  wguesdon/s6e11-tree-ensemble-predictions
  xiffly/s6e11-eleven-models-oof-0-951227
)
NOTEBOOKS=(
  davutkursun/s6e11-one-xgboost-no-public-files-lb-0-9514
  davutkursun/s6e11-tfms-on-2xt4-do-they-add-to-the-stack
  debshibaditya/s6e11-64-models-later-what-actually-moves-auc
  evgendvorkin/s6e11-deep-eda-wide-lm-stack-oof-0-952642
  megayak/s6e11-per-value-digit-te-shallow-tree-stack
  sameershaikh27/s6e11-fraud-glm-boost-on-ten-folds
  tudorbeloiu/124-model-oof-validated-stack-lb-0-95305
  yekenot/ps-s6-e11-realmlp-pytabkit
)

for d in "${DATASETS[@]}"; do
  out="data/public_oof/${d/\//__}"
  if [ -f "$out/.done" ]; then echo "skip $d"; continue; fi
  mkdir -p "$out"
  if "$KAGGLE" datasets download -d "$d" -p "$out" --unzip -q; then touch "$out/.done"; echo "ok   $d"; else echo "FAIL $d"; fi
done
for k in "${NOTEBOOKS[@]}"; do
  out="data/public_kernels/${k/\//__}"
  if [ -f "$out/.done" ]; then echo "skip $k"; continue; fi
  mkdir -p "$out"
  if "$KAGGLE" kernels output "$k" -p "$out" -q; then touch "$out/.done"; echo "ok   $k"; else echo "FAIL $k"; fi
done
