#!/usr/bin/env bash
# Download the competition data and the original dataset it was generated from.
# Needs the Kaggle CLI with an API token, and the competition rules accepted on kaggle.com.
# The data is not redistributed in this repository, per the competition rules.
set -euo pipefail
cd "$(dirname "$0")/.."
KAGGLE="${KAGGLE:-kaggle}"

"$KAGGLE" competitions download -c playground-series-s6e11 -p playground-series-s6e11
unzip -o -q playground-series-s6e11/playground-series-s6e11.zip -d playground-series-s6e11
rm playground-series-s6e11/playground-series-s6e11.zip

"$KAGGLE" datasets download -d uditjain13/credit-card-fraud-detection-2026 -p data/original/uditjain2026 --unzip
echo "done: playground-series-s6e11/ and data/original/"
