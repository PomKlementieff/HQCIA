#!/usr/bin/env bash
# Every model x every dataset x 3 seeds. ~10 h in total on one RTX 4090.
set -e
cd "$(dirname "$0")"

SEEDS="42 43 44"
OUT=revision_results.csv

# baselines, HQCIA with the variational 1x1 layer, and the classical controls (Tables 7-11)
for DS in mnist fmnist digits letters balanced bymerge byclass; do
  python3 control_experiment.py --dataset $DS --out $OUT --seeds $SEEDS \
      --models fc cnn qcnn_tf naive_v2 naive_classical dr_v2 dr_classical
done

# parameter-free angle-encoding layer, form (i) of Table 12 (TFQ path; slow)
for DS in mnist fmnist; do
  python3 control_experiment.py --dataset $DS --out $OUT --seeds $SEEDS --models naive
done

# variational layer with trainable readout, form (iii) of Table 12
for DS in fmnist letters balanced; do
  python3 control_experiment.py --dataset $DS --out readout_results.csv --seeds $SEEDS --models naive_v2r
done

# branch ablation on Fashion-MNIST (Table 13)
python3 control_experiment.py --dataset fmnist --out $OUT --seeds $SEEDS \
    --models naive_v2_wo_1x1 naive_v2_wo_3x3 naive_v2_wo_5x5 naive_classical_wo_3x3 naive_classical_wo_5x5

echo "ALL DONE -> $OUT, readout_results.csv"
