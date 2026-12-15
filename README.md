# HQCIA — Does the Quantum Branch Matter?

Code and per-seed results for

> S.-W. Park, S.-H. Jung, C.-B. Sim, *Does the Quantum Branch Matter? A Controlled Study of Hybrid Quantum-Classical Inception Modules for Image Classification*, International Journal of Computational Intelligence Systems (under revision).

Every number, table and figure in Section 5 of the paper is generated from the per-seed results in `results/` by the scripts in this repository.

## Summary

HQCIA is an Inception-style module in which the 3×3 and 5×5 branches are classical convolutions and the 1×1 branch is a single-qubit variational circuit with data re-uploading. Because exactly one branch is quantum, the module admits an exact control: the identical module with the quantum 1×1 branch replaced by a classical 1×1 convolution, everything else held fixed.

On six EMNIST subsets and Fashion-MNIST at 10×10 resolution, three seeds per model:

- The hybrid module outperforms a four-qubit single-kernel QCNN on every dataset, by 1.1–4.2 points (Welch *t*-test, *p* < 0.02 each).
- The classical-control module matches or slightly exceeds the quantum one on every dataset and in 40 of 42 seed-level pairs. Removing the quantum 1×1 branch does not reduce accuracy; removing either classical branch does.
- The outcome is the same for three forms of the quantum layer: parameter-free angle encoding, the variational circuit, and the variational circuit with a trainable readout.

The accuracy of the module comes from its classical multi-scale branches. The paper reports this as a controlled negative result and argues that a same-module classical control, multiple seeds and a branch ablation should accompany any claim that a quantum layer contributes to a hybrid network.

<p align="center"><img src="docs/inception_module.png" width="640" alt="HQCIA naive Inception module"></p>

## Main result (Table 7 of the paper)

Top-1 test accuracy (%), mean ± s.d. over seeds 42/43/44. Q = quantum 1×1 branch, C = classical 1×1 control.

| Dataset | FC | CNN 2×2 | QCNN 2×2 | Naïve-Q | Naïve-C | DR-Q | DR-C |
|---|---|---|---|---|---|---|---|
| MNIST | 97.05 ± 0.16 | 98.09 ± 0.23 | 96.96 ± 0.08 | 98.44 ± 0.24 | **98.58 ± 0.13** | 98.38 ± 0.33 | **98.72 ± 0.04** |
| Fashion | 84.40 ± 0.23 | 86.89 ± 0.05 | 83.15 ± 0.17 | 87.13 ± 0.39 | **87.65 ± 0.09** | 86.77 ± 0.34 | **87.73 ± 0.10** |
| Digits | 97.83 ± 0.03 | 98.67 ± 0.10 | 97.82 ± 0.03 | 98.92 ± 0.06 | **99.03 ± 0.04** | 98.98 ± 0.06 | **99.03 ± 0.02** |
| Letters | 86.65 ± 0.29 | 89.39 ± 0.24 | 86.56 ± 0.19 | 90.75 ± 0.22 | **91.13 ± 0.01** | 90.63 ± 0.12 | **91.30 ± 0.13** |
| Balanced | 82.29 ± 0.10 | 82.51 ± 0.13 | 81.56 ± 0.07 | 84.28 ± 0.09 | **84.75 ± 0.15** | 84.04 ± 0.29 | **84.46 ± 0.15** |
| ByMerge | 86.56 ± 0.11 | 87.86 ± 0.13 | 85.48 ± 0.11 | 88.03 ± 0.04 | **88.44 ± 0.10** | 88.45 ± 0.18 | **88.81 ± 0.12** |
| ByClass | 83.66 ± 0.15 | 84.10 ± 0.21 | 81.69 ± 0.22 | 84.44 ± 0.21 | **84.81 ± 0.10** | 85.08 ± 0.22 | **85.13 ± 0.28** |

As an external reference point, the released HQICNN model of Wu and Zhang (2025), run unchanged under its own protocol, reaches 93.66 ± 0.27 on MNIST and 79.57 ± 0.40 on Fashion-MNIST (Section 5.2 of the paper explains why this is a reference point rather than a verdict).

<p align="center"><img src="docs/convergence_naive.png" width="900" alt="Test error per epoch, naive family"></p>

Test error per epoch for the naïve family (mean ± s.d. over three seeds; `make_convergence_figs.py`). The quantum-1×1 and classical-1×1 curves lie on top of each other on every dataset.

## Models

| Key | Model | Name in the paper |
|---|---|---|
| `fc` | fully connected network | FC |
| `cnn` | single 2×2 classical convolution | CNN 2×2 |
| `qcnn_tf` | 2×2 quanvolution, four qubits, statevector kernel | QCNN 2×2 |
| `qcnn` | the same model on the TensorFlow Quantum path (slow; cross-check only) | — |
| `naive_v2`, `dr_v2` | HQCIA with the single-qubit variational 1×1 layer | Naïve-Q, DR-Q |
| `naive_classical`, `dr_classical` | identical modules with a classical 1×1 Conv2D | Naïve-C, DR-C |
| `naive_v2r`, `dr_v2r` | variational layer with trainable affine readout | Table 12, form (iii) |
| `naive`, `dr` | parameter-free angle-encoding 1×1 layer | Table 12, form (i) |
| `naive_v2_wo_1x1`, `naive_v2_wo_3x3`, `naive_v2_wo_5x5` | branch ablation, quantum module | Table 13 |
| `naive_classical_wo_3x3`, `naive_classical_wo_5x5` | branch ablation, classical module | Table 13 |

Removing the 1×1 branch from the quantum and the classical module gives the same model, so `naive_v2_wo_1x1` serves both columns of Table 13.

All models share the same head (Flatten → Dense(*U*, ReLU) → Dense(classes, softmax)), optimizer, batch size, epoch count, data pipeline and seeds. The HQCIA modules apply Dropout(0.2) after flattening; FC, CNN and QCNN do not. The quantum and classical variants of a module differ only in the function computed by the 1×1 branch.

## Repository layout

```
control_experiment.py        runner: --dataset --models --seeds --epochs --out --limit --save_models
run_all.sh                   every model × every dataset × 3 seeds (~10 h on one RTX 4090)
quantum_layer.py             QConv: quanvolution layer on TensorFlow Quantum (2×2 baseline; 1×1 = form (i))
quantum_layer_v2.py          QConv1x1: single-qubit data re-uploading layer; backend 'tf' (statevector) or 'tfq'
quantum_layer_qcnn_tf.py     QConvTF: statevector port of the 2×2 baseline kernel
nets/basic_nets.py           FC, CNN, QCNN (TensorFlow Quantum path)
nets/basic_nets_tf.py        QCNN with the statevector kernel (qcnn_tf)
nets/inception.py            HQCIA with the angle-encoding 1×1 layer (naive, dr)
nets/inception_v2.py         HQCIA with the variational 1×1 layer, readout variants and ablations
nets/inception_classical.py  classical controls and their ablations
hqicnn_control.py            external HQICNN baseline (PennyLane + PyTorch); --protocol ours | theirs
setup_hqicnn_env.sh          separate Python 3.11 environment for hqicnn_control.py
make_tables.py               Tables 7-14 (markdown) from results/*.csv
make_convergence_figs.py     Figs. 6-7 from results/curve_*.csv
make_figures.py              Fig. 8 confusion matrices from results/confusion_*.csv (or from saved weights)
docs/                        figures used in this README
results/
  revision_results.csv       7 datasets × 13 model configurations × 3 seeds (Tables 7-11, 13-14)
  readout_results.csv        variational layer with trainable readout (Table 12, form (iii))
  hqicnn_results.csv         HQICNN under both protocols (Table 7, Section 5.2)
  curve_<dataset>_<model>_s<seed>.csv   test error per epoch (Figs. 6-7)
  confusion_fmnist_<model>.csv          row-normalised confusion matrices, seed 42 (Fig. 8; all seven models)
  specs.txt                  hardware and software versions as printed by the runner
```

## Environment

Python 3.8.10, TensorFlow 2.7.0, TensorFlow Quantum 0.6.1, Cirq 0.14.1, CUDA 11.2, cuDNN 8.6. All results were produced on one machine (Intel i9-11900K, NVIDIA RTX 4090 24 GB, 64 GB RAM, Ubuntu 20.04.5).

```bash
pip install tensorflow==2.7.0 tensorflow-quantum==0.6.1 cirq==0.14.1 emnist matplotlib pandas scipy
```

The HQICNN baseline needs PennyLane 0.40 and PyTorch 2.5.1 (Python ≥ 3.10); `setup_hqicnn_env.sh` creates a separate environment for it.

## Reproducing the paper

Tables and figures from the released results (no GPU or quantum library needed; `pip install pandas scipy matplotlib`):

```bash
python3 make_tables.py              # writes tables.md (Tables 7-14)
python3 make_convergence_figs.py    # fig6_convergence_naive.png, fig7_convergence_dr.png
python3 make_figures.py             # fig8_confusion_fmnist_<model>.png
```

Re-running the experiments. Smoke test (one epoch, 2,000 images):

```bash
python3 control_experiment.py --dataset fmnist --models naive_v2 naive_classical --seeds 42 --epochs 1 --limit 2000
```

All of `results/revision_results.csv` and `results/readout_results.csv`:

```bash
bash run_all.sh
```

Individual pieces:

```bash
# central comparison on one dataset (Tables 7–11)
python3 control_experiment.py --dataset fmnist --seeds 42 43 44 \
    --models fc cnn qcnn_tf naive_v2 naive_classical dr_v2 dr_classical

# three forms of the quantum branch (Table 12)
python3 control_experiment.py --dataset fmnist --seeds 42 43 44 --models naive
python3 control_experiment.py --dataset fmnist --seeds 42 43 44 --models naive_v2r --out readout_results.csv

# branch ablation (Table 13)
python3 control_experiment.py --dataset fmnist --seeds 42 43 44 \
    --models naive_v2_wo_1x1 naive_v2_wo_3x3 naive_v2_wo_5x5 naive_classical_wo_3x3 naive_classical_wo_5x5

# external baseline (Table 7, Section 5.2), inside the hqicnn environment
python hqicnn_control.py --dataset fmnist --protocol theirs --seeds 42 43 44
python hqicnn_control.py --dataset fmnist --protocol ours   --seeds 42 43 44

```

Datasets: `--dataset` takes `mnist`, `fmnist`, `digits`, `letters`, `balanced`, `bymerge`, `byclass`. EMNIST is loaded through the `emnist` package, Fashion-MNIST through `tf.keras.datasets`.

## Training protocol

Official train/test splits; images rescaled to [0, 1] and resized to 10×10 by bilinear interpolation; batch 32; 30 epochs; Adam with TensorFlow defaults; no augmentation, no learning-rate schedule, no early stopping. The model after the 30th epoch is evaluated once on the test split; no epoch, checkpoint or hyper-parameter is selected on the test set. The test split is also evaluated after each epoch to draw the convergence curves of the paper, which are not used for any decision. Seeds 42, 43 and 44 are set for NumPy, Python and TensorFlow together. GPU kernels are not bit-wise deterministic, so a re-run reproduces the reported mean to within the stated standard deviation.

## Simulation method

All reported numbers come from exact statevector simulation written in TensorFlow. For the single-qubit 1×1 layer the four gates are 2×2 complex matrices applied to |0⟩; for the four-qubit baseline kernel the six parameterised two-qubit gates are composed once per output channel into a 16×16 unitary and applied to the product state. Gradients are obtained by automatic differentiation of the statevector. The statevector path was cross-checked against TensorFlow Quantum on random inputs and parameters (max |Δ⟨Z⟩| = 4.6×10⁻⁶ over 512 single-qubit circuits; 1.0×10⁻⁵ in the layer output over 256 random 2×2 patches × 8 channels). Pass `backend='tfq'` to `QConv1x1`, or use the `qcnn` key, to run the TensorFlow Quantum path. The runner prints the number of trainable weights in each quantum 1×1 layer for every model it builds.

## Citation

```bibtex
@article{park2026hqcia,
  title   = {Does the Quantum Branch Matter? A Controlled Study of Hybrid Quantum-Classical Inception Modules for Image Classification},
  author  = {Park, Sung-Wook and Jung, Se-Hoon and Sim, Chun-Bo},
  journal = {International Journal of Computational Intelligence Systems},
  year    = {2026}
}
```

## License

MIT (see `LICENSE`).
