# Regenerate Figs. 6-7 (test error per epoch, mean ± s.d. over seeds) from results/curve_*.csv.
# Usage: python3 make_convergence_figs.py [--results results] [--outdir .]
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATASETS = ['mnist', 'fmnist', 'digits', 'letters', 'balanced', 'bymerge', 'byclass']
TITLE = {'mnist': 'EMNIST-MNIST', 'fmnist': 'Fashion-MNIST', 'digits': 'EMNIST-Digits', 'letters': 'EMNIST-Letters',
         'balanced': 'EMNIST-Balanced', 'bymerge': 'EMNIST-ByMerge', 'byclass': 'EMNIST-ByClass'}
SEEDS = [42, 43, 44]

# key, label, colour, line style, marker
BASE = [('qcnn_tf', 'QCNN (Single 2×2 Quantum Kernel)', '#E8622A', '-', 's'),
        ('fc', 'FC', '#E8A317', ':', '^'),
        ('cnn', 'CNN (2×2)', '#2A9D6B', '--', 'o')]
FAMILY = {
    'naive': BASE + [('naive_v2', 'HQCIA Naïve, Quantum 1×1', '#2F6DD1', '-', 'D'),
                     ('naive_classical', 'HQCIA Naïve, Classical 1×1', '#E86AA0', '-.', 'v')],
    'dr': BASE + [('dr_v2', 'HQCIA DR, Quantum 1×1', '#2F6DD1', '-', 'D'),
                  ('dr_classical', 'HQCIA DR, Classical 1×1', '#E86AA0', '-.', 'v')],
}


def curves(d, ds, key):
    runs = []
    for s in SEEDS:
        p = os.path.join(d, f'curve_{ds}_{key}_s{s}.csv')
        if os.path.exists(p):
            runs.append(100 * (1 - pd.read_csv(p)['val_accuracy'].to_numpy()))
    if not runs:
        return None, None, None
    a = np.stack(runs)
    return np.arange(1, a.shape[1] + 1), a.mean(0), a.std(0, ddof=1) if len(runs) > 1 else np.zeros(a.shape[1])


def make(d, family, out):
    fig, axes = plt.subplots(2, 4, figsize=(22, 10))
    axes = axes.ravel()
    handles = []
    for i, ds in enumerate(DATASETS):
        ax = axes[i]
        for key, label, col, ls, mk in FAMILY[family]:
            x, m, s = curves(d, ds, key)
            if x is None:
                continue
            h, = ax.plot(x, m, ls, color=col, lw=1.8, marker=mk, markevery=6, ms=5, label=label)
            ax.fill_between(x, m - s, m + s, color=col, alpha=0.15, lw=0)
            if i == 0:
                handles.append(h)
        ax.set_title(TITLE[ds], fontsize=12)
        ax.set_xlabel('epoch'); ax.set_ylabel('test error (%)')
        ax.set_xlim(1, 30); ax.grid(alpha=0.25)
    axes[7].axis('off')
    axes[7].legend(handles=handles, loc='center', fontsize=11, frameon=False, title='Mean ± s.d., 3 Seeds')
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print('wrote', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results')
    ap.add_argument('--outdir', default='.')
    a = ap.parse_args()
    make(a.results, 'naive', os.path.join(a.outdir, 'fig6_convergence_naive.png'))
    make(a.results, 'dr', os.path.join(a.outdir, 'fig7_convergence_dr.png'))
