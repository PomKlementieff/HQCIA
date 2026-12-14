# Regenerate Tables 7-14 of the paper from the per-seed results in results/.
# Usage: python3 make_tables.py [--results results] [--out tables.md]
import argparse, os
import numpy as np
import pandas as pd
from scipy import stats

DATASETS = ['mnist', 'fmnist', 'digits', 'letters', 'balanced', 'bymerge', 'byclass']
DNAME = {'mnist': 'MNIST', 'fmnist': 'Fashion', 'digits': 'Digits', 'letters': 'Letters',
         'balanced': 'Balanced', 'bymerge': 'ByMerge', 'byclass': 'ByClass'}
MAIN = [('fc', 'FC'), ('cnn', 'CNN 2×2'), ('qcnn_tf', 'QCNN 2×2'),
        ('naive_v2', 'Naïve-Q'), ('naive_classical', 'Naïve-C'),
        ('dr_v2', 'DR-Q'), ('dr_classical', 'DR-C')]

# Single-seed values of the originally submitted version (Table 14).
SUBMITTED = {
    'qcnn_tf': dict(mnist=97.07, fmnist=83.39, digits=97.86, letters=86.65, balanced=81.73, bymerge=85.44, byclass=81.92),
    'cnn':     dict(mnist=98.14, fmnist=86.78, digits=98.66, letters=89.51, balanced=83.01, bymerge=87.87, byclass=84.22),
    'fc':      dict(mnist=96.88, fmnist=84.49, digits=97.85, letters=86.63, balanced=82.21, bymerge=86.47, byclass=83.89),
    'naive':   dict(mnist=98.20, fmnist=87.93, digits=98.96, letters=90.88, balanced=84.23, bymerge=87.90, byclass=84.16),
}


def load(d):
    frames = []
    for f in ['revision_results.csv', 'readout_results.csv', 'hqicnn_results.csv']:
        p = os.path.join(d, f)
        if os.path.exists(p):
            frames.append(pd.read_csv(p))
    df = pd.concat(frames, ignore_index=True)
    df = df[~df['dataset'].astype(str).str.contains('smoke')]
    df['acc'] = 100 * df['test_acc']
    return df


def sel(df, ds, m, col='acc'):
    return df[(df.dataset == ds) & (df.model == m)].sort_values('seed')[col].to_numpy()


def ms(x, nd=2):
    return '—' if len(x) == 0 else f'{x.mean():.{nd}f} ± {x.std(ddof=1):.{nd}f}'


def md(headers, rows):
    out = ['| ' + ' | '.join(headers) + ' |', '|' + '---|' * len(headers)]
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out)


def welch(a, b):
    return stats.ttest_ind(a, b, equal_var=False).pvalue


def main(d, out):
    df = load(d)
    T = []
    hq = 'hqicnn_theirs' in set(df.model)

    # Table 7 accuracy, Table 8 loss, Table 9 params / time
    for num, col, nd, title in [(7, 'acc', 2, 'Top-1 test accuracy (%)'),
                                (8, 'test_loss', 4, 'Test loss')]:
        hdr = ['Dataset'] + [n for _, n in MAIN] + (['HQICNN (own protocol)', 'HQICNN (our protocol)'] if hq and num == 7 else [])
        rows = []
        for ds in DATASETS:
            r = [DNAME[ds]] + [ms(sel(df, ds, k, col), nd) for k, _ in MAIN]
            if hq and num == 7:
                r += [ms(sel(df, ds, 'hqicnn_theirs')), ms(sel(df, ds, 'hqicnn_ours'))]
            rows.append(r)
        T.append(f'## Table {num}. {title}, mean ± s.d., n = 3\n\n' + md(hdr, rows))
    rows = []
    for ds in DATASETS:
        r = [DNAME[ds]]
        for k, _ in MAIN:
            s = df[(df.dataset == ds) & (df.model == k)]
            r.append(f'{int(s.params.iloc[0]):,} / {s.sec_per_epoch.mean():.1f}')
        rows.append(r)
    T.append('## Table 9. Trainable parameters / simulation time per epoch (s)\n\n' + md(['Dataset'] + [n for _, n in MAIN], rows))

    # Table 10: claim 1, HQCIA vs QCNN
    rows = []
    for ds in DATASETS:
        q = sel(df, ds, 'qcnn_tf')
        r = [DNAME[ds]]
        for k in ['naive_v2', 'dr_v2']:
            a = sel(df, ds, k)
            r += [f'{a.mean() - q.mean():+.2f}', f'{welch(a, q):.1e}']
        rows.append(r)
    T.append('## Table 10. Claim 1: HQCIA (quantum branch) vs. single-kernel QCNN, Δ accuracy and Welch p\n\n'
             + md(['Dataset', 'Naïve Δ', 'p', 'DR Δ', 'p'], rows))

    # Table 11: claim 2, classical vs quantum 1x1, plus seed-level sign test
    rows, wins, n = [], 0, 0
    for ds in DATASETS:
        r = [DNAME[ds]]
        for q, c in [('naive_v2', 'naive_classical'), ('dr_v2', 'dr_classical')]:
            a, b = sel(df, ds, q), sel(df, ds, c)
            r += [f'{b.mean() - a.mean():+.2f}', f'{welch(b, a):.2f}']
            wins += int((b > a).sum()); n += len(a)
        rows.append(r)
    p_sign = stats.binomtest(wins, n, 0.5, alternative='two-sided').pvalue
    T.append('## Table 11. Claim 2: classical 1×1 minus quantum 1×1 inside the same module, Δ accuracy and Welch p\n\n'
             + md(['Dataset', 'Naïve Δ (C−Q)', 'p', 'DR Δ (C−Q)', 'p'], rows)
             + f'\n\nSeed-level sign test: classical ahead in {wins} of {n} pairs, binomial p = {p_sign:.1e}')

    # Table 12: three forms of the quantum branch
    rows = []
    for ds in ['mnist', 'fmnist', 'letters', 'balanced']:
        rows.append([DNAME[ds], ms(sel(df, ds, 'naive')), ms(sel(df, ds, 'naive_v2')),
                     ms(sel(df, ds, 'naive_v2r')), ms(sel(df, ds, 'naive_classical'))])
    T.append('## Table 12. Three forms of the quantum 1×1 branch, naïve module\n\n'
             + md(['Dataset', '(i) Parameter-free encoding', '(ii) Variational', '(iii) Variational + readout', 'Classical 1×1'], rows))

    # Table 13: ablation
    fq, fc_ = sel(df, 'fmnist', 'naive_v2'), sel(df, 'fmnist', 'naive_classical')
    rows = [['Full module', ms(fq), '-', ms(fc_), '-']]
    for lab, kq, kc in [('w/o 1×1', 'naive_v2_wo_1x1', 'naive_v2_wo_1x1'),
                        ('w/o 3×3', 'naive_v2_wo_3x3', 'naive_classical_wo_3x3'),
                        ('w/o 5×5', 'naive_v2_wo_5x5', 'naive_classical_wo_5x5')]:
        a, b = sel(df, 'fmnist', kq), sel(df, 'fmnist', kc)
        rows.append([lab, ms(a), f'{a.mean() - fq.mean():+.2f}', ms(b), f'{b.mean() - fc_.mean():+.2f}'])
    rows.append(['Reference: CNN 2×2', ms(sel(df, 'fmnist', 'cnn')), '', '', ''])
    T.append('## Table 13. Branch ablation, naïve module, Fashion-MNIST\n\n'
             + md(['Configuration', 'Quantum-1×1 module', 'Δ', 'Classical-1×1 module', 'Δ'], rows))

    # Table 14: submitted single seed vs three-seed mean
    rows = []
    for ds in DATASETS:
        r = [DNAME[ds]]
        for k in ['qcnn_tf', 'cnn', 'fc', 'naive']:
            r.append(f'{SUBMITTED[k][ds]:.2f} / {ms(sel(df, ds, k))}')
        rows.append(r)
    T.append('## Table 14. Submitted single-seed accuracy vs. three-seed mean ± s.d.\n\n'
             + md(['Dataset', 'QCNN', 'CNN', 'FC', 'Naïve, original layer'], rows))

    text = '\n\n'.join(T) + '\n'
    open(out, 'w').write(text)
    print(text)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results')
    ap.add_argument('--out', default='tables.md')
    a = ap.parse_args()
    main(a.results, a.out)
