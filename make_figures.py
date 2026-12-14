# Regenerate the Fashion-MNIST confusion matrices (Fig. 8).
#
# Default: plot from the row-normalised matrices stored in results/confusion_fmnist_<model>.csv
#          (no TensorFlow needed).
# --from_weights: recompute the matrices from weights saved by
#          python3 control_experiment.py --dataset fmnist --seeds 42 --save_models --models ...
#
# Usage: python3 make_figures.py [--models ...] [--results results] [--outdir .] [--from_weights]
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CLASS_NAMES = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
TITLE = {'fc': 'FC', 'cnn': 'CNN (2×2)', 'qcnn_tf': 'QCNN (Single 2×2 Quantum Kernel)',
         'naive_v2': 'HQCIA Naïve, Quantum 1×1', 'naive_classical': 'HQCIA Naïve, Classical 1×1',
         'dr_v2': 'HQCIA DR, Quantum 1×1', 'dr_classical': 'HQCIA DR, Classical 1×1'}


def plot(cmn, key, out):
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(cmn, cmap='RdPu', vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, f'{cmn[i, j]:.2f}', ha='center', va='center', fontsize=6.5,
                    color='white' if cmn[i, j] > 0.6 else 'black')
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha='right', fontsize=7); ax.set_yticklabels(CLASS_NAMES, fontsize=7)
    ax.set_xlabel('Predicted label'); ax.set_ylabel('True label')
    ax.set_title(f'{TITLE.get(key, key)} (Fashion-MNIST)', fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout(); fig.savefig(out, dpi=300); plt.close(fig)
    print('wrote', out)


def from_weights(key, seed, results):
    import tensorflow as tf
    from control_experiment import MODEL_ZOO, load_dataset, set_seed
    (x_train, y_train), (x_test, y_test), units, num_classes = load_dataset('fmnist')
    set_seed(seed)
    model = MODEL_ZOO[key](x_train.shape[1:], units, num_classes)
    model.load_weights(f'weights_fmnist_{key}_s{seed}.h5')
    pred = np.argmax(model.predict(x_test, verbose=0), 1)
    cm = tf.math.confusion_matrix(y_test, pred).numpy()
    cmn = np.around(cm / cm.sum(axis=1, keepdims=True), 2)
    pd.DataFrame(cmn).to_csv(os.path.join(results, f'confusion_fmnist_{key}.csv'), index=False)
    return cmn


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=['qcnn_tf', 'naive_v2', 'naive_classical', 'fc', 'cnn', 'dr_v2', 'dr_classical'])
    ap.add_argument('--results', default='results')
    ap.add_argument('--outdir', default='.')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--from_weights', action='store_true')
    a = ap.parse_args()
    for key in a.models:
        if a.from_weights:
            cmn = from_weights(key, a.seed, a.results)
        else:
            cmn = pd.read_csv(os.path.join(a.results, f'confusion_fmnist_{key}.csv')).to_numpy()
        plot(cmn, key, os.path.join(a.outdir, f'fig8_confusion_fmnist_{key}.png'))
