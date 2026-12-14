# Control experiment requested by Reviewer 2 (Comment 2) and Reviewer 1 (Comments 3, 6):
#   quantum 1x1 QConv  vs.  classical 1x1 Conv2D, same Inception module, same protocol,
#   optionally over several seeds.
#
# Usage (from the repository root):
#   python control_experiment.py --dataset fmnist --models naive naive_classical --seeds 42 43 44
#   python control_experiment.py --dataset fmnist --models dr dr_classical --seeds 42
#
# Training protocol is identical to qcnn.py: full official train split, steps_per_epoch = N/32,
# 30 epochs, Adam defaults, last-epoch model evaluated on the official test split.
# Results are appended to control_results.csv (one row per model x seed).

import argparse
import csv
import os
import random
import time

import numpy as np
import tensorflow as tf

# Do not pre-allocate the whole GPU: lets several runs share one card.
for _g in tf.config.list_physical_devices('GPU'):
    try:
        tf.config.experimental.set_memory_growth(_g, True)
    except RuntimeError:
        pass

from nets.basic_nets import FC, CNN, QCNN
from nets.basic_nets_tf import QCNN_TF
from nets.inception import Naive, Dimension_Reductions
from nets.inception_classical import (Naive_Classical, Dimension_Reductions_Classical,
                                      Naive_Classical_wo_3x3, Naive_Classical_wo_5x5)
from nets.inception_v2 import (Naive_V2, Dimension_Reductions_V2, Naive_V2R, Dimension_Reductions_V2R,
                               Naive_V2_wo_1x1, Naive_V2_wo_3x3, Naive_V2_wo_5x5)

MODEL_ZOO = {
    'fc': FC,
    'cnn': CNN,
    'qcnn': QCNN,
    'qcnn_tf': QCNN_TF,          # same 2x2 ansatz, exact statevector in TF (fast)
    'naive': Naive,
    'dr': Dimension_Reductions,
    'naive_classical': Naive_Classical,
    'dr_classical': Dimension_Reductions_Classical,
    # revised models: variational 1x1 quantum convolution
    'naive_v2': Naive_V2,
    'dr_v2': Dimension_Reductions_V2,
    'naive_v2r': Naive_V2R,      # v2 + trainable per-channel readout (gamma, beta)
    'dr_v2r': Dimension_Reductions_V2R,
    # ablation (naive_v2 minus one branch) and classical counterparts
    'naive_v2_wo_1x1': Naive_V2_wo_1x1,            # == naive_classical minus 1x1 branch
    'naive_v2_wo_3x3': Naive_V2_wo_3x3,
    'naive_v2_wo_5x5': Naive_V2_wo_5x5,
    'naive_classical_wo_3x3': Naive_Classical_wo_3x3,
    'naive_classical_wo_5x5': Naive_Classical_wo_5x5,
}

DATASETS = {
    #            units, classes
    'byclass':  (256, 62),
    'bymerge':  (128, 47),
    'balanced': (128, 47),
    'letters':  (64, 37),
    'digits':   (32, 10),
    'mnist':    (32, 10),
    'fmnist':   (32, 10),
}


def set_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_dataset(name):
    units, num_classes = DATASETS[name]
    if name == 'fmnist':
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    else:
        from emnist import extract_training_samples, extract_test_samples
        x_train, y_train = extract_training_samples(name)
        x_test, y_test = extract_test_samples(name)
    x_train = x_train[..., np.newaxis] / 255.0
    x_test = x_test[..., np.newaxis] / 255.0
    with tf.device('/CPU:0'):  # whole-dataset resize: keep it off the GPU
        x_train = tf.image.resize(x_train, (10, 10)).numpy()
        x_test = tf.image.resize(x_test, (10, 10)).numpy()
    return (x_train, y_train), (x_test, y_test), units, num_classes


def diagnose_qconv(model, x_sample):
    """Neutral diagnostic for every quantum 1x1 layer in the model.

    Reports trainable weights, max |output - input| and max spread between output
    channels on a sample. A genuine parameterised map has weights > 0, outputs that
    differ from the input, and channels that differ from each other.
    """
    qtypes = []
    try:
        from quantum_layer import QConv
        qtypes.append(QConv)
    except ImportError:
        pass
    try:
        from quantum_layer_v2 import QConv1x1
        qtypes.append(QConv1x1)
    except ImportError:
        pass
    for layer in model.layers:
        if not any(isinstance(layer, t) for t in qtypes):
            continue
        n_w = int(sum(np.prod(w.shape) for w in layer.trainable_weights))
        sub = tf.keras.Model(model.input, layer.output)
        xs = x_sample[:64]
        out = sub(xs, training=False).numpy()
        if getattr(layer, 'filter_size', None) == 1 and out.shape[1:3] == xs.shape[1:3] and xs.shape[-1] == 1:
            diff = np.abs(out - xs).max()
            spread = np.abs(out - out[..., :1]).max()
            print(f'[diag] {layer.name}: trainable weights={n_w}, '
                  f'max|out - input|={diff:.2e}, max|ch_i - ch_0|={spread:.2e}')
        else:
            print(f'[diag] {layer.name}: trainable weights={n_w}')


def run(model_key, dataset, seed, epochs, batch_size, out_csv, limit=None, save_models=False):
    set_seed(seed)
    (x_train, y_train), (x_test, y_test), units, num_classes = load_dataset(dataset)
    if limit:  # smoke test only: never use for reported numbers
        x_train, y_train = x_train[:limit], y_train[:limit]
        x_test, y_test = x_test[:limit], y_test[:limit]
    img_shape = x_train.shape[1:]

    model = MODEL_ZOO[model_key](img_shape, units, num_classes)
    n_params = model.count_params()

    diagnose_qconv(model, x_train)

    t0 = time.time()
    history = model.fit(x_train, y_train,
                        steps_per_epoch=int(len(x_train) / batch_size),
                        epochs=epochs,
                        batch_size=batch_size,
                        validation_data=(x_test, y_test),
                        verbose=2)
    train_time = time.time() - t0

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    if save_models:
        model.save_weights(f'weights_{dataset}_{model_key}_s{seed}.h5')

    row = {
        'dataset': dataset if not limit else f'{dataset}[smoke:{limit}]',
        'model': model_key, 'seed': seed,
        'test_acc': round(float(test_acc), 4), 'test_loss': round(float(test_loss), 4),
        'params': n_params, 'epochs': epochs,
        'sec_per_epoch': round(train_time / epochs, 1),
    }
    print('[result]', row)

    write_header = not os.path.exists(out_csv)
    with open(out_csv, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row)

    # per-epoch test curve, for the convergence figure
    curve_path = f'curve_{dataset}_{model_key}_s{seed}.csv'
    with open(curve_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['epoch', 'val_loss', 'val_accuracy'])
        for i, (l, a) in enumerate(zip(history.history['val_loss'], history.history['val_accuracy']), 1):
            w.writerow([i, l, a])
    return row


def summarize(out_csv):
    """Mean ± std per (dataset, model) across seeds."""
    import collections
    groups = collections.defaultdict(list)
    with open(out_csv) as f:
        for r in csv.DictReader(f):
            groups[(r['dataset'], r['model'])].append(float(r['test_acc']))
    print('\n=== summary (test accuracy, mean ± std over seeds) ===')
    for (ds, m), accs in sorted(groups.items()):
        a = np.array(accs)
        print(f'{ds:9s} {m:16s} n={len(a)}  {a.mean()*100:.2f} ± {a.std(ddof=1)*100 if len(a) > 1 else 0:.2f}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='fmnist', choices=list(DATASETS))
    p.add_argument('--models', nargs='+', default=['naive', 'naive_classical'], choices=list(MODEL_ZOO))
    p.add_argument('--seeds', nargs='+', type=int, default=[42])
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--out', default='control_results.csv')
    p.add_argument('--limit', type=int, default=None,
                   help='use only the first N train/test samples (smoke test only)')
    p.add_argument('--save_models', action='store_true', help='save weights for figure generation')
    cfg = p.parse_args()

    for seed in cfg.seeds:
        for m in cfg.models:
            run(m, cfg.dataset, seed, cfg.epochs, cfg.batch_size, cfg.out, cfg.limit, cfg.save_models)
    summarize(cfg.out)
