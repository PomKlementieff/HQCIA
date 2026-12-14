# HQICNN (Wu & Zhang, J. Supercomput. 2025; https://github.com/zheyv/HQICNN) re-run as an external baseline.
#
# The model is reproduced from the released notebooks HQICNN-MNIST10.ipynb / HQICNN_FashionMNIST_10.ipynb
# (gate classes u2_2, u3_cb_2, u4_aa_1, u4_cb_2 copied verbatim from lib/U*_gate.py). Two protocols:
#
#   --protocol ours    : our common protocol  — official full splits, 10x10 bilinear resize, batch 32,
#                        Adam lr 1e-3, 30 epochs, last-epoch test evaluation, seeds 42/43/44
#   --protocol theirs  : their protocol      — official full splits (their notebooks use class-balanced
#                        subsets of 5,000 train / 1,000 test per class, i.e. almost the full 10-class set),
#                        native 28x28, batch 25, Adam lr 1e-2, 50 epochs, last-epoch test evaluation
#
# Both protocols are reported. Nothing in the model is changed; for 10x10 inputs the 7x7x4 = 196
# conv features are zero-padded to 1,024 amplitudes by AmplitudeEmbedding(pad_with=0), exactly as the
# original code pads whatever it receives.
#
# Environment: python >= 3.10, torch 2.5.1, pennylane 0.40, torchvision. Usage:
#   python hqicnn_control.py --dataset fmnist --protocol ours   --seeds 42 43 44
#   python hqicnn_control.py --dataset fmnist --protocol theirs --seeds 42 43 44

import argparse, csv, os, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn
from torchvision import datasets, transforms
import pennylane as qml

# ---------------------------------------------------------------- gate classes (verbatim from the HQICNN repo)
class u2_2:
    def __init__(self): self.gate_size = 2; self.weight_size = 9
    def circuit(self, weights, wires):
        qml.RZ(weights[0], wires[0]); qml.RZ(weights[1], wires[1])
        qml.RY(weights[2], wires[0]); qml.RY(weights[3], wires[1])
        qml.CRZ(weights[4], wires=[wires[0], wires[1]])
        qml.RY(weights[5], wires[0]); qml.RY(weights[6], wires[1])
        qml.RZ(weights[7], wires[0]); qml.RZ(weights[8], wires[1])

class u3_cb_2:
    def __init__(self): self.gate_size = 3; self.weight_size = 6
    def circuit(self, weights, wires):
        qml.RX(weights[0], wires=wires[0]); qml.RX(weights[1], wires=wires[1]); qml.RX(weights[2], wires=wires[2])
        qml.CRY(weights[3], wires=[wires[2], wires[0]])
        qml.CRY(weights[4], wires=[wires[1], wires[2]])
        qml.CRY(weights[5], wires=[wires[0], wires[1]])

class u4_aa_1:
    def __init__(self): self.gate_size = 4; self.weight_size = 20
    def circuit(self, weights, wires):
        for i in range(4): qml.RY(weights[i], wires=wires[i])
        for i in range(4): qml.RZ(weights[4 + i], wires=wires[i])
        pairs = [(0, 3), (0, 2), (0, 1), (1, 0), (1, 2), (1, 3), (2, 0), (2, 1), (2, 3), (3, 0), (3, 1), (3, 2)]
        for k, (a, b) in enumerate(pairs): qml.CRY(weights[8 + k], wires=[wires[a], wires[b]])

class u4_cb_2:
    def __init__(self): self.gate_size = 4; self.weight_size = 8
    def circuit(self, weights, wires):
        for i in range(4): qml.RX(weights[i], wires=wires[i])
        qml.CRY(weights[4], wires=[wires[3], wires[0]])
        qml.CRY(weights[5], wires=[wires[2], wires[3]])
        qml.CRY(weights[6], wires=[wires[1], wires[2]])
        qml.CRY(weights[7], wires=[wires[0], wires[1]])

# ---------------------------------------------------------------- circuit (verbatim structure)
N_WIRES = 10
GATES = [u2_2(), u3_cb_2(), u4_aa_1(), u4_cb_2()]

def create_layer(gate, start_wire):
    def layer(weights, wires):
        active = wires[start_wire:]; n = len(active)
        for i in range(n):
            tmp = [active[(i + j) % n] for j in range(gate.gate_size)]
            gate.circuit(weights=weights[i], wires=tmp)
    return layer

LAYERS = [create_layer(g, 2) for g in GATES]

def build_qnode(device_name):
    dev = qml.device(device_name, wires=N_WIRES)
    @qml.qnode(dev, interface='torch', diff_method='backprop')
    def circuit(inputs, weights_0, weights_1, weights_2, weights_3, weights_4):
        ctrl = [0, 1]; tgt = list(range(2, N_WIRES))
        qml.AmplitudeEmbedding(inputs, wires=range(N_WIRES), pad_with=0., normalize=True)
        qml.ctrl(LAYERS[0], control=ctrl)(weights_0, wires=tgt)
        qml.X(wires=1)
        qml.ctrl(LAYERS[1], control=ctrl)(weights_1, wires=tgt)
        qml.X(wires=0)
        qml.ctrl(LAYERS[3], control=ctrl)(weights_3, wires=tgt)
        qml.X(wires=1)
        qml.ctrl(LAYERS[2], control=ctrl)(weights_2, wires=tgt)
        qml.X(wires=0)
        qml.Hadamard(wires=0); qml.Hadamard(wires=1)
        for i in range(len(weights_4)):
            qml.CRY(weights_4[i], wires=[2 * (i + 1), 2 * (i + 1) + 1])
        return qml.probs(wires=[3, 5, 7, 9])
    return circuit

WEIGHT_SHAPES = {
    'weights_0': (N_WIRES - 2, GATES[0].weight_size),
    'weights_1': (N_WIRES - 2, GATES[1].weight_size),
    'weights_2': (N_WIRES - 2, GATES[2].weight_size),
    'weights_3': (N_WIRES - 2, GATES[3].weight_size),
    'weights_4': (4,),
}

class HQICNN(nn.Module):
    def __init__(self, qlayer, num_classes):
        super().__init__()
        self.conv = nn.Conv2d(4, 4, kernel_size=2, stride=2, padding=2)   # verbatim
        self.qlayer = qlayer
        self.fc2 = nn.Linear(16, num_classes)
    def forward(self, x):                      # x: [B, 1, H, W] -> repeated to 4 channels as in the original
        x = x.repeat(1, 4, 1, 1)
        x = self.conv(x)
        x = torch.flatten(x, 1)
        x = self.qlayer(x)
        x = Fnn.relu(x)
        return self.fc2(x)

# ---------------------------------------------------------------- data / protocol
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def load(dataset, size):
    tf = [transforms.ToTensor()]
    if size != 28:
        tf.append(transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BILINEAR, antialias=True))
    tf = transforms.Compose(tf)
    cls = datasets.FashionMNIST if dataset == 'fmnist' else datasets.MNIST
    tr = cls(root='./data', train=True, download=True, transform=tf)
    te = cls(root='./data', train=False, download=True, transform=tf)
    return tr, te

def run(dataset, protocol, seed, out_csv, device_name, limit=None):
    set_seed(seed)
    if protocol == 'ours':
        size, batch, lr, epochs = 10, 32, 1e-3, 30
    else:
        size, batch, lr, epochs = 28, 25, 1e-2, 50
    tr, te = load(dataset, size)
    if limit:
        tr = torch.utils.data.Subset(tr, range(limit)); te = torch.utils.data.Subset(te, range(limit))
    trl = torch.utils.data.DataLoader(tr, batch_size=batch, shuffle=True, drop_last=False, num_workers=2)
    tel = torch.utils.data.DataLoader(te, batch_size=256, shuffle=False, num_workers=2)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    qlayer = qml.qnn.TorchLayer(build_qnode(device_name), WEIGHT_SHAPES)
    model = HQICNN(qlayer, 10).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    print(f'[cfg] {dataset} protocol={protocol} seed={seed} size={size} batch={batch} lr={lr} epochs={epochs} params={n_params}')

    curve = []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train(); te0 = time.time()
        for X, y in trl:
            X, y = X.to(device), y.to(device)
            loss = lossf(model(X), y)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval(); correct = 0; tot = 0; tl = 0.0
        with torch.no_grad():
            for X, y in tel:
                X, y = X.to(device), y.to(device)
                p = model(X); tl += lossf(p, y).item() * len(y)
                correct += (p.argmax(1) == y).sum().item(); tot += len(y)
        acc, tl = correct / tot, tl / tot
        curve.append((ep, tl, acc))
        print(f'epoch {ep}/{epochs} - test_loss {tl:.4f} - test_acc {acc:.4f} - {time.time()-te0:.0f}s/epoch', flush=True)
    sec_per_epoch = (time.time() - t0) / epochs

    row = {'dataset': dataset if not limit else f'{dataset}[smoke:{limit}]', 'model': f'hqicnn_{protocol}', 'seed': seed,
           'test_acc': round(acc, 4), 'test_loss': round(tl, 4), 'params': n_params, 'epochs': epochs,
           'sec_per_epoch': round(sec_per_epoch, 1)}
    print('[result]', row)
    hdr = not os.path.exists(out_csv)
    with open(out_csv, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row));
        if hdr: w.writeheader()
        w.writerow(row)
    with open(f'curve_{dataset}_hqicnn_{protocol}_s{seed}.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['epoch', 'val_loss', 'val_accuracy']); w.writerows(curve)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='fmnist', choices=['fmnist', 'mnist'])
    ap.add_argument('--protocol', default='ours', choices=['ours', 'theirs'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[42])
    ap.add_argument('--out', default='hqicnn_results.csv')
    ap.add_argument('--device', default='default.qubit', help="pennylane device: default.qubit or lightning.gpu / lightning.qubit")
    ap.add_argument('--limit', type=int, default=None, help='smoke test only')
    cfg = ap.parse_args()
    for s in cfg.seeds:
        run(cfg.dataset, cfg.protocol, s, cfg.out, cfg.device, cfg.limit)
