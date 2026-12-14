# Exact statevector re-implementation of the baseline QConv (quantum_layer.py) in TensorFlow.
#
# Same circuit as QConv(filter_size=2):
#   4 qubits q0..q3 (GridQubit.rect(2,2), row-major: pixel a0->q0, a1->q1, a2->q2, a3->q3)
#   encoding : RX(pi * a_i) on q_i
#   step 1   : CZPow(p0)(q0,q1), CXPow(p1)(q0,q1), CZPow(p2)(q2,q3), CXPow(p3)(q2,q3)
#   step 2   : CZPow(p4)(q0,q2), CXPow(p5)(q0,q2)
#   readout  : <Z(q0)>  ->  acos(clip(<Z>)) / pi  -> activation       (unchanged from the original)
#   kernel   : [depth, channel, 6] exponents, glorot-normal init         (unchanged)
#
# Because the learnable gates do not depend on the data, each output channel d has one fixed
# 16x16 unitary U_d; the data enter only through the product state  |psi(a)> = (x)_i RX(pi a_i)|0>.
# So  <Z0> = <psi(a)| U_d^+ Z0 U_d |psi(a)>  is a single batched matmul instead of 25k TFQ circuits.
# `verify_against_tfq()` checks agreement with the original QConv layer.
#
# Gate conventions follow cirq (global_shift = 0):
#   CZPowGate(t)  = diag(1, 1, 1, e^{i pi t})
#   CXPowGate(t)  = |0><0| (x) I  +  |1><1| (x) X^t,   X^t = e^{i pi t/2} (cos(pi t/2) I - i sin(pi t/2) X)

import numpy as np
import tensorflow as tf

_C = tf.complex64


def _c(x):
    return tf.cast(x, _C)


def _kron(a, b):
    """Batched Kronecker product: a [..., m, n], b [..., p, q] -> [..., m*p, n*q]."""
    m, n = a.shape[-2], a.shape[-1]
    p, q = b.shape[-2], b.shape[-1]
    out = a[..., :, None, :, None] * b[..., None, :, None, :]
    return tf.reshape(out, tf.concat([tf.shape(a)[:-2], [m * p, n * q]], 0))


def _embed2(gate4, i, j, n=4):
    """Embed a two-qubit gate [..., 4, 4] acting on qubits (i, j) into the n-qubit space [..., 2^n, 2^n].
    Qubit 0 is the most significant bit (cirq big-endian ordering)."""
    # Build the full operator by summing over the 2-qubit basis: G = sum_{ab,cd} g[ab,cd] |a>_i<c| (x) |b>_j<d|
    dim = 2 ** n
    eye = tf.eye(2, dtype=_C)
    proj = [[tf.constant([[1, 0], [0, 0]], _C), tf.constant([[0, 1], [0, 0]], _C)],
            [tf.constant([[0, 0], [1, 0]], _C), tf.constant([[0, 0], [0, 1]], _C)]]   # proj[a][c] = |a><c|
    total = tf.zeros(tf.concat([tf.shape(gate4)[:-2], [dim, dim]], 0), _C)
    for a in range(2):
        for b in range(2):
            for c in range(2):
                for d in range(2):
                    coef = gate4[..., 2 * a + b, 2 * c + d]                     # [...]
                    op = None
                    for k in range(n):
                        f = proj[a][c] if k == i else proj[b][d] if k == j else eye
                        op = f if op is None else _kron(op, f)                 # [dim, dim]
                    total = total + coef[..., None, None] * op
    return total


def _czpow(t):
    ph = tf.exp(tf.constant(1j * np.pi, _C) * _c(t))
    one = tf.ones_like(ph)
    zero = tf.zeros_like(ph)
    diag = tf.stack([one, one, one, ph], -1)                       # [..., 4]
    return tf.linalg.diag(diag)                                     # [..., 4, 4]


def _cxpow(t):
    g = tf.exp(tf.constant(1j * np.pi / 2, _C) * _c(t))
    c = g * _c(tf.cos(np.pi * t / 2))
    s = g * tf.constant(-1j, _C) * _c(tf.sin(np.pi * t / 2))
    one = tf.ones_like(c)
    zero = tf.zeros_like(c)
    rows = [tf.stack([one, zero, zero, zero], -1),
            tf.stack([zero, one, zero, zero], -1),
            tf.stack([zero, zero, c, s], -1),
            tf.stack([zero, zero, s, c], -1)]
    return tf.stack(rows, -2)                                       # [..., 4, 4]


def build_unitaries(params):
    """params [..., 6] exponents -> U [..., 16, 16] for the 2x2 QConv ansatz."""
    p = [params[..., k] for k in range(6)]
    gates = [(_czpow(p[0]), 0, 1), (_cxpow(p[1]), 0, 1),
             (_czpow(p[2]), 2, 3), (_cxpow(p[3]), 2, 3),
             (_czpow(p[4]), 0, 2), (_cxpow(p[5]), 0, 2)]
    U = None
    for g, i, j in gates:
        G = _embed2(g, i, j)
        U = G if U is None else tf.matmul(G, U)
    return U


def product_state(patches):
    """patches [M, 4] pixel values in [0,1] -> |psi> [M, 16] = (x)_i RX(pi a_i)|0>, q0 most significant."""
    th = np.pi * patches / 2.0
    c = _c(tf.cos(th))                                              # [M, 4]
    s = tf.constant(-1j, _C) * _c(tf.sin(th))
    psi = None
    for i in range(4):
        v = tf.stack([c[:, i], s[:, i]], -1)[:, :, None]            # [M, 2, 1]
        psi = v if psi is None else _kron(psi, v)
    return psi[:, :, 0]                                             # [M, 16]


_Z0 = tf.constant([1.0] * 8 + [-1.0] * 8, tf.float32)              # Z on q0 (MSB)


class QConvTF(tf.keras.layers.Layer):
    """Drop-in replacement for quantum_layer.QConv(filter_size=2): identical circuit, weights, readout."""

    def __init__(self, filter_size=2, depth=8, activation=None, name=None, kernel_regularizer=None, **kwargs):
        super().__init__(name=name, **kwargs)
        assert filter_size == 2, 'TF port implements the 2x2 (4-qubit) ansatz used by the baseline QCNN'
        self.filter_size = filter_size
        self.depth = depth
        self.n_params = 6
        self.activation = tf.keras.layers.Activation(activation)
        self.kernel_regularizer = kernel_regularizer

    def build(self, input_shape):
        self.width = input_shape[1]
        self.height = input_shape[2]
        self.channel = input_shape[3]
        self.num_x = self.width - self.filter_size + 1
        self.num_y = self.height - self.filter_size + 1
        self.kernel = self.add_weight(name='kenel',
                                      shape=[self.depth, self.channel, self.n_params],
                                      initializer=tf.keras.initializers.glorot_normal(),
                                      regularizer=self.kernel_regularizer)

    def call(self, inputs):
        patches = tf.image.extract_patches(inputs, sizes=[1, 2, 2, 1], strides=[1, 1, 1, 1],
                                           rates=[1, 1, 1, 1], padding='VALID')  # [N, nx, ny, 4*C]
        n = tf.shape(inputs)[0]
        patches = tf.reshape(patches, [n, self.num_x, self.num_y, 2, 2, self.channel])
        patches = tf.transpose(patches, [0, 1, 2, 5, 3, 4])                     # [N,nx,ny,C,2,2]
        patches = tf.reshape(patches, [-1, 4])                                   # [N*nx*ny*C, 4]  row-major a0..a3
        psi = product_state(patches)                                             # [M, 16]
        U = build_unitaries(self.kernel)                                         # [D, C, 16, 16]
        # <Z0> per (patch, d): psi' = U psi  ->  sum_k z_k |psi'_k|^2
        psi_r = tf.reshape(psi, [n * self.num_x * self.num_y, self.channel, 16])  # [M', C, 16]
        out = tf.einsum('dcij,mcj->mcdi', U, psi_r)                              # [M', C, D, 16]
        prob = tf.math.real(out * tf.math.conj(out))
        z = tf.reduce_sum(prob * _Z0, -1)                                        # [M', C, D]
        z = tf.reduce_sum(z, 1)                                                  # sum over channels, as original
        z = tf.reshape(z, [-1, self.num_x, self.num_y, self.depth])
        z = tf.math.acos(tf.clip_by_value(z, -1 + 1e-5, 1 - 1e-5)) / np.pi      # original readout
        return self.activation(z)


def verify_against_tfq(n_patches=256, seed=0):
    """Compare QConvTF to the original TFQ QConv on random patches and random kernel. Returns max |diff|."""
    from quantum_layer import QConv
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, size=(n_patches, 2, 2, 1)).astype(np.float32)   # one 2x2 patch per image
    ref = QConv(filter_size=2, depth=8)
    new = QConvTF(filter_size=2, depth=8)
    ref.build((None, 2, 2, 1)); new.build((None, 2, 2, 1))
    k = rng.normal(0, 0.5, size=(8, 1, 6)).astype(np.float32)
    ref.kernel.assign(k); new.kernel.assign(k)
    a = ref(tf.constant(x)).numpy(); b = new(tf.constant(x)).numpy()
    diff = float(np.abs(a - b).max())
    print(f'[verify] QConvTF vs TFQ QConv: max|diff| = {diff:.2e} over {n_patches} patches x 8 channels')
    return diff


if __name__ == '__main__':
    verify_against_tfq()
