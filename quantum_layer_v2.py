# Variational 1x1 quantum convolution (single-qubit data re-uploading).
#
# Replaces QConv(filter_size=1) from quantum_layer.py, which contains no trainable
# quantum gates (its step loop is empty for a 1x1 kernel) and therefore reduces to
# acos(cos(pi*x))/pi = x, i.e. an identity map replicated `depth` times.
#
# Circuit per (pixel, input channel c, output channel d), one qubit:
#
#     |0> -- RX(x0) -- RY(t0) -- RX(x1) -- RY(t1) -- measure Z
#
#     x0 = pi * (w0[c,d] * x + b0[c,d])        data upload #1 (trainable scale/shift)
#     t0 = theta0[c,d]                         trainable rotation
#     x1 = pi * (w1[c,d] * x + b1[c,d])        data upload #2
#     t1 = theta1[c,d]                         trainable rotation
#
# Output = P(|1>) = (1 - <Z>) / 2  in [0, 1], summed over input channels, then activation.
# Six trainable parameters per (c, d) pair. Two data uploads give <Z> as a trigonometric
# polynomial of degree 2 in x (Schuld, Sweke & Meyer, PRA 103, 032430, 2021), so the
# function class differs from a classical 1x1 conv (affine + ReLU) rather than coinciding
# with it. Qubit count: 1 per circuit evaluation; circuit depth: 4 single-qubit gates.
#
# Two interchangeable backends compute the SAME quantity:
#   backend='tfq' : TensorFlow Quantum / Cirq (reference; slow because every circuit is
#                   serialised to the C++ simulator each step)
#   backend='tf'  : exact statevector simulation of the single-qubit circuit written
#                   directly in TensorFlow (2x2 complex gate products on the GPU)
# `verify_backends()` checks that both agree to float precision.

import numpy as np
import tensorflow as tf

try:
    import cirq
    import sympy
    import tensorflow_quantum as tfq
    _HAS_TFQ = True
except ImportError:  # the 'tf' backend has no quantum-library dependency
    _HAS_TFQ = False


# ---- exact single-qubit statevector simulation in TF ---------------------------------
def _rx(theta):
    """RX(theta) as [..., 2, 2] complex64."""
    c = tf.cast(tf.cos(theta / 2), tf.complex64)
    s = tf.cast(tf.sin(theta / 2), tf.complex64)
    i = tf.constant(1j, tf.complex64)
    return tf.stack([tf.stack([c, -i * s], -1),
                     tf.stack([-i * s, c], -1)], -2)


def _ry(theta):
    c = tf.cast(tf.cos(theta / 2), tf.complex64)
    s = tf.cast(tf.sin(theta / 2), tf.complex64)
    return tf.stack([tf.stack([c, -s], -1),
                     tf.stack([s, c], -1)], -2)


def expect_z_tf(x0, t0, x1, t1):
    """<Z> of RY(t1) RX(x1) RY(t0) RX(x0) |0>, elementwise over any broadcast shape."""
    psi = tf.constant([1.0 + 0j, 0.0 + 0j], tf.complex64)
    psi = tf.broadcast_to(psi, tf.concat([tf.shape(x0), [2]], 0))[..., None]   # [..., 2, 1]
    for gate in (_rx(x0), _ry(t0), _rx(x1), _ry(t1)):
        psi = tf.matmul(gate, psi)
    p = tf.math.real(psi[..., :, 0] * tf.math.conj(psi[..., :, 0]))            # [..., 2]
    return p[..., 0] - p[..., 1]


class QConv1x1(tf.keras.layers.Layer):
    def __init__(self, depth, activation=None, name=None, backend='tf', readout=False, **kwargs):
        super().__init__(name=name, **kwargs)
        self.depth = depth
        self.filter_size = 1
        self.backend = backend
        # readout=True adds a trainable per-channel affine map gamma_d * P1 + beta_d after
        # measurement (classical post-processing of expectation values), so that the branch
        # output is not confined to [0, C] as a classical 1x1 conv's output is not.
        self.readout = readout
        self.activation = tf.keras.layers.Activation(activation)
        if backend == 'tfq':
            if not _HAS_TFQ:
                raise ImportError("backend='tfq' requires tensorflow_quantum and cirq")
            self._build_circuit()

    def _build_circuit(self):
        q = cirq.GridQubit(0, 0)
        self.sym = sympy.symbols('x0 t0 x1 t1')
        x0, t0, x1, t1 = self.sym
        self.circuit = cirq.Circuit(cirq.rx(x0)(q), cirq.ry(t0)(q), cirq.rx(x1)(q), cirq.ry(t1)(q))
        self.op = cirq.Z(q)
        self.symbol_names = [str(s) for s in self.sym]

    def build(self, input_shape):
        self.height = input_shape[1]
        self.width = input_shape[2]
        self.channel = input_shape[3]
        C, D = self.channel, self.depth
        self.w0 = self.add_weight('w0', shape=[C, D], initializer=tf.keras.initializers.RandomNormal(1.0, 0.1))
        self.b0 = self.add_weight('b0', shape=[C, D], initializer=tf.keras.initializers.RandomNormal(0.0, 0.1))
        self.w1 = self.add_weight('w1', shape=[C, D], initializer=tf.keras.initializers.RandomNormal(1.0, 0.1))
        self.b1 = self.add_weight('b1', shape=[C, D], initializer=tf.keras.initializers.RandomNormal(0.0, 0.1))
        self.theta0 = self.add_weight('theta0', shape=[C, D], initializer=tf.keras.initializers.RandomUniform(-np.pi / 2, np.pi / 2))
        self.theta1 = self.add_weight('theta1', shape=[C, D], initializer=tf.keras.initializers.RandomUniform(-np.pi / 2, np.pi / 2))
        if self.readout:
            self.gamma = self.add_weight('gamma', shape=[D], initializer='ones')
            self.beta = self.add_weight('beta', shape=[D], initializer='zeros')
        if self.backend == 'tfq':
            self.circuit_tensor = tfq.convert_to_tensor([self.circuit])
            self.expectation = tfq.layers.Expectation(differentiator=tfq.differentiators.Adjoint())

    def _angles(self, inputs):
        C, D = self.channel, self.depth
        x = tf.reshape(inputs, [-1, C])[:, :, None]          # [M, C, 1]
        x0 = np.pi * (x * self.w0[None] + self.b0[None])     # [M, C, D]
        x1 = np.pi * (x * self.w1[None] + self.b1[None])
        t0 = tf.broadcast_to(self.theta0[None], tf.shape(x0))
        t1 = tf.broadcast_to(self.theta1[None], tf.shape(x0))
        return x0, t0, x1, t1

    def _expect_z(self, x0, t0, x1, t1):
        if self.backend == 'tf':
            return expect_z_tf(x0, t0, x1, t1)                # [M, C, D]
        C, D = self.channel, self.depth
        vals = tf.reshape(tf.stack([x0, t0, x1, t1], -1), [-1, 4])
        circuits = tf.tile(self.circuit_tensor, [tf.shape(vals)[0]])
        z = self.expectation(circuits, symbol_names=self.symbol_names,
                             symbol_values=vals, operators=self.op)
        return tf.reshape(z, [-1, C, D])

    def call(self, inputs):
        z = self._expect_z(*self._angles(inputs))            # [M, C, D]
        p1 = (1.0 - z) / 2.0
        out = tf.reduce_sum(p1, axis=1)                      # [M, D]
        if self.readout:
            out = out * self.gamma + self.beta
        out = tf.reshape(out, [-1, self.height, self.width, self.depth])
        return self.activation(out)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'depth': self.depth, 'backend': self.backend, 'readout': self.readout})
        return cfg


def verify_backends(n=512, seed=0):
    """Cross-check the TF statevector path against TFQ on random angles. Returns max |diff|."""
    if not _HAS_TFQ:
        raise ImportError('tensorflow_quantum is required for verification')
    rng = np.random.default_rng(seed)
    ang = rng.uniform(-2 * np.pi, 2 * np.pi, size=(n, 4)).astype(np.float32)
    z_tf = expect_z_tf(*[tf.constant(ang[:, i]) for i in range(4)]).numpy()
    q = cirq.GridQubit(0, 0)
    s = sympy.symbols('x0 t0 x1 t1')
    circ = cirq.Circuit(cirq.rx(s[0])(q), cirq.ry(s[1])(q), cirq.rx(s[2])(q), cirq.ry(s[3])(q))
    z_tfq = tfq.layers.Expectation()(tfq.convert_to_tensor([circ] * n),
                                     symbol_names=[str(k) for k in s],
                                     symbol_values=tf.constant(ang),
                                     operators=cirq.Z(q)).numpy().reshape(-1)
    diff = float(np.abs(z_tf - z_tfq).max())
    print(f'[verify] TF statevector vs TFQ: max|diff| = {diff:.2e} over {n} random circuits')
    return diff


if __name__ == '__main__':
    verify_backends()
