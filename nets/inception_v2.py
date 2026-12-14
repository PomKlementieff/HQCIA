# HQCIA with the variational 1x1 quantum convolution (QConv1x1, quantum_layer_v2.py).
# Module layout, branch widths, head, optimizer identical to nets/inception.py.
# Ablation variants of the naive module (branch removed) are built by the same factory.

import tensorflow as tf
from quantum_layer_v2 import QConv1x1


def _head(outputs, inputs, units, num_classes):
    x = tf.keras.layers.Flatten()(outputs)
    x = tf.keras.layers.Dropout(0.2)(x)
    x = tf.keras.layers.Dense(units, activation='relu')(x)
    pred = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
    model = tf.keras.Model(inputs, pred)
    model.compile(optimizer=tf.keras.optimizers.Adam(),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    model.summary()
    return model


def naive_v2_factory(use_1x1=True, use_3x3=True, use_5x5=True, readout=False):
    def Naive_V2(img_shape, units, num_classes):
        inputs = tf.keras.Input(shape=img_shape)
        branches = []
        if use_1x1:
            branches.append(QConv1x1(depth=8, activation='relu', name='qconv1', readout=readout)(inputs))
        if use_3x3:
            branches.append(tf.keras.layers.Conv2D(8, (3, 3), padding='same', activation='relu')(inputs))
        if use_5x5:
            branches.append(tf.keras.layers.Conv2D(8, (5, 5), padding='same', activation='relu')(inputs))
        branches.append(tf.keras.layers.MaxPool2D((3, 3), strides=(1, 1), padding='same')(inputs))
        outputs = tf.keras.layers.concatenate(branches, axis=3)
        return _head(outputs, inputs, units, num_classes)
    return Naive_V2


Naive_V2 = naive_v2_factory()
Naive_V2_wo_1x1 = naive_v2_factory(use_1x1=False)
Naive_V2_wo_3x3 = naive_v2_factory(use_3x3=False)
Naive_V2_wo_5x5 = naive_v2_factory(use_5x5=False)
Naive_V2R = naive_v2_factory(readout=True)          # pre-registered single modification


def dr_v2_factory(readout=False):
    def Dimension_Reductions_V2(img_shape, units, num_classes):
        inputs = tf.keras.Input(shape=img_shape)
        conv_1x1 = QConv1x1(depth=16, activation='relu', name='qconv1', readout=readout)(inputs)
        conv_3x3_reduce = QConv1x1(depth=8, activation='relu', name='qconv2', readout=readout)(inputs)
        conv_3x3 = tf.keras.layers.Conv2D(16, (3, 3), padding='same', activation='relu')(conv_3x3_reduce)
        conv_5x5_reduce = QConv1x1(depth=8, activation='relu', name='qconv3', readout=readout)(inputs)
        conv_5x5 = tf.keras.layers.Conv2D(16, (5, 5), padding='same', activation='relu')(conv_5x5_reduce)
        max_pool = tf.keras.layers.MaxPool2D((3, 3), strides=(1, 1), padding='same')(inputs)
        pool_proj = QConv1x1(depth=16, activation='relu', name='qconv4', readout=readout)(max_pool)
        outputs = tf.keras.layers.concatenate([conv_1x1, conv_3x3, conv_5x5, pool_proj], axis=3)
        return _head(outputs, inputs, units, num_classes)
    return Dimension_Reductions_V2


Dimension_Reductions_V2 = dr_v2_factory()
Dimension_Reductions_V2R = dr_v2_factory(readout=True)
