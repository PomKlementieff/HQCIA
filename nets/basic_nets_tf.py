# Baseline QCNN with the TF statevector port of QConv (identical circuit/weights/readout).
import tensorflow as tf
from quantum_layer_qcnn_tf import QConvTF


def QCNN_TF(img_shape, units, num_classes):
    m = tf.keras.models.Sequential()
    m.add(QConvTF(filter_size=2, depth=8, activation='relu', name='qconv1', input_shape=img_shape))
    m.add(tf.keras.layers.Flatten())
    m.add(tf.keras.layers.Dense(units, activation='relu'))
    m.add(tf.keras.layers.Dense(num_classes, activation='softmax'))
    m.compile(optimizer=tf.keras.optimizers.Adam(),
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
    m.summary()
    return m
