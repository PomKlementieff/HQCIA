# Control experiment for Reviewer 2, Comment 2:
# identical Inception modules with the quantum 1x1 QConv replaced by a classical 1x1 Conv2D.
# Everything else (branch widths, activations, pooling, head, optimizer) is kept fixed.

import tensorflow as tf


def Naive_Classical(img_shape, units, num_classes):
    inputs = tf.keras.Input(shape=img_shape)
    conv_1x1 = tf.keras.layers.Conv2D(filters=8, kernel_size=(1, 1), activation='relu', name='cconv1')(inputs)
    conv_3x3 = tf.keras.layers.Conv2D(filters=8, kernel_size=(3, 3), padding='same', activation='relu')(inputs)
    conv_5x5 = tf.keras.layers.Conv2D(filters=8, kernel_size=(5, 5), padding='same', activation='relu')(inputs)
    max_pool = tf.keras.layers.MaxPool2D(pool_size=(3, 3), strides=(1, 1), padding='same')(inputs)
    outputs = tf.keras.layers.concatenate([conv_1x1, conv_3x3, conv_5x5, max_pool], axis=3)
    x = tf.keras.layers.Flatten()(outputs)
    x = tf.keras.layers.Dropout(0.2)(x)
    x = tf.keras.layers.Dense(units, activation='relu')(x)
    prediction_layer = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
    model = tf.keras.Model(inputs, prediction_layer)
    model.compile(optimizer=tf.keras.optimizers.Adam(),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    model.summary()
    return model


def Dimension_Reductions_Classical(img_shape, units, num_classes):
    inputs = tf.keras.Input(shape=img_shape)
    conv_1x1 = tf.keras.layers.Conv2D(filters=16, kernel_size=(1, 1), activation='relu', name='cconv1')(inputs)
    conv_3x3_reduce = tf.keras.layers.Conv2D(filters=8, kernel_size=(1, 1), activation='relu', name='cconv2')(inputs)
    conv_3x3 = tf.keras.layers.Conv2D(filters=16, kernel_size=(3, 3), padding='same', activation='relu')(conv_3x3_reduce)
    conv_5x5_reduce = tf.keras.layers.Conv2D(filters=8, kernel_size=(1, 1), activation='relu', name='cconv3')(inputs)
    conv_5x5 = tf.keras.layers.Conv2D(filters=16, kernel_size=(5, 5), padding='same', activation='relu')(conv_5x5_reduce)
    max_pool = tf.keras.layers.MaxPool2D(pool_size=(3, 3), strides=(1, 1), padding='same')(inputs)
    pool_proj = tf.keras.layers.Conv2D(filters=16, kernel_size=(1, 1), activation='relu', name='cconv4')(max_pool)
    outputs = tf.keras.layers.concatenate([conv_1x1, conv_3x3, conv_5x5, pool_proj], axis=3)
    x = tf.keras.layers.Flatten()(outputs)
    x = tf.keras.layers.Dropout(0.2)(x)
    x = tf.keras.layers.Dense(units, activation='relu')(x)
    prediction_layer = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
    model = tf.keras.Model(inputs, prediction_layer)
    model.compile(optimizer=tf.keras.optimizers.Adam(),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    model.summary()
    return model


def naive_classical_factory(use_1x1=True, use_3x3=True, use_5x5=True):
    """Classical-1x1 counterparts of the naive ablation variants."""
    def Naive_Classical_Abl(img_shape, units, num_classes):
        inputs = tf.keras.Input(shape=img_shape)
        branches = []
        if use_1x1:
            branches.append(tf.keras.layers.Conv2D(8, (1, 1), activation='relu', name='cconv1')(inputs))
        if use_3x3:
            branches.append(tf.keras.layers.Conv2D(8, (3, 3), padding='same', activation='relu')(inputs))
        if use_5x5:
            branches.append(tf.keras.layers.Conv2D(8, (5, 5), padding='same', activation='relu')(inputs))
        branches.append(tf.keras.layers.MaxPool2D((3, 3), strides=(1, 1), padding='same')(inputs))
        outputs = tf.keras.layers.concatenate(branches, axis=3)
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
    return Naive_Classical_Abl


Naive_Classical_wo_3x3 = naive_classical_factory(use_3x3=False)
Naive_Classical_wo_5x5 = naive_classical_factory(use_5x5=False)
