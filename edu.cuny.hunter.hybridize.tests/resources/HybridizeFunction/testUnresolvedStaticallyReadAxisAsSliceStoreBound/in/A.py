import numpy as np
import tensorflow as tf


def store_bounded(x):
    mask = np.zeros((6, 3), dtype=np.float32)
    mask[: x.shape[1]] = 1.0
    return tf.reduce_sum(x) * tf.constant(mask)


def store_constant(x):
    mask = np.zeros((6, 3), dtype=np.float32)
    mask[:2] = 1.0
    return tf.reduce_sum(x) * tf.constant(mask)


a = tf.ones((2, 4))
b = tf.ones((2, 5))

assert float(tf.reduce_sum(store_bounded(a))) == 8.0 * 12.0
assert float(tf.reduce_sum(store_bounded(b))) == 10.0 * 15.0
assert float(tf.reduce_sum(store_constant(a))) == 8.0 * 6.0
assert float(tf.reduce_sum(store_constant(b))) == 10.0 * 6.0
