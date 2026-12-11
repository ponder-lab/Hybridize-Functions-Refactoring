# https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1372

import numpy as np
import tensorflow as tf


def get_shape(tensor):
    return tensor.shape.as_list()


def flatten_reshaped(x, w):
    y = tf.reshape(x, [-1, 4])
    rows = np.prod(get_shape(y)[:1])
    flat = tf.reshape(y, [rows, -1])
    return tf.matmul(flat, w)


def flatten_reshaped_tail(x, w):
    y = tf.reshape(x, [-1, 4])
    inner = np.prod(get_shape(y)[-1:])
    flat = tf.reshape(y, [-1, inner])
    return tf.matmul(flat, w)


w = tf.ones((4, 5))

for n in (3, 5):
    assert flatten_reshaped(tf.ones((n, 4)), w).shape == (n, 5)
    assert flatten_reshaped_tail(tf.ones((n, 4)), w).shape == (n, 5)
