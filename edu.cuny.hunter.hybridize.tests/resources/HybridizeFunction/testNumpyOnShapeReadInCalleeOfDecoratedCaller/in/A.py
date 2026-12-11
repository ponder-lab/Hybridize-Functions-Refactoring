# https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1372

import numpy as np
import tensorflow as tf


def get_shape(tensor):
    return tensor.shape.as_list()


def inner(x, w):
    y = tf.reshape(x, [-1, 4])
    rows = np.prod(get_shape(y)[:1])
    flat = tf.reshape(y, [rows, -1])
    return tf.matmul(flat, w)


def outer(x, w):
    return inner(x, w) * 2.0


w = tf.ones((4, 5))

for n in (3, 5):
    assert outer(tf.ones((n, 4)), w).shape == (n, 5)
