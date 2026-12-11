# https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1372

import numpy as np
import tensorflow as tf


def get_shape(tensor):
    return tensor.shape.as_list()


def flatten_leading(x, w):
    rows = np.prod(get_shape(x)[:1])
    flat = tf.reshape(x, [rows, -1])
    return tf.matmul(flat, w)


t = tf.ones((3, 4))
w = tf.ones((4, 5))
assert flatten_leading(t, w).shape == (3, 5)
