# https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1372

import numpy as np
import tensorflow as tf


def get_shape(tensor):
    return tensor.shape.as_list()


def tail_dims(tensor):
    return get_shape(tensor)[-1:]


def flatten_trailing(x, w):
    inner = np.prod(tail_dims(x))
    flat = tf.reshape(x, [-1, inner])
    return tf.matmul(flat, w)


w = tf.ones((4, 5))

for n in (3, 5):
    assert flatten_trailing(tf.ones((n, 4)), w).shape == (n, 5)
