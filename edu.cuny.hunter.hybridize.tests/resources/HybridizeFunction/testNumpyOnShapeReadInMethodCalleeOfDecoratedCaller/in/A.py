# https://github.com/ponder-lab/Hybridize-Functions-Refactoring/issues/1372

import numpy as np
import tensorflow as tf


def get_shape(tensor):
    return tensor.shape.as_list()


class Flattener:
    def inner(self, x, w):
        rows = np.prod(get_shape(x)[:1])
        flat = tf.reshape(x, [rows, -1])
        return tf.matmul(flat, w)

    def inner_reshaped(self, x, w):
        y = tf.reshape(x, [-1, 4])
        rows = np.prod(get_shape(y)[:1])
        flat = tf.reshape(y, [rows, -1])
        return tf.matmul(flat, w)

    def inner_weights(self, x, w):
        k = np.prod(get_shape(w)[:1])
        flat = tf.reshape(x, [-1, k])
        return tf.matmul(flat, w)

    def outer_method(self, x, w):
        return self.inner(x, w) * 2.0

    def outer_method_reshaped(self, x, w):
        return self.inner_reshaped(x, w) * 2.0

    def outer_method_weights(self, x, w):
        return self.inner_weights(x, w) * 2.0


flattener = Flattener()


def outer(x, w):
    return flattener.inner(x, w) * 2.0


def outer_reshaped(x, w):
    return flattener.inner_reshaped(x, w) * 2.0


def outer_weights(x, w):
    return flattener.inner_weights(x, w) * 2.0


def inner_weights_function(x, w):
    k = np.prod(get_shape(w)[:1])
    flat = tf.reshape(x, [-1, k])
    return tf.matmul(flat, w)


def outer_weights_function(x, w):
    return inner_weights_function(x, w) * 2.0


w = tf.ones((4, 5))

for n in (3, 5):
    t = tf.ones((n, 4))
    assert outer(t, w).shape == (n, 5)
    assert outer_reshaped(t, w).shape == (n, 5)
    assert flattener.outer_method(t, w).shape == (n, 5)
    assert flattener.outer_method_reshaped(t, w).shape == (n, 5)
    assert outer_weights(t, w).shape == (n, 5)
    assert flattener.outer_method_weights(t, w).shape == (n, 5)
    assert outer_weights_function(t, w).shape == (n, 5)
