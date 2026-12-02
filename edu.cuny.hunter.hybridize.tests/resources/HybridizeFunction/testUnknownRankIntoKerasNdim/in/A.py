# Reduced from spektral's MinCutPool.orthogonality_loss (issue 1335): a tensor converted from a NumPy array reaches the
# parameter with its shape unresolved, so its spec would be `shape=None`, and `K.ndim` is `None`
# when traced under it, so modal_dot's rank assertion fails.

import numpy as np
import tensorflow as tf
from tensorflow.keras import backend as K


def modal_dot(a):
    a_ndim = K.ndim(a)
    assert a_ndim in (2, 3), "Expected a of rank 2 or 3, got {}".format(a_ndim)
    return tf.matmul(a, a, transpose_a=True)


def orthogonality_loss(s):
    return tf.norm(modal_dot(s))


def backend_ndim(s):
    if tf.keras.backend.ndim(s) != 2:
        raise ValueError("Expected rank 2.")
    return tf.reduce_sum(s)


def cast_only(s):
    return tf.cast(s, tf.float64)


def ndim_ranked(s):
    assert K.ndim(s) == 2
    return tf.reduce_sum(s)


x = tf.zeros((4, 3))
unresolved = tf.convert_to_tensor(np.asarray(np.zeros((4, 3))).astype(np.float32))

orthogonality_loss(unresolved)
backend_ndim(unresolved)
cast_only(unresolved)
ndim_ranked(x)
