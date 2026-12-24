# Only an eager tensor has `ndim`: a symbolic tensor lacks it, so reading it raises
# `AttributeError: 'Tensor' object has no attribute 'ndim'` under `tf.function`, with or
# without an input signature (#1403). A NumPy array's `ndim` traces fine.
import numpy as np
import tensorflow as tf


def tensor_ndim(preds):
    if preds.ndim == 3:
        preds = tf.argmax(preds, axis=-1, output_type=tf.int32)
    else:
        assert preds.ndim == 2
    return preds


def array_ndim(x):
    a = np.zeros([2, 3])
    return x * float(a.ndim)


def param_array_ndim(a):
    # Called only with an ndarray, but under `tf.function` the argument becomes a symbolic tensor, so this read raises there too.
    return a.ndim


class Holder:
    def __init__(self):
        self.ndim = 2.0


holder = Holder()


def holder_ndim(x):
    return x * holder.ndim


assert tensor_ndim(tf.zeros([2, 4, 5])).shape == (2, 4)
assert tensor_ndim(tf.zeros([2, 4], tf.int32)).shape == (2, 4)
assert (array_ndim(tf.constant([1.0, 2.0])).numpy() == [2.0, 4.0]).all()
assert (holder_ndim(tf.constant([1.0, 2.0])).numpy() == [2.0, 4.0]).all()
assert param_array_ndim(np.zeros([2, 3])) == 2
