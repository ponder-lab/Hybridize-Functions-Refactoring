# As tf_geometric's `tf_utils.py` does.
import warnings

import tensorflow as tf


def tf_func_warn(func):
    warnings.warn("tf.function is disabled under TensorFlow 1.")
    return func


# disable tf.function for tf 1
if tf.__version__[0] == "1":
    function = tf_func_warn
else:
    function = tf.function
