# `scale` and `shift` are decorated through an alias of `tf.function` imported from `tf_utils`, the
# second under another name. Each `*_twin` is decorated with `tf.function` itself.
import tensorflow as tf

from tf_utils import function
from tf_utils import function as tf_function


@function
def scale(x):
    return x * 2


@tf_function
def shift(x):
    return x + 1


@tf.function
def scale_twin(x):
    return x * 2


@tf.function
def shift_twin(x):
    return x + 1


print(scale(tf.constant(1.0)))
print(shift(tf.constant(1.0)))
print(scale_twin(tf.constant(1.0)))
print(shift_twin(tf.constant(1.0)))
