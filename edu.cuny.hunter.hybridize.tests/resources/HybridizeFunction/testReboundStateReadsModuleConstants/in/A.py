# Each function reads a constant that `params` binds at its top level. Nothing binds one again.
import tensorflow as tf

import params as par
from params import token_eos


def mask(y):
    return tf.cast(tf.math.not_equal(y, par.pad_token), tf.float32)


def prepend_sos(x):
    return tf.concat([tf.fill((1,), par.token_sos), x], 0)


def ends(x):
    return tf.math.equal(x, token_eos)


y = tf.constant([1, 389, 390])
print(mask(y))
print(mask(y))
print(prepend_sos(y))
print(ends(y))
