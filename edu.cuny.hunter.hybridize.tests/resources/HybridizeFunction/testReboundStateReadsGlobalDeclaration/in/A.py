# `state.rescale` rebinds `state.scale`, under a `global` declaration, between two calls of `apply`.
import tensorflow as tf

import state


def apply(x):
    return x * state.scale


print(apply(tf.constant(1.0)))
state.rescale()
print(apply(tf.constant(1.0)))
