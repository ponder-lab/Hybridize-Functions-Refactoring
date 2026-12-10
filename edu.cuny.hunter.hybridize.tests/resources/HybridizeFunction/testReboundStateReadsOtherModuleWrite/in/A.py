# This module rebinds `params.lr` between two calls of `step`.
import tensorflow as tf

import params as par


def step(x):
    return x * par.lr


print(step(tf.constant(1.0)))
par.lr = 0.01
print(step(tf.constant(1.0)))
