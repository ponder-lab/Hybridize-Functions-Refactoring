# `scale` is decorated through another module's alias of `tf.function`, and `shift` through this
# module's. Each `*_twin` is decorated with `tf.function` itself. `plain` is decorated through an
# alias of a function that isn't `tf.function`.
import tensorflow as tf

import tf_utils

fn = tf.function


def identity(func):
    return func


alias = identity


@tf_utils.function
def scale(x):
    return x * 2


@fn
def shift(x):
    return x + 1


@tf.function
def scale_twin(x):
    return x * 2


@tf.function
def shift_twin(x):
    return x + 1


@alias
def plain(x):
    return x - 1


print(scale(tf.constant(1.0)))
print(shift(tf.constant(1.0)))
print(scale_twin(tf.constant(1.0)))
print(shift_twin(tf.constant(1.0)))
print(plain(tf.constant(1.0)))
