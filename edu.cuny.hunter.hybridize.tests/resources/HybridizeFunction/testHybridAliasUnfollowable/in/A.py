# Each of `scale`, `shift` and `halve` is decorated through an assignment whose value can't be
# followed to what it binds. `negate` is decorated through a chain of nine aliases of
# `tf.function`, and `double` through a chain of eight.
import tensorflow as tf

import tf_utils

f1 = tf.function
f2 = f1
f3 = f2
f4 = f3
f5 = f4
f6 = f5
f7 = f6
f8 = f7
f9 = f8


@tf_utils.jit_function
def scale(x):
    return x * 2


@tf_utils.plain_function
def shift(x):
    return x + 1


@tf_utils.late_function
def halve(x):
    return x / 2


@f9
def negate(x):
    return -x


@f8
def double(x):
    return x + x


print(scale(tf.constant(1.0)))
print(shift(tf.constant(1.0)))
print(halve(tf.constant(1.0)))
print(negate(tf.constant(1.0)))
print(double(tf.constant(1.0)))
