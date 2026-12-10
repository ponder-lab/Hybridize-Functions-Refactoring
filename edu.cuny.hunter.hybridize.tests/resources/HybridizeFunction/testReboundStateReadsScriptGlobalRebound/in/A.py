# The script rebinds `lr` between two calls of `step`.
import tensorflow as tf

lr = 0.1


def step(x):
    return x * lr


print(step(tf.constant(1.0)))
lr = 0.01
print(step(tf.constant(1.0)))
