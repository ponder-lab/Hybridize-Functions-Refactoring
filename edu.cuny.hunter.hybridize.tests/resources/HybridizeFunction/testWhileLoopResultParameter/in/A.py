# A function receiving a `tf.while_loop`'s whole result (wala/ML#1379). The summary returns a new list of the loop variables' last values,
# with the positions the call's loop variables have, rather than the caller's `loop_vars` list itself. Since the analysis models that list's
# length and elements, `rs` reduces as an ordinary two-position container instead of being declined as a list a TensorFlow operation returns
# (#1012).
import tensorflow as tf


def g(rs):
    return rs[1] + tf.cast(rs[0], tf.float32)


i = tf.constant(0)
x = tf.ones((2, 3))
r = tf.while_loop(
    lambda i, x: tf.less(i, 3), lambda i, x: (tf.add(i, 1), x * 2.0), [i, x]
)
g(r)
