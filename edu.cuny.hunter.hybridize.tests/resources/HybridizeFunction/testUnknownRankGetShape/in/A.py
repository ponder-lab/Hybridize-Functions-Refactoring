import numpy as np
import tensorflow as tf

# Issue 1338: `get_shape()` returns the same `TensorShape` as `.shape`, so reading its rank,
# its dimension list or one of its axes is a static shape read. Each parameter arrives with
# an unknown shape, so under the unknown-rank signature each read raises at trace time,
# while the bare `tf.function` traces. `get_shape_ranked` receives a known shape, which
# satisfies the read.


def shape_ndims(s):
    assert s.shape.ndims == 2
    return tf.reduce_sum(s)


def get_shape_ndims(s):
    assert s.get_shape().ndims == 2
    return tf.reduce_sum(s)


def get_shape_as_list(s):
    return tf.range(len(s.get_shape().as_list()))


def get_shape_axis(s):
    return tf.range(s.get_shape()[1])


def get_shape_ranked(s):
    assert s.get_shape().ndims == 2
    return tf.reduce_sum(s)


unresolved = tf.convert_to_tensor(np.asarray(np.zeros((4, 3))).astype(np.float32))

shape_ndims(unresolved)
get_shape_ndims(unresolved)
get_shape_as_list(unresolved)
get_shape_axis(unresolved)
get_shape_ranked(tf.ones((4, 3)))
