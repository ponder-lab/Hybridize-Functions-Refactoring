import numpy as np
import tensorflow as tf


def shape_sliced(x):
    return tf.reshape(x, [np.prod(tf.shape(x)[:1]), -1])


def shape_element(x):
    return x * np.square(tf.shape(x)[1])


def sized(x):
    return x / np.sqrt(tf.size(x))


def ranked(x):
    return x * np.square(tf.rank(x))


def dims(t):
    return tf.shape(t)


def through_helper(x):
    return tf.reshape(x, [np.prod(dims(x)[:1]), -1])


def get_shape_list(tensor):
    shape = tensor.shape.as_list()

    non_static_indexes = []
    for index, dim in enumerate(shape):
        if dim is None:
            non_static_indexes.append(index)

    if not non_static_indexes:
        return shape

    dyn_shape = tf.shape(tensor)
    for index in non_static_indexes:
        shape[index] = dyn_shape[index]
    return shape


def through_patcher(x):
    return tf.reshape(x, [np.prod(get_shape_list(x)[:1]), -1])


def get_leading_shape(tensor):
    shape = tensor.shape.as_list()

    if shape[0] is None:
        shape[0:1] = tf.shape(tensor)[0:1]
    return shape


def through_slice_patcher(x):
    return tf.reshape(x, [np.prod(get_leading_shape(x)[:1]), -1])


def merged_into_list(x, extent):
    dims = [1, 1]
    leading = tf.shape(x)[0] if extent is None else extent
    dims[0] = leading
    return x * np.prod(dims)


def merged_after_read(x):
    dims = [1, 1]
    first = x[0, 0]
    leading = tf.shape(x)[0]
    if len(dims) > 1:
        leading = first
    dims[0] = leading
    return x * np.prod(dims)


def listed(x):
    return x * np.prod([tf.shape(x)[0], 3])


def stored(x):
    dims = [1, 1]
    dims[0] = tf.shape(x)[0]
    return x * np.prod(dims)


def leading_pair(t):
    return tf.shape(t)[0], 1


def through_pair(x):
    return x * np.prod(leading_pair(x))


def shape_list(tensor):
    static = tensor.shape.as_list()
    dynamic = tf.shape(tensor)
    return [dynamic[i] if s is None else s for i, s in enumerate(static)]


def through_comprehension(x):
    return tf.reshape(x, [np.prod(shape_list(x)[:1]), -1])


def get_cast_shape_list(tensor):
    shape = tensor.shape.as_list()
    dyn_shape = tf.shape(tensor)
    for index, dim in enumerate(shape):
        if dim is None:
            shape[index] = tf.cast(dyn_shape[index], tf.int32)
    return shape


def through_cast_patcher(x):
    return tf.reshape(x, [np.prod(get_cast_shape_list(x)[:1]), -1])


def get_helper_shape_list(tensor):
    shape = tensor.shape.as_list()
    dyn_shape = dims(tensor)
    for index, dim in enumerate(shape):
        if dim is None:
            shape[index] = dyn_shape[index]
    return shape


def through_helper_patcher(x):
    return tf.reshape(x, [np.prod(get_helper_shape_list(x)[:1]), -1])


def listed_patcher(x):
    dims = [x.shape[0], x.shape[1]]
    if dims[0] is None:
        dims[0] = tf.shape(x)[0]
    return tf.reshape(x, [np.prod(dims[:1]), -1])


def through_closure(x):
    def leading():
        return tf.shape(x)[0]

    return x * np.square(leading())


def attribute_sliced(x):
    return tf.reshape(x, [np.prod(x.shape[:1]), -1])


def merged_static(x):
    static = x.shape[0]
    leading = tf.shape(x)[0] if static is None else static
    return tf.reshape(x, [np.prod([leading, 1]), -1])


def merged_into_shape(x):
    dims = x.shape.as_list()
    first = x[0, 0]
    leading = tf.shape(x)[0]
    if len(dims) > 1:
        leading = first
    dims[0] = leading
    return x * np.prod(dims)


m = tf.ones((3, 4))

assert shape_sliced(m).shape == (3, 4)
assert float(tf.reduce_sum(shape_element(m))) == 12.0 * 16.0
assert abs(float(tf.reduce_sum(sized(m))) - 12.0 / np.sqrt(12.0)) < 1e-4
assert float(tf.reduce_sum(ranked(m))) == 12.0 * 4.0
assert through_helper(m).shape == (3, 4)
assert through_patcher(m).shape == (3, 4)
assert through_slice_patcher(m).shape == (3, 4)
assert float(tf.reduce_sum(merged_into_list(m, 2))) == 24.0
assert float(tf.reduce_sum(merged_after_read(m))) == 12.0
assert float(tf.reduce_sum(listed(m))) == 12.0 * 9.0
assert float(tf.reduce_sum(stored(m))) == 12.0 * 3.0
assert float(tf.reduce_sum(through_pair(m))) == 12.0 * 3.0
assert through_comprehension(m).shape == (3, 4)
assert through_cast_patcher(m).shape == (3, 4)
assert through_helper_patcher(m).shape == (3, 4)
assert listed_patcher(m).shape == (3, 4)
assert float(tf.reduce_sum(through_closure(m))) == 12.0 * 9.0
assert attribute_sliced(m).shape == (3, 4)
assert merged_static(m).shape == (3, 4)
assert float(tf.reduce_sum(merged_into_shape(m))) == 12.0 * 4.0
