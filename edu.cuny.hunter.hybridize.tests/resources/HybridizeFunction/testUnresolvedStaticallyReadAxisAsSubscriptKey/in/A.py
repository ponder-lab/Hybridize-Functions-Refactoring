import numpy as np
import tensorflow as tf


def store_index(x):
    mask = np.zeros((6, 3), dtype=np.float32)
    mask[x.shape[1]] = 1.0
    return tf.reduce_sum(x) * tf.constant(mask)


def read_index(x):
    table = np.arange(18, dtype=np.float32).reshape((6, 3))
    return tf.reduce_sum(x) * tf.constant(table[x.shape[1]])


def store_tuple(x):
    mask = np.zeros((6, 3), dtype=np.float32)
    mask[x.shape[1], 0] = 1.0
    return tf.reduce_sum(x) * tf.constant(mask)


def store_tuple_slice(x):
    mask = np.zeros((6, 3), dtype=np.float32)
    mask[x.shape[1], :] = 1.0
    return tf.reduce_sum(x) * tf.constant(mask)


def read_tuple(x):
    table = np.arange(18, dtype=np.float32).reshape((6, 3))
    return tf.reduce_sum(x) * tf.constant(table[x.shape[1], 0])


def read_tuple_slice(x):
    table = np.arange(18, dtype=np.float32).reshape((6, 3))
    return tf.reduce_sum(x) * tf.constant(table[x.shape[1], :])


def read_last_of_four(x):
    table = np.arange(48, dtype=np.float32).reshape((2, 2, 2, 6))
    return tf.reduce_sum(x) * tf.constant(table[:, :, :, x.shape[1]])


def read_literal(x):
    table = np.arange(18, dtype=np.float32).reshape((6, 3))
    return tf.reduce_sum(x) * tf.constant(table[1])


def store_literal(x):
    mask = np.zeros((6, 3), dtype=np.float32)
    mask[1, :] = 1.0
    return tf.reduce_sum(x) * tf.constant(mask)


def read_index_pinned(x):
    table = np.arange(18, dtype=np.float32).reshape((6, 3))
    return tf.reduce_sum(x) * tf.constant(table[x.shape[0]])


def read_tuple_pinned(x):
    table = np.arange(18, dtype=np.float32).reshape((6, 3))
    return tf.reduce_sum(x) * tf.constant(table[x.shape[0], 0])


def store_tuple_slice_pinned(x):
    mask = np.zeros((6, 3), dtype=np.float32)
    mask[x.shape[0], :] = 1.0
    return tf.reduce_sum(x) * tf.constant(mask)


def read_tuple_slice_pinned(x):
    table = np.arange(18, dtype=np.float32).reshape((6, 3))
    return tf.reduce_sum(x) * tf.constant(table[x.shape[0], :])


class Recorded:
    def __init__(self):
        self.k = 1

    def field_unrelated(self, x):
        table = np.arange(18, dtype=np.float32).reshape((6, 3))
        self.n = x.shape[1]
        return tf.reduce_sum(x) * tf.constant(table[self.k])


def enumerate_index(z):
    table = np.arange(18, dtype=np.float32).reshape((6, 3))
    total = 0.0
    for i, d in enumerate(z.shape):
        total += table[i, 0]
    return tf.reduce_sum(z) * total


def enumerate_tuple_index(z):
    table = np.arange(18, dtype=np.float32).reshape((6, 3))
    total = 0.0
    for t in enumerate(z.shape):
        total += table[t[0], 0]
    return tf.reduce_sum(z) * total


def enumerate_start(z):
    table = np.arange(18, dtype=np.float32).reshape((6, 3))
    total = 0.0
    for i, d in enumerate(z.shape, start=1):
        total += table[i, 0]
    return tf.reduce_sum(z) * total


def enumerate_element(z):
    table = np.arange(18, dtype=np.float32).reshape((6, 3))
    total = 0.0
    for i, d in enumerate(z.shape):
        total += table[d, 0]
    return tf.reduce_sum(z) * total


def dynamic_fallback(z):
    dynamic = tf.shape(z)
    static = z.shape.as_list()
    dims = []
    for i, d in enumerate(static):
        if d is not None:
            dims.append(d)
        else:
            dims.append(dynamic[i])
    return tf.reduce_sum(z) * tf.cast(tf.reduce_prod(dims), tf.float32)


a = tf.ones((2, 4))
b = tf.ones((2, 5))

assert float(tf.reduce_sum(store_index(a))) == 8.0 * 3.0
assert float(tf.reduce_sum(store_index(b))) == 10.0 * 3.0
assert float(tf.reduce_sum(read_index(a))) == 8.0 * 39.0
assert float(tf.reduce_sum(read_index(b))) == 10.0 * 48.0
assert float(tf.reduce_sum(store_tuple(a))) == 8.0
assert float(tf.reduce_sum(store_tuple(b))) == 10.0
assert float(tf.reduce_sum(store_tuple_slice(a))) == 8.0 * 3.0
assert float(tf.reduce_sum(store_tuple_slice(b))) == 10.0 * 3.0
assert float(tf.reduce_sum(read_tuple(a))) == 8.0 * 12.0
assert float(tf.reduce_sum(read_tuple(b))) == 10.0 * 15.0
assert float(tf.reduce_sum(read_tuple_slice(a))) == 8.0 * 39.0
assert float(tf.reduce_sum(read_tuple_slice(b))) == 10.0 * 48.0
assert float(tf.reduce_sum(read_last_of_four(a))) == 8.0 * 200.0
assert float(tf.reduce_sum(read_last_of_four(b))) == 10.0 * 208.0
assert float(tf.reduce_sum(read_literal(a))) == 8.0 * 12.0
assert float(tf.reduce_sum(read_literal(b))) == 10.0 * 12.0
assert float(tf.reduce_sum(store_literal(a))) == 8.0 * 3.0
assert float(tf.reduce_sum(store_literal(b))) == 10.0 * 3.0
assert float(tf.reduce_sum(read_index_pinned(a))) == 8.0 * 21.0
assert float(tf.reduce_sum(read_index_pinned(b))) == 10.0 * 21.0
assert float(tf.reduce_sum(read_tuple_pinned(a))) == 8.0 * 6.0
assert float(tf.reduce_sum(read_tuple_pinned(b))) == 10.0 * 6.0
assert float(tf.reduce_sum(store_tuple_slice_pinned(a))) == 8.0 * 3.0
assert float(tf.reduce_sum(store_tuple_slice_pinned(b))) == 10.0 * 3.0
assert float(tf.reduce_sum(read_tuple_slice_pinned(a))) == 8.0 * 21.0
assert float(tf.reduce_sum(read_tuple_slice_pinned(b))) == 10.0 * 21.0
c = tf.ones((2, 3))
e = tf.ones((4, 3))
assert float(tf.reduce_sum(enumerate_index(c))) == 18.0
assert float(tf.reduce_sum(enumerate_index(e))) == 36.0
assert float(tf.reduce_sum(enumerate_tuple_index(c))) == 18.0
assert float(tf.reduce_sum(enumerate_tuple_index(e))) == 36.0
assert float(tf.reduce_sum(enumerate_start(c))) == 54.0
assert float(tf.reduce_sum(enumerate_start(e))) == 108.0
assert float(tf.reduce_sum(enumerate_element(c))) == 90.0
assert float(tf.reduce_sum(enumerate_element(e))) == 252.0
assert float(tf.reduce_sum(dynamic_fallback(c))) == 36.0
assert float(tf.reduce_sum(dynamic_fallback(e))) == 144.0
recorded = Recorded()
assert float(tf.reduce_sum(recorded.field_unrelated(a))) == 8.0 * 12.0
assert float(tf.reduce_sum(recorded.field_unrelated(b))) == 10.0 * 12.0
