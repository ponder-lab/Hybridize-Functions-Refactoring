import tensorflow as tf


@tf.function
def numbers(x, n):
    return x * n


@tf.function
def strings(x, s):
    return x


@tf.function
def texts(x, s):
    return x * 2


@tf.function
def number_lists(x, l):
    return x * tf.reduce_sum(l)


@tf.function
def nested_number_lists(x, m):
    return x * tf.reduce_sum(m)


@tf.function
def mixed_lists(x, l):
    return x


@tf.function
def appended_lists(x, l):
    return x * 2


@tf.function
def built_lists(x, l):
    return x * 2


class Config:
    pass


@tf.function
def objects(x, c):
    return x * 2


@tf.function
def keywords(x, **kwargs):
    return x * 2


@tf.function
def keyword_only(x, *, y):
    return x + y


@tf.function
def keyword_only_default(x, *, y=1.0):
    return x * y


numbers(tf.ones(3), 2)
numbers(tf.ones(4), 2)
strings(tf.ones(3), "a")
objects(tf.ones(3), Config())
texts(tf.ones(3), "abc")
number_lists(tf.ones(3), [1.0, 2.0])
nested_number_lists(tf.ones(3), [[1, 2], [3, 4]])
mixed_lists(tf.ones(3), [1, Config()])
appended = [1.0]
appended.append("a")
appended_lists(tf.ones(3), appended)
built = []
built.append(1.0)
built_lists(tf.ones(3), built)
keywords(tf.ones(3))
keyword_only(tf.ones(3), y=tf.ones(3))
keyword_only_default(tf.ones(3))
