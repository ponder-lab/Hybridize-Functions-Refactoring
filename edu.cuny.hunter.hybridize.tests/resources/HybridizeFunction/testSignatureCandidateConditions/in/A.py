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


@tf.function
def concatenated_lists(x, l):
    return x * 2


@tf.function
def extended_lists(x, l):
    return x * 2


@tf.function
def computed_numbers(x, n):
    return x * n


@tf.function
def ragged_lists(x, l):
    return x * 2


@tf.function
def text_or_lists(x, v):
    return x * 2


@tf.function
def differently_shaped_lists(x, l):
    return x * 2


@tf.function
def same_rank_lists(x, l):
    return x * 2


@tf.function
def index_stored_lists(x, l):
    return x * 2


@tf.function
def object_stored_lists(x, l):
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
built.append(2.0)
built_lists(tf.ones(3), built)
xs = [1.0]
ys = [2.0]
concatenated_lists(tf.ones(3), xs + ys)
extended = []
extended.extend([1.0, 2.0])
extended_lists(tf.ones(3), extended)
for k in range(3):
    computed_numbers(tf.ones(3), k * 2)
ragged_lists(tf.ones(3), [[1], [2, 3]])
text_or_lists(tf.ones(3), "abc")
text_or_lists(tf.ones(3), [1.0, 2.0])
differently_shaped_lists(tf.ones(3), [1.0, 2.0])
differently_shaped_lists(tf.ones(3), [[1.0, 2.0], [3.0, 4.0]])
same_rank_lists(tf.ones(3), [1.0, 2.0])
same_rank_lists(tf.ones(3), [1.0, 2.0, 3.0])
stored = [3.0, 3.0]
for k in range(2):
    stored[k] = 3.0
index_stored_lists(tf.ones(3), stored)
object_stored = [1.0, 2.0]
for k in range(2):
    object_stored[k] = Config()
object_stored_lists(tf.ones(3), object_stored)
keywords(tf.ones(3), flag=True)
keyword_only(tf.ones(3), y=tf.ones(3))
keyword_only_default(tf.ones(3))
