import unittest

import tensorflow as tf

# Issue 978: a container reaches `use_pair` only at a call the tests declare must fail, and
# a second declared failure passes a bare tensor, so the parameter is tensor-typed by
# declared failures alone. Its conforming call site passes an object holding two tensors,
# which is no container of them, so no conforming evidence remains for a specification,
# and the reason recorded is that the only tensor evidence comes from the declared
# failures, not that a container's form is unsupported. `use_list_pair` is the same with
# only the list guarded, so its declared-failure evidence is the container alone. Each
# conforming call precedes the guards, since a guard dominates every later call in the
# same frame.

case = unittest.TestCase()


class Pair:
    def __init__(self):
        self.left = tf.ones((2, 3))
        self.right = tf.ones((3, 2))


def use_pair(pair):
    return tf.matmul(pair.left, pair.right)


assert use_pair(Pair()).shape == (2, 2)


def use_list_pair(pair):
    return tf.matmul(pair.left, pair.right)


assert use_list_pair(Pair()).shape == (2, 2)

with case.assertRaises(AttributeError):
    use_pair([tf.ones((2, 3)), tf.ones((3, 2))])

with case.assertRaises(AttributeError):
    use_pair(tf.ones((2, 3)))

with case.assertRaises(AttributeError):
    use_list_pair([tf.ones((2, 3)), tf.ones((3, 2))])
