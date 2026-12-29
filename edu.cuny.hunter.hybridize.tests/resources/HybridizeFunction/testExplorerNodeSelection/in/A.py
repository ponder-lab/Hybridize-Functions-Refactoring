import tensorflow as tf


def first(x):
    return x


@tf.function
def second(x):
    def inner(y):
        return y

    return inner(x)


class C:
    def method(self, x):
        return x


value = 1
