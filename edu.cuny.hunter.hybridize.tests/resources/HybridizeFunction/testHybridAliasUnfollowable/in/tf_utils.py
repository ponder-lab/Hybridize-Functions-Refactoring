import functools

import tensorflow as tf


def make_decorator():
    def decorate(func):
        return func

    return decorate


# `tf.function` with XLA compilation, through a call.
jit_function = functools.partial(tf.function, jit_compile=True)

# A plain wrapper, through a call.
plain_function = make_decorator()

# `tf.function`, through a name bound only at run time.
globals()["late"] = tf.function
late_function = late  # noqa: F821
