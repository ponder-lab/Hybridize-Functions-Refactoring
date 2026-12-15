# A broader supplied signature on a function whose concrete function is in a list that the program stores into a slice of itself
# before converting it to a TensorFlow Lite model (#808, wala/ML#1130). The store leaves the list's elements as they were, so the
# function is found exported, and the narrowing is declined.
import tensorflow as tf


@tf.function(input_signature=[tf.TensorSpec(shape=None, dtype=tf.float32)])
def f(t):
    return t + 1


if __name__ == "__main__":
    f(tf.constant(2.0))
    funcs = [f.get_concrete_function()]
    funcs[:] = funcs
    converter = tf.lite.TFLiteConverter.from_concrete_functions(funcs)
