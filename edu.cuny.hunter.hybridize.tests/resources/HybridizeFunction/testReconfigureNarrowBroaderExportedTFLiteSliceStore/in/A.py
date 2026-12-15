# A broader supplied signature on a function whose concrete function is stored into a slice of the list the program converts to a
# TensorFlow Lite model (#808, wala/ML#1130). The store writes the elements of the list on its right into the converted list, so the
# function is found exported, and the narrowing is declined.
import tensorflow as tf


@tf.function(input_signature=[tf.TensorSpec(shape=None, dtype=tf.float32)])
def f(t):
    return t + 1


if __name__ == "__main__":
    f(tf.constant(2.0))
    funcs = []
    funcs[:] = [f.get_concrete_function()]
    converter = tf.lite.TFLiteConverter.from_concrete_functions(funcs)
