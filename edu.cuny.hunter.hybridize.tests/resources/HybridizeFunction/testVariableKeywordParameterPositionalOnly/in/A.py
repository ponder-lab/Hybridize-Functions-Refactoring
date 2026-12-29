import tensorflow as tf

# A keyword naming a positional-only parameter lands in the rest-keyword slot, and the parser drops the marker (#1397).


# The keyword `a` reaches the slot, so a signature would break the call: withheld.
def positional_only(x, a=None, /, **kwargs):
    return tf.matmul(x, x)


# No keyword reaches this slot, but a `/` in the header is read as the marker: still withheld.
def positional_only_unreached(x, /, **kwargs):
    return tf.matmul(x, x)


# A plain neighbour, analyzed as usual: the `/` drops only its own function, not the file.
def neighbour(x, **kwargs):
    return tf.matmul(x, x)


positional_only(tf.ones((2, 2)), a=tf.ones((2, 2)))
positional_only_unreached(tf.ones((2, 2)))
neighbour(tf.ones((2, 2)))
