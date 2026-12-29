import tensorflow as tf

# A rest-keyword slot outside Keras is reached only by what the program's own call sites pass,
# so they decide whether an input signature would break a call (#1397).


# No call passes a keyword the slot would take: a signature is written.
def plain(x, **kwargs):
    return tf.matmul(x, x)


# A keyword the named parameter takes never reaches the slot.
def named(x, y=None, **kwargs):
    return tf.matmul(x, y)


class Holder(tf.Module):
    def method(self, x, **kwargs):
        return tf.matmul(x, x)

    # A method's call sites reach its slot as a function's do: withheld.
    def extra_method(self, x, **kwargs):
        return tf.matmul(x, x)

    def unpacked_method(self, x, **kwargs):
        return tf.matmul(x, x)


# A keyword no named parameter takes reaches the slot: withheld.
def extra(x, **kwargs):
    return tf.matmul(x, x)


# An unpacked mapping's keys are unknown: withheld.
def unpacked(x, **kwargs):
    return tf.matmul(x, x)


# A parameter named `null` takes no unpacked mapping: still withheld.
def null_named(x, null=None, **kwargs):
    return tf.matmul(x, x)


# Never called, so nothing settles what reaches the slot, and ignorance is not absence.
def uncalled(x, **kwargs):
    return tf.matmul(x, x)


# The function's own signature has not disabled a slot no keyword reaches: no warning.
@tf.function(input_signature=[tf.TensorSpec(shape=(2, 2), dtype=tf.float32)])
def supplied_unreached(x, **kwargs):
    return tf.matmul(x, x)


options = {"a": tf.ones((2, 2))}

plain(tf.ones((2, 2)))
plain(x=tf.ones((2, 2)))
named(tf.ones((2, 2)), y=tf.ones((2, 2)))
Holder().method(tf.ones((2, 2)))
Holder().extra_method(tf.ones((2, 2)), flag=True)
Holder().unpacked_method(tf.ones((2, 2)), **options)
extra(tf.ones((2, 2)), flag=True)
unpacked(tf.ones((2, 2)), **options)
null_named(tf.ones((2, 2)), **options)
supplied_unreached(tf.ones((2, 2)))
