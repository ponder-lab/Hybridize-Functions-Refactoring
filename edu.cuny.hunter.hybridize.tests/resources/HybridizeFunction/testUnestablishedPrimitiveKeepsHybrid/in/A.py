# Reduced from Unsupervised-ASR's `train_G_supervised` (`main_EODM.py`), whose `dim_output` is `len(args.token2idx)`: an `int` of
# unknown value, the same at every call. The analysis can't show that such a primitive varies, so removing the developer's decorator
# isn't justified, and the hybrid `hybrid_step` keeps it. Converting a function on a primitive that may vary is still declined, so the
# eager `eager_step` isn't converted. `relayed_step` receives one known constant and one unknown value, still not two known values.
# `paired_step` receives one tuple of two constants, distinct but in different positions, so they don't vary either. `appended_step`
# receives one list built by `append`, whose elements have no known positions, so its two constants don't vary either. `cyclic_step`
# receives a list holding itself, whose elements are walked once; TensorFlow raises on such an argument, so the call is guarded.
import tensorflow as tf

vocab = {"a": 0, "b": 1, "c": 2}
dim_output = len(vocab)


@tf.function
def hybrid_step(x, dim_output):
    return tf.one_hot(x, dim_output)


def eager_step(x, dim_output):
    return tf.one_hot(x, dim_output)


@tf.function
def relayed_step(x, depth):
    return tf.one_hot(x, depth)


@tf.function
def paired_step(x, depths):
    return tf.one_hot(x, depths[0]) + tf.one_hot(x, depths[1] - 1)


@tf.function
def appended_step(x, depths):
    return tf.one_hot(x, depths[0]) + tf.one_hot(x, depths[1] - 1)


@tf.function
def cyclic_step(x, nested):
    return tf.one_hot(x, 3)


for _ in range(3):
    hybrid_step(tf.constant([0, 1]), dim_output)
    eager_step(tf.constant([0, 1]), dim_output)

relayed_step(tf.constant([0, 1]), 3)
relayed_step(tf.constant([0, 1]), dim_output)
paired_step(tf.constant([0, 1]), (3, 4))

appended = []
appended.append(3)
appended.append(4)
appended_step(tf.constant([0, 1]), appended)

cyclic = [0]
cyclic[0] = cyclic

try:
    cyclic_step(tf.constant([0, 1]), cyclic)
except RecursionError:
    pass

print(hybrid_step.experimental_get_tracing_count())  # 1
print(relayed_step.experimental_get_tracing_count())  # 1
print(paired_step.experimental_get_tracing_count())  # 1
print(appended_step.experimental_get_tracing_count())  # 1
