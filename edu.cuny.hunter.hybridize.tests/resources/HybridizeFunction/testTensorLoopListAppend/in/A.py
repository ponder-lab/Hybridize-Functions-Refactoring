# Fixture for #1350, distilling Unsupervised-ASR's ctc_shrink: a for loop over a tf.range or
# over a tensor is staged by AutoGraph as a tf.while_loop, whose body is traced once in the
# loop's own graph. A tensor appended to a list defined before the loop stays in that graph, so
# reading the list after the loop raises an InaccessibleTensorError (tf.stack) or sees one
# element (len), and the conversion is declined. A loop over a Python range or a NumPy array is
# unrolled during tracing, a tf.range loop that only updates a tensor accumulator is staged
# faithfully, and a list appended to but read only inside the loop, or not at all, stays in
# the loop's graph, so each of those remains convertible. So does a list the loop makes
# afresh on each iteration, which AutoGraph carries as a loop variable, and a list an
# enclosing loop makes afresh and reads before the staged loop. A read in a later iteration
# of an enclosing loop of a list made before it is after the staged loop, and raises.
import numpy as np
import tensorflow as tf


def range_append(x):
    fires = []
    for t in tf.range(3):
        fires.append(x[:, t] > 0)
    return tf.stack(fires, 1)


def range_append_merge(x):
    fires = []
    for t in tf.range(3):
        fires.append(x[:, t] > 0)
    if x.shape[0] > 1:
        out = fires
    else:
        out = [x[:, 0] > 0]
    return tf.stack(out, 1)


def ctc_shrink(logits):
    batch_size, len_time, dim_output = logits.shape
    blk = dim_output - 1
    tokens = tf.argmax(logits, -1)
    list_fires = []
    token_prev = tf.ones((batch_size), tf.int64) * -1
    blk_batch = tf.cast(tf.ones((batch_size), tf.int32) * blk, tf.int64)
    pad_batch = tf.zeros((batch_size), tf.int64)

    for t in tf.range(len_time):
        token = tokens[:, t]
        fire_place = tf.logical_and(token != blk_batch, token != token_prev)
        fire_place = tf.logical_and(fire_place, token != pad_batch)
        list_fires.append(fire_place)
        token_prev = token

    fires = tf.stack(list_fires, 1)
    label_len = tf.reduce_sum(tf.cast(fires, tf.int32), -1)
    max_label_len = tf.reduce_max(label_len)
    list_ls = []
    for b in tf.range(batch_size):
        l = tf.gather_nd(logits[b, :, :], tf.where(fires[b]))
        pad_l = tf.zeros([max_label_len - tf.shape(l)[0], dim_output])
        list_ls.append(tf.concat([l, pad_l], 0))

    logits_shrunk = tf.stack(list_ls, 0)
    return logits_shrunk


def tensor_append(x):
    out = []
    for e in tf.constant([1.0, 2.0, 3.0]):
        out.append(e * x)
    return tf.stack(out)


def range_extend(x):
    fires = []
    for t in tf.range(3):
        fires.extend([x[:, t] > 0])
    return tf.stack(fires, 1)


def range_append_len(x):
    fires = []
    for t in tf.range(3):
        fires.append(x[:, t] > 0)
    return len(fires)


def nested_append(x):
    out = []
    for i in range(2):
        fires = []
        for t in tf.range(3):
            fires.append(x[:, t] > 0)
        out.append(tf.stack(fires, 1))
    return tf.stack(out)


def nested_read_next(x):
    acc = tf.zeros((2,))
    fires = [x[:, 0] > 0]
    for i in range(2):
        acc += tf.cast(tf.stack(fires, 1)[:, 0], tf.float32)
        for t in tf.range(3):
            fires.append(x[:, t] > 0)
    return acc


def python_range_append(x):
    fires = []
    for t in range(3):
        fires.append(x[:, t] > 0)
    return tf.stack(fires, 1)


def numpy_append(x):
    out = []
    for row in np.ones((3, 2), np.float32):
        out.append(row * x)
    return tf.stack(out)


def range_accumulate(x):
    acc = tf.zeros((2,))
    for t in tf.range(3):
        acc += x[:, t]
    return acc


def range_append_unread(x):
    fires = []
    for t in tf.range(3):
        fires.append(x[:, t] > 0)
    return tf.reduce_sum(x)


def range_append_in_loop_read(x):
    acc = tf.zeros((2,))
    for t in tf.range(3):
        parts = []
        parts.append(x[:, t])
        acc += tf.add_n(parts)
    return acc


def range_fresh_read_after(x):
    for t in tf.range(3):
        parts = []
        parts.append(x[:, t])
    return tf.stack(parts)


def nested_fresh_read_before(x):
    acc = tf.zeros((2,))
    for i in range(2):
        fires = [x[:, 0] > 0]
        acc += tf.cast(tf.stack(fires, 1)[:, 0], tf.float32)
        for t in tf.range(3):
            fires.append(x[:, t] > 0)
    return acc


x = tf.ones((2, 3))
v = tf.ones((2,))
assert range_append(x).shape == (2, 3)
assert range_append_merge(x).shape == (2, 3)
assert ctc_shrink(tf.random.uniform((2, 4, 5))).shape[0] == 2
assert tensor_append(v).shape == (3, 2)
assert range_extend(x).shape == (2, 3)
assert range_append_len(x) == 3
assert nested_append(x).shape == (2, 2, 3)
assert nested_read_next(x).shape == (2,)
assert python_range_append(x).shape == (2, 3)
assert numpy_append(v).shape == (3, 2)
assert range_accumulate(x).shape == (2,)
assert float(range_append_unread(x)) == 6.0
assert range_append_in_loop_read(x).shape == (2,)
assert range_fresh_read_after(x).shape == (1, 2)
assert nested_fresh_read_before(x).shape == (2,)
