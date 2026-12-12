import tensorflow as tf


def restore(y, n, flag):
    m = n
    if flag:
        m = -1
    return tf.reshape(y, [m])


c = tf.ones([6, 5])
print(restore(tf.ones([2, 3]), tf.shape(c)[0], True).shape)
