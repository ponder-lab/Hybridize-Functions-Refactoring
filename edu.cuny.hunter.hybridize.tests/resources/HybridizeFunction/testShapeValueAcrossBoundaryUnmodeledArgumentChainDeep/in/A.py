import tensorflow as tf


def reshape_to(y, n):
    return tf.reshape(y, [n, -1])


def inner(y, n):
    return reshape_to(y, n)


def mid(y, n):
    return inner(y, n)


def forward(y, n):
    return mid(y, n)


a = tf.ones([2, 6])
b = tf.ones([3, 4])
c = tf.ones([3, 5])
print(forward(a, 2).shape)
print(forward(b, tf.shape(c)[0]).shape)
