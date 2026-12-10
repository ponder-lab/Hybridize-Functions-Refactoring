# `predict_edge` is decorated through an alias that is `tf.function` under TensorFlow 2 and
# another function under TensorFlow 1.
import tensorflow as tf

import tf_utils


@tf_utils.function
def predict_edge(embedded, edge_index):
    row, col = edge_index[0], edge_index[1]
    return tf.reduce_sum(tf.gather(embedded, row) * tf.gather(embedded, col), axis=-1)


print(predict_edge(tf.ones((3, 2)), tf.constant([[0, 1], [1, 2]])))
