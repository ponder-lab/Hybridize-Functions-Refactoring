import tensorflow as tf


class PositionEmbedding(tf.keras.layers.Layer):

    def call(self, inputs, start=1):
        length = tf.shape(inputs)[1]
        return tf.cast(tf.range(start, length + start), tf.float32)


class Model(tf.keras.Model):

    def __init__(self):
        super(Model, self).__init__()
        self.pos_embedding = PositionEmbedding()

    def call(self, x, past=None):
        past_length = 1 if past is None else tf.shape(past)[-2]
        return x + self.pos_embedding(x, start=past_length)


model = Model()
print(model(tf.ones([2, 3])).shape)
print(model(tf.ones([2, 3]), past=tf.ones([2, 4, 5])).shape)
