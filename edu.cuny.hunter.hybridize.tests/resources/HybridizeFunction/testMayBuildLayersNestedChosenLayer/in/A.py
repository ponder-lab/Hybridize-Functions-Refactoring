import tensorflow as tf

# Issue 1375: `Nested.call` chooses between two nested functions, each calling a different
# layer, on a parameter passed both values. Both functions are allocated in `Nested.call`'s
# own node, at two sites, so the callee may be two layers. `Configured.call` makes the same
# choice on a module constant.

USE_A = True


class Nested(tf.keras.layers.Layer):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.a = tf.keras.layers.Dense(4)
        self.b = tf.keras.layers.Dense(4)

    def call(self, x, flag):
        def g1(y):
            return self.a(y)

        def g2(y):
            return self.b(y)

        fn = g1 if flag else g2
        return fn(x)


class Configured(tf.keras.layers.Layer):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.a = tf.keras.layers.Dense(4)
        self.b = tf.keras.layers.Dense(4)

    def call(self, x):
        def g1(y):
            return self.a(y)

        def g2(y):
            return self.b(y)

        fn = g1 if USE_A else g2
        return fn(x)


class Net(tf.keras.Model):

    def __init__(self):
        super().__init__()
        self.nested = Nested()
        self.configured = Configured()

    def call(self, x, flag):
        return self.configured(self.nested(x, flag))


model = Net()
model(tf.ones([2, 4]), False)
model(tf.ones([2, 4]), True)
