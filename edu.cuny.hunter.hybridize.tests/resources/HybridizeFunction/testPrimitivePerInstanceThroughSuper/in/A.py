import tensorflow as tf


class Base:
    def m(self, x, rate):
        return x * rate


class Sub(Base):
    def n(self, y):
        return super().m(y, 3)


x = tf.constant([1.0, 2.0])
s = Sub()
assert s.m(x, 2).numpy().tolist() == [2.0, 4.0]
assert s.n(x).numpy().tolist() == [3.0, 6.0]
