import tensorflow as tf

import config  # noqa: F401
import scaling

print(scaling.scale(tf.constant(1.0)))
print(scaling.shift(tf.constant(1.0)))
print(scaling.widen(tf.constant(1.0)))
