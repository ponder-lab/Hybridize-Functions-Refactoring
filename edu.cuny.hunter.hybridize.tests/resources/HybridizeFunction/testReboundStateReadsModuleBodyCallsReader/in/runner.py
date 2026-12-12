# Importing this module shifts a tensor.
import tensorflow as tf

import scaling

print(scaling.shift(tf.constant(1.0)))
