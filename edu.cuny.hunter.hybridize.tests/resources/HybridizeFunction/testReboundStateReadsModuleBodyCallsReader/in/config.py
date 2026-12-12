# Its body scales a tensor between two bindings of `factor`, and imports `runner`, which shifts
# one, between two bindings of `offset`. It widens one only after its last binding of `margin`.
import tensorflow as tf

import scaling

factor = 2.0
print(scaling.scale(tf.constant(1.0)))
factor = 3.0

offset = 1.0
import runner  # noqa: E402,F401

offset = 2.0

margin = 0.5
margin = 0.25
print(scaling.widen(tf.constant(1.0)))
