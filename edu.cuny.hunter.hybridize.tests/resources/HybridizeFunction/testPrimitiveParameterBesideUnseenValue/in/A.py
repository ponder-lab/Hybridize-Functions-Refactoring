import json

import tensorflow as tf


def scale(x, rate):
    return x * rate


def scale_fixed(x, rate):
    return x * rate


config = json.loads('{"sample_rate": 8000}')
x = tf.constant([1.0, 2.0])

assert scale(x, config.get("sample_rate", 16000)).numpy().tolist() == [8000.0, 16000.0]
assert scale_fixed(x, 16000).numpy().tolist() == [16000.0, 32000.0]
