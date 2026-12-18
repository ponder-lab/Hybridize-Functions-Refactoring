import abc
import collections
import dataclasses

import tensorflow as tf


class Scaler:
    def scale(self, x, rate):
        return x * rate


class Dataset:
    def scale(self, x, rate):
        return x * rate


class Shared:
    def scale(self, x, rate):
        return x * rate


class Looped:
    def scale(self, x, rate):
        return x * rate


class Top(tf.keras.layers.Layer):
    def call(self, x, rate):
        return x * rate


class Abstract(tf.keras.layers.Layer, abc.ABC):
    def call(self, x, rate):
        return x * rate


@dataclasses.dataclass(frozen=True)
class Frozen:
    def scale(self, x, rate):
        return x * rate


class Equal:
    def __eq__(self, other):
        return isinstance(other, Equal)

    def __hash__(self):
        return 0

    def scale(self, x, rate):
        return x * rate


class Pair(collections.namedtuple("Pair", "a b")):
    def scale(self, x, rate):
        return x * rate


class Wrapped(tf.experimental.ExtensionType):
    value: tf.Tensor

    def scale(self, rate):
        return self.value * rate


x = tf.constant([1.0, 2.0])

first = Scaler()
second = Scaler()
assert first.scale(x, 2).numpy().tolist() == [2.0, 4.0]
assert second.scale(x, 3).numpy().tolist() == [3.0, 6.0]

first_dataset = Dataset()
second_dataset = Dataset()
assert first_dataset.scale(x, 2).numpy().tolist() == [2.0, 4.0]
assert second_dataset.scale(x, 3).numpy().tolist() == [3.0, 6.0]

shared = Shared()
assert shared.scale(x, 2).numpy().tolist() == [2.0, 4.0]
assert shared.scale(x, 3).numpy().tolist() == [3.0, 6.0]

for rate in [2, 3]:
    assert Looped().scale(x, rate).numpy().tolist() == [rate * 1.0, rate * 2.0]

first_layer = Top()
second_layer = Top()
assert first_layer(x, 2).numpy().tolist() == [2.0, 4.0]
assert second_layer(x, 3).numpy().tolist() == [3.0, 6.0]

first_wrapped = Wrapped(x)
second_wrapped = Wrapped(x)
assert first_wrapped.scale(2).numpy().tolist() == [2.0, 4.0]
assert second_wrapped.scale(3).numpy().tolist() == [3.0, 6.0]

first_abstract = Abstract()
second_abstract = Abstract()
assert first_abstract(x, 2).numpy().tolist() == [2.0, 4.0]
assert second_abstract(x, 3).numpy().tolist() == [3.0, 6.0]

first_frozen = Frozen()
second_frozen = Frozen()
assert first_frozen.scale(x, 2).numpy().tolist() == [2.0, 4.0]
assert second_frozen.scale(x, 3).numpy().tolist() == [3.0, 6.0]

first_equal = Equal()
second_equal = Equal()
assert first_equal.scale(x, 2).numpy().tolist() == [2.0, 4.0]
assert second_equal.scale(x, 3).numpy().tolist() == [3.0, 6.0]

first_pair = Pair(1, 2)
second_pair = Pair(1, 2)
assert first_pair.scale(x, 2).numpy().tolist() == [2.0, 4.0]
assert second_pair.scale(x, 3).numpy().tolist() == [3.0, 6.0]
