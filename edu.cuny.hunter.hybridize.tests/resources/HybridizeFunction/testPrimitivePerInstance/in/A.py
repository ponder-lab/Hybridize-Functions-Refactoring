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


def _same_class(self, other):
    return type(other) is type(self)


def _constant_hash(self):
    return 0


class Assigned:
    __eq__ = _same_class
    __hash__ = _constant_hash

    def scale(self, x, rate):
        return x * rate


class Static:
    @staticmethod
    def scale(self, x, rate):
        return x * rate


class Klass:
    @classmethod
    def scale(self, x, rate):
        return x * rate


class Outer:
    class Inner:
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

first_assigned = Assigned()
second_assigned = Assigned()
assert first_assigned.scale(x, 2).numpy().tolist() == [2.0, 4.0]
assert second_assigned.scale(x, 3).numpy().tolist() == [3.0, 6.0]

first_static = Static()
second_static = Static()
assert Static.scale(first_static, x, 2).numpy().tolist() == [2.0, 4.0]
assert Static.scale(second_static, x, 3).numpy().tolist() == [3.0, 6.0]

first_klass = Klass()
second_klass = Klass()
assert first_klass.scale(x, 2).numpy().tolist() == [2.0, 4.0]
assert second_klass.scale(x, 3).numpy().tolist() == [3.0, 6.0]

first_inner = Outer.Inner()
second_inner = Outer.Inner()
assert first_inner.scale(x, 2).numpy().tolist() == [2.0, 4.0]
assert second_inner.scale(x, 3).numpy().tolist() == [3.0, 6.0]
