import tensorflow as tf


class SpreadAugmentation:

    @tf.function
    def augment(self, signal):
        return signal * 2


class PassedAugmentation:

    @tf.function
    def augment(self, signal):
        return signal * 2


class Config:

    def __init__(self, augmentations):
        self.augmentations = augmentations


def preprocess(augmentations=None, signal=None):
    return augmentations.augment(signal)


signal = tf.constant([1.0, 2.0])

assert preprocess(
    **vars(Config(SpreadAugmentation())), signal=signal
).numpy().tolist() == [2.0, 4.0]
assert preprocess(
    augmentations=PassedAugmentation(), signal=signal
).numpy().tolist() == [2.0, 4.0]
