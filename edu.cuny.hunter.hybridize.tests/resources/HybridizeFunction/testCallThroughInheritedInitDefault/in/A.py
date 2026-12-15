import tensorflow as tf


class DefaultAugmentation:

    @tf.function
    def augment(self, signal):
        return signal * 2


class PassedAugmentation:

    @tf.function
    def augment(self, signal):
        return signal * 2


class Base:

    def __init__(self, stage=None, augmentations=DefaultAugmentation()):
        self.stage = stage
        self.augmentations = augmentations


class Dataset(Base):
    pass


def preprocess(dataset, signal):
    return dataset.augmentations.augment(signal)


signal = tf.constant([1.0, 2.0])

assert preprocess(Dataset(), signal).numpy().tolist() == [2.0, 4.0]
assert preprocess(
    Dataset(augmentations=PassedAugmentation()), signal
).numpy().tolist() == [2.0, 4.0]
