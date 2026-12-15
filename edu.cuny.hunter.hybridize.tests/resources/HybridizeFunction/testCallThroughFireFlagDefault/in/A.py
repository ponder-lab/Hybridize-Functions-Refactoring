import fire
import tensorflow as tf


@tf.function
def records(signal):
    return signal * 2


@tf.function
def slices(signal):
    return signal * 2


def main(tfrecords=False):
    signal = tf.constant([1.0, 2.0])
    return (records(signal) if tfrecords else slices(signal)).numpy().tolist()


if __name__ == "__main__":
    fire.Fire(main)
