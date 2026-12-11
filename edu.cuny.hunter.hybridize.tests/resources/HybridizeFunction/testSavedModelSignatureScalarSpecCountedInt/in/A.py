# A hybrid method passed to tf.saved_model.save as `signatures`, called with the length of a list a loop grows, a Python int whose
# value the analysis doesn't know, which TensorFlow converts to int32 or to int64 by its value (issue 1352). So no input signature is
# inferred, and the method is kept hybrid.
import tempfile

import tensorflow as tf


class IncrementModule(tf.Module):
    @tf.function()
    def increment(self, x):
        return x + 1


def _save(save_dir):
    module = IncrementModule()
    xs = []

    for c in "abc":
        xs.append(c)

    assert module.increment(len(xs)) == 4

    try:
        tf.saved_model.save(module, save_dir, signatures=module.increment)
    except ValueError:
        # Only without an input signature.
        pass


if __name__ == "__main__":
    _save(tempfile.mkdtemp())
