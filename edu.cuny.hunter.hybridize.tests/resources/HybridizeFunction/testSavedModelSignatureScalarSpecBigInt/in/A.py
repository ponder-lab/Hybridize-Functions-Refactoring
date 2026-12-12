# A hybrid method passed to tf.saved_model.save as `signatures`, whose callers pass only a Python int too large for int32, 2**31, which
# TensorFlow converts to int64 (issue 1352). Its inferred input signature specifies the parameter as an int64 scalar.
import tempfile

import tensorflow as tf


class IncrementModule(tf.Module):
    @tf.function()
    def increment(self, x):
        return x + 1


def _save(save_dir):
    module = IncrementModule()
    assert module.increment(2147483648) == 2147483649

    try:
        tf.saved_model.save(module, save_dir, signatures=module.increment)
    except ValueError:
        # Only without an input signature.
        pass


if __name__ == "__main__":
    _save(tempfile.mkdtemp())
