# A hybrid method passed to tf.saved_model.save as `signatures`, whose callers pass only a Python float, which TensorFlow converts to
# float32 (issue 1352). Its inferred input signature specifies the parameter as a float32 scalar.
import tempfile

import tensorflow as tf


class ScaleModule(tf.Module):
    @tf.function()
    def scale(self, x):
        return x * 2.0


def _save(save_dir):
    module = ScaleModule()
    assert module.scale(1.5) == 3.0

    try:
        tf.saved_model.save(module, save_dir, signatures=module.scale)
    except ValueError:
        # Only without an input signature.
        pass


if __name__ == "__main__":
    _save(tempfile.mkdtemp())
