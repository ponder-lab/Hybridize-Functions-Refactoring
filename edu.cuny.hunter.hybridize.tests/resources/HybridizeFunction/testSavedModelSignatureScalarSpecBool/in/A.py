# A hybrid method passed to tf.saved_model.save as `signatures`, whose callers pass only a Python bool, which TensorFlow converts to
# bool (issue 1352). Its inferred input signature specifies the parameter as a bool scalar.
import tempfile

import tensorflow as tf


class NegateModule(tf.Module):
    @tf.function()
    def negate(self, flag):
        return tf.logical_not(flag)


def _save(save_dir):
    module = NegateModule()
    assert not module.negate(True)

    try:
        tf.saved_model.save(module, save_dir, signatures=module.negate)
    except ValueError:
        # Only without an input signature.
        pass


if __name__ == "__main__":
    _save(tempfile.mkdtemp())
