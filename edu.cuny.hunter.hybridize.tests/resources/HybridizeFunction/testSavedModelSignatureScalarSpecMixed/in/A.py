# A hybrid method passed to tf.saved_model.save as `signatures`, called with a Python int at one call and a bool at another, which
# TensorFlow converts to int32 and to bool (issue 1352). No one specification admits both, so no input signature is inferred, and the
# method is kept hybrid.
import tempfile

import tensorflow as tf


class IdentityModule(tf.Module):
    @tf.function()
    def identity(self, x):
        return tf.identity(x)


def _save(save_dir):
    module = IdentityModule()
    assert module.identity(1) == 1
    assert module.identity(True)

    try:
        tf.saved_model.save(module, save_dir, signatures=module.identity)
    except ValueError:
        # Only without an input signature.
        pass


if __name__ == "__main__":
    _save(tempfile.mkdtemp())
