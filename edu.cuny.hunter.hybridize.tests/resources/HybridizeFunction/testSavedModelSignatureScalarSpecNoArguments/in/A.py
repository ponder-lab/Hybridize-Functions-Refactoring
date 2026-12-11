# A hybrid method passed to tf.saved_model.save as `signatures` that takes no arguments but its receiver (issue 1352). It has no
# parameter to specify, so no input signature is inferred, and it is kept hybrid. Its bare decorator gives TensorFlow no signature to
# build, so the save raises a ValueError, as it does for a method with parameters.
import tempfile

import tensorflow as tf


class ConstantModule(tf.Module):
    @tf.function()
    def serve(self):
        return tf.constant(1)


def _save(save_dir):
    module = ConstantModule()
    assert module.serve() == 1

    try:
        tf.saved_model.save(module, save_dir, signatures=module.serve)
    except ValueError:
        # Only without an input signature.
        pass


if __name__ == "__main__":
    _save(tempfile.mkdtemp())
