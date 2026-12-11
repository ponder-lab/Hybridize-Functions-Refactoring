# A hybrid method passed to tf.saved_model.save as `signatures`, called with a Python string, which is not a Python int, float or bool
# (issue 1352). So no scalar specification is derived for it, no input signature is inferred, and the method is kept hybrid.
import tempfile

import tensorflow as tf


class LengthModule(tf.Module):
    @tf.function()
    def length(self, text):
        return tf.strings.length(text)


def _save(save_dir):
    module = LengthModule()
    assert module.length("abc") == 3

    try:
        tf.saved_model.save(module, save_dir, signatures=module.length)
    except ValueError:
        # Only without an input signature.
        pass


if __name__ == "__main__":
    _save(tempfile.mkdtemp())
