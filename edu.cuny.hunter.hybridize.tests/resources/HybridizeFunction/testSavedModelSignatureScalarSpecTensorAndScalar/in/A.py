# A hybrid method passed to tf.saved_model.save as `signatures`, called with a tensor at one call and Python ints at others (issue
# 1352). Its parameter mixes tensors and Python scalars, so no scalar specification is derived for it, and the method is kept hybrid.
import tempfile

import tensorflow as tf


class IncrementModule(tf.Module):
    @tf.function()
    def increment(self, x):
        return x + 1


def _save(save_dir):
    module = IncrementModule()
    assert module.increment(tf.constant(1)) == 2
    assert module.increment(2) == 3
    assert module.increment(3) == 4

    try:
        tf.saved_model.save(module, save_dir, signatures=module.increment)
    except ValueError:
        # Only without an input signature.
        pass


if __name__ == "__main__":
    _save(tempfile.mkdtemp())
