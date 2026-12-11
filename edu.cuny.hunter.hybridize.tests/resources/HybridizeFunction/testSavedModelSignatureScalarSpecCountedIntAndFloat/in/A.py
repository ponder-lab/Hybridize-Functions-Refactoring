# A hybrid method passed to tf.saved_model.save as `signatures`, called with the length of a list a loop grows at one call, a Python int
# whose value the analysis doesn't know, and with a float at another (issue 1352). The int converts to int32 or to int64 and the float to
# float32, so no one specification admits both, and the method is kept hybrid. The float's dtype isn't lost beside the int.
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
    assert module.increment(1.5) == 2.5

    try:
        tf.saved_model.save(module, save_dir, signatures=module.increment)
    except ValueError:
        # Only without an input signature.
        pass


if __name__ == "__main__":
    _save(tempfile.mkdtemp())
