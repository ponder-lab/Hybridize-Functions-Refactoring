# The control for issue 1352: the same hybrid method as in testSavedModelSignature, called only with Python integers, is passed to no
# `signatures` argument, so P2 converts it to eager. The program saves another module, with no signatures, which exports nothing of
# `CustomModule`.
import tempfile

import tensorflow as tf


class CustomModule(tf.Module):
    @tf.function()
    def control_flow(self, x, y, z):
        i = 0
        while i < z:
            i += 1
            j = 0
            while j < y:
                j += 1
                if z > 0:
                    x += 1
                else:
                    x += 2
        return x


class OtherModule(tf.Module):
    pass


def _run_control_flow(save_dir):
    module = CustomModule()
    assert module.control_flow(1, 2, 10) == 21
    tf.saved_model.save(OtherModule(), save_dir)


if __name__ == "__main__":
    _run_control_flow(tempfile.mkdtemp())
