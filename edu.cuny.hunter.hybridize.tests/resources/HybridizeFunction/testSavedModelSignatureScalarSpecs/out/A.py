# A hybrid function passed to tf.saved_model.save as `signatures` is a candidate for an inferred input signature even though its
# callers pass only Python integers (issue 1352). `CustomModule` reduces tensorflow/tfjs's
# `_create_saved_model_v2_with_control_flow_v2` with its input signature, `[tf.TensorSpec([], tf.int32)] * 3`, removed. Each
# parameter receives Python ints that TensorFlow converts to int32, so the inferred signature specifies each as an int32 scalar, which
# is the developer's. With the bare decorator, TensorFlow has no signature to build, and the save raises a ValueError; with the
# inferred one, the save exports.
import tempfile

import tensorflow as tf


class CustomModule(tf.Module):
    @tf.function(input_signature=[tf.TensorSpec(shape=(), dtype=tf.int32), tf.TensorSpec(shape=(), dtype=tf.int32), tf.TensorSpec(shape=(), dtype=tf.int32)])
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


def _create_saved_model_v2_with_control_flow_v2(save_dir):
    module = CustomModule()
    assert module.control_flow(1, 2, 10) == 21

    try:
        tf.saved_model.save(module, save_dir, signatures=module.control_flow)
    except ValueError:
        # Only without an input signature.
        pass


if __name__ == "__main__":
    _create_saved_model_v2_with_control_flow_v2(tempfile.mkdtemp())
