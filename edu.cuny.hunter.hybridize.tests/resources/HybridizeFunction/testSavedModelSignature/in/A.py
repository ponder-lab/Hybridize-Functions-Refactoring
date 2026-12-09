# A hybrid function passed to tf.saved_model.save as `signatures` is exported as a serving signature, which TensorFlow builds only from
# a tf.function, so it is not de-hybridized (issue 1352). Each method below is called only with Python integers, so it has no tensor
# parameter, and P2 would otherwise convert it to eager.
#
# `CustomModule` reduces tensorflow/tfjs's `_create_saved_model_v2_with_control_flow_v2` with its input signature removed. Its bare
# decorator gives TensorFlow no signature to build, so the save raises a ValueError; converting the method to eager raises the same
# ValueError, since a bound method is no tf.function either, and would leave nothing for an input signature to repair.
# `ConcreteModule` passes the concrete function a TensorSpec traces, which exports, and which eagerly raises an AttributeError, since a
# plain method has no `get_concrete_function`.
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


class ConcreteModule(tf.Module):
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


def _create_saved_model_v2_with_control_flow_v2(save_dir):
    module = CustomModule()
    assert module.control_flow(1, 2, 10) == 21

    try:
        tf.saved_model.save(module, save_dir, signatures=module.control_flow)
        raise AssertionError(
            "A tf.function with no input signature can't be a signature."
        )
    except ValueError:
        pass


def _create_saved_model_v2_with_concrete_signature(save_dir):
    module = ConcreteModule()
    assert module.control_flow(1, 2, 10) == 21

    spec = tf.TensorSpec([], tf.int32)
    tf.saved_model.save(
        module,
        save_dir,
        signatures=module.control_flow.get_concrete_function(spec, spec, spec),
    )


if __name__ == "__main__":
    _create_saved_model_v2_with_control_flow_v2(tempfile.mkdtemp())
    _create_saved_model_v2_with_concrete_signature(tempfile.mkdtemp())
