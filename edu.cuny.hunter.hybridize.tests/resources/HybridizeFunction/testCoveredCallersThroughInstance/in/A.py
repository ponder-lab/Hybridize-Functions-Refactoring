import tensorflow as tf

# Issue 1092: `outer` is the only caller of both `plain` and `Masker.trim_this`. The method
# is reached through the instance-method trampoline the engine interposes to bind its
# receiver, so both are covered by `outer`'s graph and both fail HAS_COVERED_CALLERS.
# `Uncovered.trim_this` is also called from module level, an uncovered path, so it isn't.


def plain(x):
    return tf.reduce_sum(x)


class Masker:
    def trim_this(self, x):
        return tf.reduce_sum(x)


class Uncovered:
    def trim_this(self, x):
        return tf.reduce_sum(x)


@tf.function
def outer(x):
    return plain(x) + Masker().trim_this(x) + Uncovered().trim_this(x)


print(outer(tf.ones((2, 2))))
print(Uncovered().trim_this(tf.ones((2, 2))))
