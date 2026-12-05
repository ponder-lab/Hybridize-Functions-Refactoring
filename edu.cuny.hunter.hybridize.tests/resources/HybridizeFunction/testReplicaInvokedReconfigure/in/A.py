# An already-hybrid function reached through tf.distribute.Strategy.run raises on arity under any
# input_signature in its decorator, since that path calls a clone of the function, decorator
# arguments included, with its arguments and keyword arguments as two values. Adding the inferred
# signature is the only change reconfiguring it would make, so it is declined (issue 928). A method
# that is not yet hybrid, passed bound, is converted with its signature withheld.
import tensorflow as tf

strategy = tf.distribute.MirroredStrategy(["/cpu:0"])


class Trainer:
    def __init__(self):
        self.strategy = strategy

    @tf.function(experimental_relax_shapes=True)
    def eval_step(self, batch):
        x, y = batch
        return tf.reduce_sum(x) + tf.reduce_sum(y)

    def train_step(self, batch):
        x, y = batch
        return tf.reduce_sum(x) + tf.reduce_sum(y)

    def evaluate(self, batch):
        return self.strategy.run(self.eval_step, args=(batch,))

    def train(self, batch):
        return self.strategy.run(self.train_step, args=(batch,))


@tf.function(experimental_relax_shapes=True)
def step(batch):
    x, y = batch
    return tf.reduce_sum(x) + tf.reduce_sum(y)


@tf.function(experimental_relax_shapes=True)
def direct_step(batch):
    x, y = batch
    return tf.reduce_sum(x) + tf.reduce_sum(y)


batch = (tf.zeros((8, 4)), tf.zeros((8, 2)))
trainer = Trainer()
trainer.evaluate(batch)
trainer.train(batch)
strategy.run(step, args=(batch,))
direct_step(batch)
