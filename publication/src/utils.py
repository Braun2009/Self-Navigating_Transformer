"""Shared utilities — TrainState wrapper and learning rate schedule.

  Role: Provider of train_state.TrainState (extends Flax's with an RNG field)
  and cosine warmup-decay LR schedule used by all training scripts.
"""
import jax
import jax.numpy as jnp
import optax
from flax.training import train_state


class TrainState(train_state.TrainState):
    rng: jax.Array


def make_lr_schedule(config):
    """Cosine warmup + cosine decay to 1e-5."""
    warmup = config.warmup_steps
    total = config.num_epochs * (config.num_train_samples // config.batch_size)

    def schedule(step):
        jstep = jnp.array(step, dtype=jnp.float32)
        w = jnp.minimum(jstep / warmup, 1.0)
        p = (jstep - warmup) / jnp.maximum(total - warmup, 1.0)
        decay = 0.5 * (1.0 + jnp.cos(jnp.pi * jnp.minimum(p, 1.0)))
        return config.learning_rate * w * (decay * 0.99 + 0.01)
    return schedule
