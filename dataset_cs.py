"""Context-Switch dataset — multi-thread interleaved bracket sequences.

  Role: Generates synthetic data where multiple "threads" (bracket stacks)
  are interleaved, testing whether a model can track independent structural
  contexts without thread-ID labels.
"""

import random
from typing import List, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from dataset import CodeGenerator, _ascii_tokenize, _pad_sequences

INDENT_SPACES = 4


class ContextSwitchGenerator:
    """Generate interleaved multi-thread synthetic code."""

    def __init__(self, base_seed: int = 42, num_threads: int = 4,
                 switch_prob: float = 0.25, min_stay: int = 2, max_stay: int = 8):
        self.num_threads = num_threads
        self.switch_prob = switch_prob
        self.min_stay = min_stay
        self.max_stay = max_stay
        self.rng = random.Random(base_seed)

    def generate_one(self, max_nest: int = 2) -> Tuple[str, List[int], List[int]]:
        """Generate a single context-switched sequence.

        Returns:
            code:    interleaved ASCII string (strip_formatting mode, ; as separator)
            depths:  per-character gold depth values (NOT used for training loss)
            ctx_ids: per-character context/thread ID (for evaluation only)
        """
        threads = []
        # Force ALL threads to use the SAME function name.
        # This eliminates the token-content shortcut — model MUST use position
        # to know which thread it's in, because 'def f(x):' appears in ALL threads.
        shared_fn_name = None
        for t in range(self.num_threads):
            if shared_fn_name is None:
                # Gather candidates from a temporary generator
                tmp = CodeGenerator(seed=self.rng.randint(0, 2**31 - 1), strip_formatting=True)
                shared_fn_name = tmp._random_name()
            gen = CodeGenerator(
                seed=self.rng.randint(0, 2**31 - 1),
                strip_formatting=True,
                forced_fn_name=shared_fn_name,
            )
            code, depths = gen.generate(max_nest)
            # Cap per-thread length to keep total sequence bounded
            max_thread_len = 60
            if len(code) > max_thread_len:
                code = code[:max_thread_len]
                depths = depths[:max_thread_len]
            threads.append({"code": code, "depths": depths, "ptr": 0, "len": len(code)})

        flat_tokens = []
        flat_depths = []
        flat_ctx = []
        active = self.rng.randrange(self.num_threads)

        while True:
            living = [t for t in range(self.num_threads) if threads[t]["ptr"] < threads[t]["len"]]
            if not living:
                break

            if active not in living:
                active = self.rng.choice(living)

            stay = self.rng.randint(self.min_stay, self.max_stay + 1)
            for _ in range(stay):
                if threads[active]["ptr"] >= threads[active]["len"]:
                    break
                tid = threads[active]
                ch = tid["code"][tid["ptr"]]
                d = tid["depths"][tid["ptr"]]
                flat_tokens.append(ch)
                flat_depths.append(d)
                flat_ctx.append(active)
                tid["ptr"] += 1

            if self.rng.random() < self.switch_prob:
                candidates = [t for t in living if t != active]
                if candidates:
                    active = self.rng.choice(candidates)

        code = "".join(flat_tokens)
        return code, flat_depths, flat_ctx

    def generate_batch(self, n: int, max_nest: int = 3) -> List[Tuple[str, List[int], List[int]]]:
        return [self.generate_one(max_nest) for _ in range(n)]


def create_context_switch_dataset(
    config,
    split: str = "train",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create a context-switch synthetic dataset.

    Returns:
        tokens:   (num_samples, max_seq_len) int32
        depths:   (num_samples, max_seq_len) int32  (gold depth, eval only)
        ctx_ids:  (num_samples, max_seq_len) int32  (context/thread ID, eval only)
        mask:     (num_samples, max_seq_len) float32
    """
    if split == "train":
        n = config.num_train_samples
        base_seed = config.seed
    else:
        n = config.num_val_samples
        base_seed = config.seed + 999

    gen = ContextSwitchGenerator(
        base_seed=base_seed,
        num_threads=config.num_threads,
        switch_prob=config.switch_prob,
    )
    samples = gen.generate_batch(n, max_nest=3)

    tokens_list = []
    depths_list = []
    ctx_list = []
    for code, depths, ctx_ids in samples:
        t = _ascii_tokenize(code)
        d = np.array(depths, dtype=np.int32)
        c = np.array(ctx_ids, dtype=np.int32)
        tokens_list.append(t)
        depths_list.append(d)
        ctx_list.append(c)

    tokens, depths, mask = _pad_sequences(
        tokens_list, depths_list, config.max_seq_len
    )
    ctx_ids_padded, _, _ = _pad_sequences(
        ctx_list, depths_list, config.max_seq_len
    )
    return tokens, depths, ctx_ids_padded, mask


def make_cs_dataloader(
    tokens: np.ndarray,
    depths: np.ndarray,
    ctx_ids: np.ndarray,
    mask: np.ndarray,
    batch_size: int,
    rng: jax.Array,
    shuffle: bool = True,
):
    n = tokens.shape[0]
    indices = np.arange(n)
    if shuffle:
        indices = jax.random.permutation(rng, indices)

    for start in range(0, n, batch_size):
        batch_idx = indices[start : start + batch_size]
        yield tokens[batch_idx], depths[batch_idx], ctx_ids[batch_idx], mask[batch_idx]
