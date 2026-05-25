"""Shadow-Labyrinth dataset — invisible anchor bracket sequences.

  Role: Generates sequences where anchor tokens appear once then never repeat,
  testing whether pos_state can bookmark locations for later structural
  reference when the token identity is absent.
"""

import random
import numpy as np

TOK_PUSH  = 0   # '[' — some are secretly anchors
TOK_POP   = 1   # ']'
TOK_QUERY = 2   # '?'
TOK_D0    = 3   # answer digit '0'
TOK_D9    = 12  # answer digit '9'
TOK_PAD   = 13
VOCAB_SIZE = 14

TOKEN_NAMES = {
    0: '[', 1: ']', 2: '?',
    3: '0', 4: '1', 5: '2', 6: '3', 7: '4',
    8: '5', 9: '6', 10: '7', 11: '8', 12: '9',
    13: '_',
}


class ShadowLabyrinthGenerator:
    """Generates bracket sequences with INVISIBLE anchors.

    Anchors are secretly assigned to certain '[' tokens.
    The token stream looks identical for anchor vs non-anchor '['.
    Content-based attention gets ZERO signal about which '[' is an anchor.
    """

    def __init__(self, seed=42):
        self.rng = random.Random(seed)

    def generate(self, max_depth=5, target_len=64, noise_fraction=0.0,
                 anchor_prob=0.25, num_queries=None):
        depth = 0
        anchor_depth = None
        tokens = []
        query_positions = []
        query_answers = []       # store correct answer for each ?

        if num_queries is None:
            num_queries = max(3, target_len // 20)

        query_slots = sorted(self.rng.sample(
            range(target_len // 4, target_len - 10),
            min(num_queries, (target_len - 10) - target_len // 4)
        ))

        while len(tokens) < target_len - 5:
            if query_slots and len(tokens) >= query_slots[0] and depth > 0:
                query_slots.pop(0)
                tokens.append(TOK_QUERY)
                ans = min(anchor_depth if anchor_depth is not None else 0, 9)
                tokens.append(TOK_D0 + ans)
                query_positions.append(len(tokens) - 2)
                query_answers.append(ans)
                continue

            if depth <= 0:
                tokens.append(TOK_PUSH)
                depth += 1
                if self.rng.random() < anchor_prob:
                    anchor_depth = depth
            elif depth >= max_depth:
                tokens.append(TOK_POP); depth -= 1
            else:
                r = self.rng.random()
                if r < 0.30:
                    tokens.append(TOK_PUSH)
                    depth += 1
                    if self.rng.random() < anchor_prob:
                        anchor_depth = depth
                elif r < 0.50:
                    tokens.append(TOK_POP); depth -= 1
                elif r < 0.50 + noise_fraction:
                    if len(tokens) + 2 < target_len - 5:
                        tokens.append(TOK_PUSH)
                        tokens.append(TOK_POP)

        for slot in query_slots:
            if slot < len(tokens) and depth > 0:
                tokens.insert(slot, TOK_QUERY)
                ans = min(anchor_depth if anchor_depth is not None else 0, 9)
                tokens.insert(slot + 1, TOK_D0 + ans)
                query_positions.append(slot)
                query_answers.append(ans)

        tokens.append(TOK_QUERY)
        ans = min(anchor_depth if anchor_depth is not None else 0, 9)
        tokens.append(TOK_D0 + ans)
        query_positions.append(len(tokens) - 2)
        query_answers.append(ans)

        for _ in range(depth):
            tokens.append(TOK_POP)

        is_query = [False] * len(tokens)
        for qp in query_positions:
            if qp < len(is_query):
                is_query[qp] = True

        return tokens, is_query, query_answers

    def generate_batch(self, n, max_depth=5, target_len=64, noise_fraction=0.0):
        return [self.generate(max_depth, target_len, noise_fraction) for _ in range(n)]


def create_sl_dataset(config, split="train", max_depth=5, noise_fraction=0.0):
    if split == "train":
        n, seed = config.num_train_samples, config.seed
    else:
        n, seed = config.num_val_samples, config.seed + 999

    gen = ShadowLabyrinthGenerator(seed=seed)
    samples = gen.generate_batch(n, max_depth=max_depth,
                                  target_len=config.max_seq_len - 2,
                                  noise_fraction=noise_fraction)

    N = len(samples)
    max_len = config.max_seq_len
    tokens_arr = np.full((N, max_len), TOK_PAD, dtype=np.int32)
    query_arr = np.zeros((N, max_len), dtype=bool)
    mask_arr = np.zeros((N, max_len), dtype=np.float32)

    for i, (tok, is_q, _) in enumerate(samples):
        L = min(len(tok), max_len)
        tokens_arr[i, :L] = tok[:L]
        query_arr[i, :L] = np.array(is_q[:L], dtype=bool)
        mask_arr[i, :L] = 1.0

    # Return per-sequence query count for logging
    answers = np.array([len(a) for _, _, a in samples], dtype=np.int32)
    return tokens_arr, query_arr, answers, mask_arr


def decode_sl(tokens):
    return ''.join(TOKEN_NAMES.get(int(t), '?') for t in tokens if int(t) != TOK_PAD)


def make_sl_dataloader(tokens, is_query, mask, batch_size, rng, shuffle=True):
    import jax
    n = tokens.shape[0]
    indices = np.arange(n)
    if shuffle:
        indices = np.array(jax.random.permutation(rng, indices))
    for start in range(0, n, batch_size):
        idx = indices[start:start + batch_size]
        yield tokens[idx], is_query[idx], mask[idx]


def count_queries(is_query, mask):
    return int((is_query & (mask > 0)).sum())


def compute_sl_accuracy(logits, tokens, is_query, mask):
    predictions = np.argmax(logits, axis=-1)
    total, correct = 0, 0
    B, T = is_query.shape
    for b in range(B):
        for t in range(T - 1):
            if is_query[b, t] and mask[b, t + 1] > 0:
                total += 1
                if predictions[b, t] == tokens[b, t + 1]:
                    correct += 1
    return correct / max(total, 1)
