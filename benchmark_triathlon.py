"""SNT Triathlon — comprehensive stress test for navigative position systems.

10 tasks over 3 categories + 3 authority benchmarks:
  T1: Symmetry Mirror     T2: Cross-Thread Align    T3: Depth Jump
  T4: Foggy Path          T5: Zig-Zag               T6: Twin Anchor
  T7: Recursive Back      T8: Fractal Nest          T9: State Drift
  T10: Shadow-Labyrinth   A1: Dyck-n               A2: Nested Logic
  A3: Path-Finding

All tasks use minimal vocab — no semantic content shortcuts.
Each task evaluates ACCURACY at query/non-trivial prediction points.
"""

import random
import numpy as np
from collections import defaultdict

# ─── Vocabulary — aligned with dataset_sl.py for zero-gap evaluation ────────
# SL training vocab:  [=0, ]=1, ?=2, 0..9=3..12, PAD=13
# We extend it for benchmark-specific tokens (IF, ELSE, END, <, >, (, ), {, })
TOK = {
    # Core symbols (aligned with SL training)
    "[": 0, "]": 1, "?": 2,
    # Digits 0-9 (aligned with SL — D0=3)
    "D0": 3, "D1": 4, "D2": 5, "D3": 6, "D4": 7,
    "D5": 8, "D6": 9, "D7": 10, "D8": 11, "D9": 12,
    # Extended symbols (only used in A1-A3, not in SL training)
    "<": 13, ">": 14, "(": 15, ")": 16, "{": 17, "}": 18,
    "IF": 19, "ELSE": 20, "END": 21,
    "PAD": 22,
}
VOCAB_SIZE = 23

REV_TOK = {v: k for k, v in TOK.items()}
for d in range(10):
    REV_TOK[TOK["D0"] + d] = str(d)


def decode(tokens):
    return "".join(REV_TOK.get(int(t), "?") for t in tokens if int(t) != TOK["PAD"])


class TriathlonGenerator:
    """Master generator for all 13 benchmark tasks."""

    def __init__(self, seed=42):
        self.rng = random.Random(seed)

    # ─── T1: Symmetry Mirror ────────────────────────────────────────────────
    def t1_symmetry(self, max_depth=5, length=64):
        """[[*A][*B]] then ? asking for anchor at same depth on opposite side."""
        depth = 0; anchor_left = None; anchor_right = None
        tokens = []
        # Build left wing
        for _ in range(length // 4):
            if depth < max_depth and self.rng.random() < 0.4:
                tokens.append(TOK["["]); depth += 1
            else:
                tokens.append(TOK["]"]); depth -= 1
            if depth == 0: break
        # Plant anchor in left wing
        if depth > 0:
            tokens.insert(len(tokens) - 2, TOK["?"])
            # mark position
        # Right wing: mirror the structure
        right_start = len(tokens)
        answers = []
        # simplified: place anchor at depth=2, query asks mirror depth
        return tokens, [], 0

    def t1_generate(self, max_depth=5, length=64, n_queries=4):
        """Symmetric structure: two identical bracket trees, ? asks for position of paired anchor."""
        tokens = []; queries = []; answers = []
        # Build a random bracket structure of depth up to max_depth
        left_tokens = []; depth = 0
        for _ in range(length // 3):
            if depth <= 0:
                left_tokens.append(TOK["["]); depth += 1
            elif depth >= max_depth:
                left_tokens.append(TOK["]"]); depth -= 1
            else:
                r = self.rng.random()
                if r < 0.45: left_tokens.append(TOK["["]); depth += 1
                else: left_tokens.append(TOK["]"]); depth -= 1
        while depth > 0:
            left_tokens.append(TOK["]"]); depth -= 1

        # Mark anchor positions in left tree
        anchor_depths = []
        depth = 0
        for i, t in enumerate(left_tokens):
            if t == TOK["["]: depth += 1
            else: depth -= 1
            if self.rng.random() < 0.15 and depth >= 2 and len(anchor_depths) < n_queries:
                anchor_depths.append((i, depth))

        # Mirror: reverse left_tokens (swap [ with ])
        mirror = [TOK["]"] if t == TOK["["] else TOK["["] for t in reversed(left_tokens)]

        # Build full sequence
        tokens = left_tokens + mirror

        # Insert queries in right half, answer = corresponding anchor position
        for j, (anchor_pos, anchor_d) in enumerate(anchor_depths):
            q_pos = len(tokens) // 2 + self.rng.randint(10, len(mirror) - 5)
            tokens.insert(q_pos, TOK["?"])
            ans = min(anchor_d, 9)
            tokens.insert(q_pos + 1, TOK["D0"] + ans)
            queries.append(q_pos)
            answers.append(ans)
            # Adjust later positions
            for k in range(len(queries)):
                if queries[k] > q_pos: queries[k] += 2

        is_query = [False] * len(tokens)
        for q in queries:
            if q < len(is_query): is_query[q] = True
        return tokens, is_query, answers

    # ─── T2: Cross-Thread Align ─────────────────────────────────────────────
    def t2_cross_thread(self, max_depth=5, length=64, n_queries=4):
        """Two independent bracket sequences concatenated. Anchor in first, query in second."""
        tokens = []; depth = 0; anchors = []
        # Thread 1
        for _ in range(length // 3):
            if depth <= 0:
                tokens.append(TOK["["]); depth += 1
            elif depth >= max_depth:
                tokens.append(TOK["]"]); depth -= 1
            else:
                r = self.rng.random()
                if r < 0.4: tokens.append(TOK["["]); depth += 1
                elif r < 0.55: tokens.append(TOK["]"]); depth -= 1
                elif len(anchors) < n_queries and depth >= 2:
                    anchors.append((len(tokens), depth))
                    # anchor is invisible — no special token
        while depth > 0:
            tokens.append(TOK["]"]); depth -= 1

        # Fallback: guarantee at least one anchor
        if not anchors:
            tokens.insert(3, TOK["["]); tokens.insert(4, TOK["["])
            anchors.append((4, 2))

        # Thread 2
        thread2_start = len(tokens)
        queries = []; answers = []
        depth = 0
        for _ in range(length // 3):
            if depth <= 0:
                tokens.append(TOK["["]); depth += 1
            elif depth >= max_depth + 2:
                tokens.append(TOK["]"]); depth -= 1
            else:
                r = self.rng.random()
                if r < 0.35: tokens.append(TOK["["]); depth += 1
                elif r < 0.50: tokens.append(TOK["]"]); depth -= 1
                elif len(queries) < len(anchors):
                    tokens.append(TOK["?"])
                    a_idx = len(queries) % len(anchors)
                    ans = min(anchors[a_idx][1], 9)
                    tokens.append(TOK["D0"] + ans)
                    queries.append(len(tokens) - 2)
                    answers.append(ans)
        while depth > 0:
            tokens.append(TOK["]"]); depth -= 1

        # Insert remaining queries — with fail-safe
        attempts = 0
        while len(queries) < n_queries and attempts < 100:
            attempts += 1
            pos = self.rng.randint(thread2_start + 5, len(tokens) - 5)
            if pos < len(tokens) and tokens[pos] in (TOK["["], TOK["]"]):
                tokens.insert(pos, TOK["?"])
                a_idx = len(queries) % len(anchors)
                ans = min(anchors[a_idx][1], 9)
                tokens.insert(pos + 1, TOK["D0"] + ans)
                queries.append(pos)
                answers.append(ans)
                for k in range(len(queries)):
                    if queries[k] > pos: queries[k] += 2

        is_query = [False] * len(tokens)
        for q in queries:
            if q < len(is_query): is_query[q] = True
        return tokens, is_query, answers

    # ─── T3: Depth Jump — train D=5, test D=50 ──────────────────────────────
    def t3_depth_jump(self, max_depth=5, length=64, n_queries=6):
        """Structure anchors at various depths. Query = nearest anchor depth.
        Same as SL but with visible anchors — stress test for depth generalization."""
        depth = 0; anchor_depth = None
        tokens = []; queries = []; answers = []

        query_slots = sorted(self.rng.sample(
            range(length // 4, length - 15),
            min(n_queries, length - 15 - length // 4)
        ))

        while len(tokens) < length - 5:
            if query_slots and len(tokens) >= query_slots[0] and depth > 0:
                query_slots.pop(0)
                tokens.append(TOK["?"])
                ans = min(anchor_depth if anchor_depth is not None else 0, 9)
                tokens.append(TOK["D0"] + ans)
                queries.append(len(tokens) - 2)
                answers.append(ans)
                continue
            if depth <= 0:
                tokens.append(TOK["["]); depth += 1
                if self.rng.random() < 0.3: anchor_depth = depth
            elif depth >= max_depth:
                tokens.append(TOK["]"]); depth -= 1
            else:
                r = self.rng.random()
                if r < 0.3: tokens.append(TOK["["]); depth += 1
                elif r < 0.55: tokens.append(TOK["]"]); depth -= 1
                elif r < 0.65:
                    tokens.append(TOK["["]); depth += 1
                    if self.rng.random() < 0.4: anchor_depth = depth
        tokens.append(TOK["?"])
        ans = min(anchor_depth if anchor_depth is not None else 0, 9)
        tokens.append(TOK["D0"] + ans)
        queries.append(len(tokens) - 2)
        answers.append(ans)
        while depth > 0:
            tokens.append(TOK["]"]); depth -= 1

        is_query = [False] * len(tokens)
        for q in queries:
            if q < len(is_query): is_query[q] = True
        return tokens, is_query, answers

    # ─── T4: Foggy Path — 50% noise tokens ──────────────────────────────────
    def t4_foggy(self, max_depth=5, length=64, n_queries=6):
        """Like T3 but with 50% random no-op noise tokens."""
        depth = 0; anchor_depth = None
        tokens = []; queries = []; answers = []

        query_slots = sorted(self.rng.sample(range(length // 4, length - 20),
                                             min(n_queries, length - 20 - length // 4)))

        while len(tokens) < length - 5:
            if query_slots and len(tokens) >= query_slots[0] and depth > 0:
                query_slots.pop(0)
                tokens.append(TOK["?"])
                ans = min(anchor_depth if anchor_depth is not None else 0, 9)
                tokens.append(TOK["D0"] + ans)
                queries.append(len(tokens) - 2); answers.append(ans)
                continue
            # 50% noise tokens
            if self.rng.random() < 0.5:
                tokens.append(TOK["[" if self.rng.random() < 0.5 else "]"])
                if self.rng.random() < 0.25: anchor_depth = depth
                continue
            if depth <= 0:
                tokens.append(TOK["["]); depth += 1
                if self.rng.random() < 0.3: anchor_depth = depth
            elif depth >= max_depth:
                tokens.append(TOK["]"]); depth -= 1
            else:
                r = self.rng.random()
                if r < 0.25: tokens.append(TOK["["]); depth += 1
                elif r < 0.45: tokens.append(TOK["]"]); depth -= 1
                elif r < 0.55:
                    tokens.append(TOK["["]); depth += 1
                    if self.rng.random() < 0.4: anchor_depth = depth
        tokens.append(TOK["?"])
        ans = min(anchor_depth if anchor_depth is not None else 0, 9)
        tokens.append(TOK["D0"] + ans)
        queries.append(len(tokens) - 2); answers.append(ans)
        while depth > 0:
            tokens.append(TOK["]"]); depth -= 1

        is_query = [False] * len(tokens)
        for q in queries:
            if q < len(is_query): is_query[q] = True
        return tokens, is_query, answers

    # ─── T5: Zig-Zag — high frequency depth oscillation ─────────────────────
    def t5_zigzag(self, max_depth=5, length=80, n_queries=6):
        """Rapid push-pop patterns creating depth staircase. Anchors hidden in [."""
        depth = 0; anchor_depth = None
        tokens = []; queries = []; answers = []
        query_slots = sorted(self.rng.sample(range(length // 4, length - 15),
                                             min(n_queries, length - 15 - length // 4)))

        while len(tokens) < length - 5:
            if query_slots and len(tokens) >= query_slots[0] and depth > 0:
                query_slots.pop(0)
                tokens.append(TOK["?"])
                ans = min(anchor_depth if anchor_depth is not None else 0, 9)
                tokens.append(TOK["D0"] + ans)
                queries.append(len(tokens) - 2); answers.append(ans)
                continue
            if depth <= 0 or depth == 1:
                tokens.append(TOK["["]); depth += 1
                if self.rng.random() < 0.3 and depth >= 2: anchor_depth = depth
            elif depth >= max_depth:
                tokens.append(TOK["]"]); depth -= 1
            else:
                # Zig-zag: push then immediately pop, or pop then push
                if self.rng.random() < 0.6:
                    tokens.append(TOK["["]); depth += 1
                    if self.rng.random() < 0.2 and depth >= 2: anchor_depth = depth
                    if self.rng.random() < 0.4:
                        tokens.append(TOK["]"]); depth -= 1
                else:
                    tokens.append(TOK["]"]); depth -= 1
                    if depth > 0 and self.rng.random() < 0.3:
                        tokens.append(TOK["["]); depth += 1
                        if self.rng.random() < 0.2 and depth >= 2: anchor_depth = depth
        tokens.append(TOK["?"])
        ans = min(anchor_depth if anchor_depth is not None else 0, 9)
        tokens.append(TOK["D0"] + ans)
        queries.append(len(tokens) - 2); answers.append(ans)
        while depth > 0:
            tokens.append(TOK["]"]); depth -= 1
        is_query = [False] * len(tokens)
        for q in queries:
            if q < len(is_query): is_query[q] = True
        return tokens, is_query, answers

    # ─── T6: Twin Anchor — multiple anchors in same branch ───────────────────
    def t6_twin_anchor(self, max_depth=5, length=80, n_queries=8):
        """Multiple invisible anchors at different depths. Query asks for nearest."""
        depth = 0; anchor_depth = None
        tokens = []; queries = []; answers = []
        query_slots = sorted(self.rng.sample(range(length // 4, length - 20),
                                             min(n_queries, length - 20 - length // 4)))

        while len(tokens) < length - 5:
            if query_slots and len(tokens) >= query_slots[0] and depth > 0:
                query_slots.pop(0)
                tokens.append(TOK["?"])
                ans = min(anchor_depth if anchor_depth is not None else 0, 9)
                tokens.append(TOK["D0"] + ans)
                queries.append(len(tokens) - 2); answers.append(ans)
                continue
            if depth <= 0:
                tokens.append(TOK["["]); depth += 1
            elif depth >= max_depth:
                tokens.append(TOK["]"]); depth -= 1
            else:
                r = self.rng.random()
                if r < 0.25: tokens.append(TOK["["]); depth += 1
                elif r < 0.45: tokens.append(TOK["]"]); depth -= 1
                elif r < 0.65:
                    tokens.append(TOK["["]); depth += 1
                    # High anchor probability — creates twin anchors at different depths
                    if self.rng.random() < 0.5: anchor_depth = depth
        tokens.append(TOK["?"])
        ans = min(anchor_depth if anchor_depth is not None else 0, 9)
        tokens.append(TOK["D0"] + ans)
        queries.append(len(tokens) - 2); answers.append(ans)
        while depth > 0:
            tokens.append(TOK["]"]); depth -= 1

        is_query = [False] * len(tokens)
        for q in queries:
            if q < len(is_query): is_query[q] = True
        return tokens, is_query, answers

    # ─── T7: Recursive Back — revisit old anchors after pop-push ─────────────
    def t7_recursive_back(self, max_depth=5, length=80, n_queries=6):
        """Model must recall anchors set BEFORE a pop-push cycle.
        Structure: push deep, anchor, pop, push new branch, ? asks about OLD anchor."""
        depth = 0; anchor_history = []  # (position, depth) pairs
        tokens = []; queries = []; answers = []

        # Phase 1: build deep structure with anchors
        phase1_len = length // 3
        while len(tokens) < phase1_len:
            if depth <= 0:
                tokens.append(TOK["["]); depth += 1
            elif depth >= max_depth:
                tokens.append(TOK["]"]); depth -= 1
            else:
                r = self.rng.random()
                if r < 0.35: tokens.append(TOK["["]); depth += 1
                elif r < 0.50: tokens.append(TOK["]"]); depth -= 1
                elif r < 0.60 and depth >= 2:
                    anchor_history.append((len(tokens), depth))
                    # invisible anchor — just record

        # Phase 2: pop back to depth 0
        while depth > 0:
            tokens.append(TOK["]"]); depth -= 1

        # Phase 3: build new branch and query about OLD anchor depths
        for _ in range(length // 3):
            if depth >= max_depth // 2:
                if self.rng.random() < 0.5:
                    tokens.append(TOK["]"]); depth -= 1
                elif anchor_history:
                    tokens.append(TOK["?"])
                    old_depth = anchor_history[-1][1]
                    ans = min(old_depth, 9)
                    tokens.append(TOK["D0"] + ans)
                    queries.append(len(tokens) - 2); answers.append(ans)
                    continue
                else:
                    tokens.append(TOK["]"]); depth -= 1
            else:
                r = self.rng.random()
                if r < 0.4: tokens.append(TOK["["]); depth += 1
                elif r < 0.55: tokens.append(TOK["]"]); depth -= 1
                elif r < 0.65 and anchor_history:
                    tokens.append(TOK["?"])
                    old_depth = anchor_history[-1][1]
                    ans = min(old_depth, 9)
                    tokens.append(TOK["D0"] + ans)
                    queries.append(len(tokens) - 2); answers.append(ans)
        while depth > 0:
            tokens.append(TOK["]"]); depth -= 1

        is_query = [False] * len(tokens)
        for q in queries:
            if q < len(is_query): is_query[q] = True
        return tokens, is_query, answers

    # ─── T8: Fractal Nest — self-similar patterns at different scales ────────
    def t8_fractal(self, max_depth=5, length=96, n_queries=6):
        """Self-similar [[]] patterns at multiple depths.
        3 levels: shallow [[][]], medium [[[][]]], deep [[[[][]]]].
        Anchors hidden. Local pattern matching gives false positives."""
        depth = 0; anchor_depth = None
        tokens = []; queries = []; answers = []

        patterns = [
            [TOK["["], TOK["["], TOK["]"], TOK["]"]],          # level 1
            [TOK["["], TOK["["], TOK["["], TOK["]"], TOK["]"]], # level 2
            [TOK["["], TOK["["], TOK["["], TOK["["], TOK["]"], TOK["]"]],  # level 3
        ]

        query_positions = []
        for level, pattern in enumerate(patterns * (length // 20 + 1)):
            if len(tokens) + len(pattern) + 5 > length: break
            # Enter pattern depth
            for t in pattern:
                tokens.append(t)
                if t == TOK["["]:
                    depth += 1
                    if self.rng.random() < 0.25:
                        anchor_depth = depth
                else:
                    depth -= 1
            # Possibly insert query
            if self.rng.random() < 0.4 and depth > 0:
                tokens.append(TOK["?"])
                ans = min(anchor_depth if anchor_depth is not None else 0, 9)
                tokens.append(TOK["D0"] + ans)
                queries.append(len(tokens) - 2); answers.append(ans)
            # Close level
            if depth > 0 and self.rng.random() < 0.3:
                tokens.append(TOK["]"]); depth -= 1

        tokens.append(TOK["?"])
        ans = min(anchor_depth if anchor_depth is not None else 0, 9)
        tokens.append(TOK["D0"] + ans)
        queries.append(len(tokens) - 2); answers.append(ans)
        while depth > 0:
            tokens.append(TOK["]"]); depth -= 1

        is_query = [False] * len(tokens)
        for q in queries:
            if q < len(is_query): is_query[q] = True
        return tokens, is_query, answers

    # ─── T9: State Drift — small accumulating coordinate error ──────────────
    def t9_drift(self, max_depth=5, length=80, n_queries=6):
        """Same as T3 but designed to test robustness to coordinate drift.
        Executed by adding override_positions with controlled noise during eval."""
        return self.t3_depth_jump(max_depth, length, n_queries)

    # ─── T10: Shadow-Labyrinth Ultimate — invisible anchors, D=100 ──────────
    def t10_sl_ultimate(self, max_depth=100, length=128, n_queries=8):
        """Invisible anchors at extreme depth. Content gives zero signal."""
        return self.t3_depth_jump(max_depth, length, n_queries)

    # ─── A1: Dyck-n — multi-type bracket closure ────────────────────────────
    def dyck_n(self, n_types=3, max_depth=5, length=80):
        """Generate Dyck-n sequences. Model must predict next closing bracket type.
        n_types=3 uses (), [], {}."""
        pairs = [(TOK["("], TOK[")"]), (TOK["["], TOK["]"]), (TOK["{"], TOK["}"])]
        pairs = pairs[:n_types]
        stack = []
        tokens = []
        # Positions where model must predict a close bracket
        predict_positions = []
        correct_types = []

        for _ in range(length // 2):
            if not stack or (self.rng.random() < 0.45 and len(stack) < max_depth):
                t_idx = self.rng.randint(0, n_types - 1)
                tokens.append(pairs[t_idx][0])
                stack.append(pairs[t_idx][1])
            else:
                # Pop — this is where the model predicts
                expected = stack.pop()
                predict_positions.append(len(tokens))
                correct_types.append(expected)
                tokens.append(expected)

        # Close remaining
        while stack:
            expected = stack.pop()
            predict_positions.append(len(tokens))
            correct_types.append(expected)
            tokens.append(expected)

        is_predict = [False] * len(tokens)
        for p in predict_positions:
            if p < len(is_predict): is_predict[p] = True
        return tokens, is_predict, correct_types

    # ─── A2: Nested Logical Inference ───────────────────────────────────────
    def nested_logic(self, max_depth=8, length=100, n_queries=6):
        """if (cond) { if (cond) { ... } else { ... } } endif endif endif
        Model must predict the correct number of END tokens at each level."""
        tokens = []
        queries = []
        answers = []
        depth = 0
        query_slots = sorted(self.rng.sample(range(10, length - 10),
                                             min(n_queries, length - 20)))

        for i in range(length // 2):
            if query_slots and len(tokens) >= query_slots[0] - 2:
                query_slots.pop(0)
                tokens.append(TOK["?"])
                ans = min(depth, 9)
                tokens.append(TOK["D0"] + ans)
                queries.append(len(tokens) - 2); answers.append(ans)
                continue
            if depth < max_depth and self.rng.random() < 0.4:
                tokens.append(TOK["IF"])
                depth += 1
                if self.rng.random() < 0.3:
                    tokens.append(TOK["ELSE"])
            elif depth > 0 and self.rng.random() < 0.5:
                tokens.append(TOK["END"])
                depth -= 1
            else:
                tokens.append(TOK["IF"]); depth += 1

        while depth > 0:
            tokens.append(TOK["END"]); depth -= 1

        is_query = [False] * len(tokens)
        for q in queries:
            if q < len(is_query): is_query[q] = True
        return tokens, is_query, answers

    # ─── A3: Path-Finding / Counting ────────────────────────────────────────
    def path_finding(self, max_depth=10, length=100, n_queries=8):
        """Count the number of times a specific depth was visited.
        ? at end asks: how many times did we visit depth X?"""
        depth = 0
        visit_counts = defaultdict(int)
        tokens = []

        for _ in range(length - 5):
            if depth <= 0:
                tokens.append(TOK["["]); depth += 1
            elif depth >= max_depth:
                tokens.append(TOK["]"]); depth -= 1
            else:
                if self.rng.random() < 0.45: tokens.append(TOK["["]); depth += 1
                else: tokens.append(TOK["]"]); depth -= 1
            visit_counts[depth] += 1

        # Query: how many visits did depth 3 have?
        target_depth = 3
        count = min(visit_counts.get(target_depth, 0), 9)

        tokens.append(TOK["?"])
        tokens.append(TOK["D0"] + count)

        queries = [len(tokens) - 2]
        answers = [count]

        while depth > 0:
            tokens.append(TOK["]"]); depth -= 1

        is_query = [False] * len(tokens)
        for q in queries:
            if q < len(is_query): is_query[q] = True
        return tokens, is_query, answers


def create_task_dataset(generator, task_fn, n_samples, **kwargs):
    """Generate n_samples for a given task generator function."""
    all_tokens = []
    all_queries = []
    all_answers = []

    for _ in range(n_samples):
        tokens, is_query, answers = task_fn(**kwargs)
        all_tokens.append(tokens)
        all_queries.append(is_query)
        all_answers.append(answers)

    # Pad to max length
    max_len = max(len(t) for t in all_tokens)
    max_len = min(max_len, 256)  # Cap for memory
    N = len(all_tokens)
    tokens_arr = np.full((N, max_len), TOK["PAD"], dtype=np.int32)
    query_arr = np.zeros((N, max_len), dtype=bool)
    mask_arr = np.zeros((N, max_len), dtype=np.float32)

    for i, tok in enumerate(all_tokens):
        L = min(len(tok), max_len)
        tokens_arr[i, :L] = tok[:L]
        q = np.array(all_queries[i][:L], dtype=bool)
        query_arr[i, :L] = q
        mask_arr[i, :L] = 1.0

    return tokens_arr, query_arr, mask_arr, all_answers


def compute_accuracy(logits, tokens, is_query, mask):
    """Accuracy at query positions: does prediction match next token?"""
    predictions = np.argmax(logits, axis=-1)
    total, correct = 0, 0
    B, T = is_query.shape
    for b in range(B):
        for t in range(min(T - 1, predictions.shape[1])):
            if is_query[b, t] and mask[b, t + 1] > 0:
                total += 1
                if predictions[b, t] == tokens[b, t + 1]:
                    correct += 1
    return correct / max(total, 1)


TASK_REGISTRY = [
    ("T1-Symmetry",         "t1_generate",      {"max_depth": 5, "length": 64, "n_queries": 4}),
    ("T2-CrossThread",      "t2_cross_thread",   {"max_depth": 5, "length": 64, "n_queries": 4}),
    ("T3-DepthJump",        "t3_depth_jump",     {"max_depth": 5, "length": 64, "n_queries": 6}),
    ("T4-FoggyPath",        "t4_foggy",          {"max_depth": 5, "length": 64, "n_queries": 6}),
    ("T5-ZigZag",           "t5_zigzag",         {"max_depth": 5, "length": 80, "n_queries": 6}),
    ("T6-TwinAnchor",       "t6_twin_anchor",    {"max_depth": 5, "length": 80, "n_queries": 8}),
    ("T7-RecursiveBack",    "t7_recursive_back", {"max_depth": 5, "length": 80, "n_queries": 6}),
    ("T8-FractalNest",      "t8_fractal",        {"max_depth": 5, "length": 96, "n_queries": 6}),
    ("T9-StateDrift",       "t9_drift",          {"max_depth": 5, "length": 80, "n_queries": 6}),
    ("T10-SL-Ultimate",     "t10_sl_ultimate",   {"max_depth": 100, "length": 128, "n_queries": 8}),
    ("A1-Dyck3",            "dyck_n",            {"n_types": 3, "max_depth": 5, "length": 80}),
    ("A2-NestedLogic",      "nested_logic",      {"max_depth": 8, "length": 100, "n_queries": 6}),
    ("A3-PathFinding",      "path_finding",      {"max_depth": 10, "length": 100, "n_queries": 8}),
]

DEPTH_GENERALIZATION_TASKS = [
    ("T3-DepthJump-D20",    "t3_depth_jump",     {"max_depth": 20, "length": 128, "n_queries": 6}),
    ("T3-DepthJump-D50",    "t3_depth_jump",     {"max_depth": 50, "length": 128, "n_queries": 6}),
    ("T3-DepthJump-D100",   "t3_depth_jump",     {"max_depth": 100, "length": 256, "n_queries": 6}),
    ("T10-D50",             "t10_sl_ultimate",   {"max_depth": 50, "length": 128, "n_queries": 8}),
    ("T10-D100",            "t10_sl_ultimate",   {"max_depth": 100, "length": 256, "n_queries": 8}),
    ("A1-Dyck3-D20",        "dyck_n",            {"n_types": 3, "max_depth": 20, "length": 200}),
    ("A1-Dyck3-D50",        "dyck_n",            {"n_types": 3, "max_depth": 50, "length": 200}),
    ("A2-NestedLogic-D20",  "nested_logic",      {"max_depth": 20, "length": 200, "n_queries": 8}),
]

# ─── Training data: uniform sampling from all tasks (D=1-5, short) ──────────
TRAIN_TASKS = [
    ("T1-Symmetry",         "t1_generate",         {"max_depth": 5, "length": 64, "n_queries": 4}),
    ("T2-CrossThread",      "t2_cross_thread",     {"max_depth": 5, "length": 64, "n_queries": 4}),
    ("T3-DepthJump",        "t3_depth_jump",       {"max_depth": 5, "length": 64, "n_queries": 6}),
    ("T4-FoggyPath",        "t4_foggy",            {"max_depth": 5, "length": 64, "n_queries": 6}),
    ("T5-ZigZag",           "t5_zigzag",           {"max_depth": 5, "length": 80, "n_queries": 6}),
    ("T6-TwinAnchor",       "t6_twin_anchor",      {"max_depth": 5, "length": 80, "n_queries": 8}),
    ("T7-RecursiveBack",    "t7_recursive_back",   {"max_depth": 5, "length": 80, "n_queries": 6}),
    ("T8-FractalNest",      "t8_fractal",          {"max_depth": 5, "length": 96, "n_queries": 6}),
    ("T9-Drift",            "t9_drift",            {"max_depth": 5, "length": 80, "n_queries": 6}),
    ("T10-SL-Base",         "t3_depth_jump",       {"max_depth": 8, "length": 80, "n_queries": 8}),
    ("A1-Dyck3",            "dyck_n",              {"n_types": 3, "max_depth": 5, "length": 80}),
    ("A2-NestedLogic",      "nested_logic",        {"max_depth": 5, "length": 80, "n_queries": 4}),
    ("A3-PathFinding",      "path_finding",        {"max_depth": 5, "length": 80, "n_queries": 4}),
]


def make_triathlon_train_dataloader(config, num_samples, batch_size, rng, seed=42):
    """Generate training data by uniform sampling across all 13 triathlon tasks.

    Each sample comes from a randomly chosen task. The model sees the full
    spectrum of structural patterns, forcing it to develop a general
    navigative system rather than overfitting to one task.
    """
    gen = TriathlonGenerator(seed=seed)
    all_tokens = []
    all_queries = []

    per_task = max(1, num_samples // len(TRAIN_TASKS))
    for _, fn_name, kwargs in TRAIN_TASKS:
        fn = getattr(gen, fn_name)
        for _ in range(per_task):
            tokens, is_query, answers = fn(**kwargs)
            all_tokens.append(tokens)
            all_queries.append(is_query)

    # Shuffle
    indices = list(range(len(all_tokens)))
    import jax
    indices = np.array(jax.random.permutation(rng, np.array(indices)))
    indices = indices[:num_samples]  # trim to exact count

    # Pad to max_seq_len
    max_len = config.max_seq_len
    N = len(indices)
    tokens_arr = np.full((N, max_len), TOK["PAD"], dtype=np.int32)
    query_arr = np.zeros((N, max_len), dtype=bool)
    mask_arr = np.zeros((N, max_len), dtype=np.float32)

    for i, idx in enumerate(indices):
        tok = all_tokens[idx]
        L = min(len(tok), max_len)
        tokens_arr[i, :L] = tok[:L]
        query_arr[i, :L] = np.array(all_queries[idx][:L], dtype=bool)
        mask_arr[i, :L] = 1.0

    # Yield batches
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        yield tokens_arr[start:end], query_arr[start:end], mask_arr[start:end]
