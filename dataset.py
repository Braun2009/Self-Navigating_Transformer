"""Synthetic code generation dataset — depth-annotated bracket sequences.

  Role: Generates structured bracket-nesting data for testing depth generalization.
  Supports code-like indentation and strip_formatting mode.
  Used by train.py for standard Transformer baselines.
"""

import random
from typing import List, Tuple

import jax
import jax.numpy as jnp
import numpy as np


INDENT_SPACES = 4


class CodeGenerator:
    """Generates synthetic Python-like programs with indentation tracking.

    When strip_formatting=True, all surface depth cues (spaces, newlines) are
    removed. The code becomes a flat token stream like 'def a(b):if c>d:e=f;g=h...'
    The model can no longer count spaces to determine depth — it MUST rely on
    its self-maintained position state.
    """

    def __init__(self, seed: int = 42, strip_formatting: bool = False,
                 forced_fn_name: str = None):
        self.rng = random.Random(seed)
        self.char_pool = [chr(c) for c in range(97, 123)]
        self.strip_formatting = strip_formatting
        self.forced_fn_name = forced_fn_name

    def _random_name(self, length: int = None) -> str:
        if length is None:
            length = self.rng.randint(2, 6)
        return "".join(self.rng.choice(self.char_pool) for _ in range(length))

    def _random_num(self) -> str:
        return str(self.rng.randint(0, 100))

    def _random_op(self) -> str:
        return self.rng.choice(["+", "-", "*", "/"])

    def _random_cmp(self) -> str:
        return self.rng.choice(["==", "!=", "<", ">", "<=", ">="])

    def _random_bool(self) -> str:
        return self.rng.choice(["True", "False"])

    def _indent(self, depth: int) -> str:
        return " " * (INDENT_SPACES * depth)

    def _make_expr(self) -> str:
        kind = self.rng.randint(0, 3)
        if kind == 0:
            return self._random_name()
        elif kind == 1:
            return self._random_num()
        else:
            a = self._random_name()
            b = self._random_name() if self.rng.random() < 0.5 else self._random_num()
            return f"{a} {self._random_op()} {b}"

    def _make_cond(self) -> str:
        a = self._make_expr()
        b = self._make_expr()
        return f"{a} {self._random_cmp()} {b}"

    def _generate_body(self, depth: int, max_nest: int) -> List[str]:
        lines = []
        n_statements = self.rng.randint(2, 5)

        for _ in range(n_statements):
            if max_nest <= 0:
                lines.extend(self._simple_stmt(depth))
            else:
                choice = self.rng.random()
                if choice < 0.3 and max_nest > 0:
                    lines.extend(self._if_stmt(depth, max_nest))
                elif choice < 0.5 and max_nest > 0:
                    lines.extend(self._while_stmt(depth, max_nest))
                elif choice < 0.7 and max_nest > 0:
                    lines.extend(self._for_stmt(depth, max_nest))
                else:
                    lines.extend(self._simple_stmt(depth))
        return lines

    def _simple_stmt(self, depth: int) -> List[str]:
        kind = self.rng.randint(0, 1)
        prefix = self._indent(depth)
        if kind == 0:
            return [f"{prefix}{self._random_name()} = {self._make_expr()}"]
        else:
            return [f"{prefix}{self._random_name()} = {self._random_name()}({self._make_expr()})"]

    def _if_stmt(self, depth: int, max_nest: int) -> List[str]:
        prefix = self._indent(depth)
        lines = [f"{prefix}if {self._make_cond()}:"]
        lines.extend(self._generate_body(depth + 1, max_nest - 1))
        if self.rng.random() < 0.4:
            lines.append(f"{prefix}else:")
            lines.extend(self._generate_body(depth + 1, max_nest - 1))
        return lines

    def _while_stmt(self, depth: int, max_nest: int) -> List[str]:
        prefix = self._indent(depth)
        lines = [f"{prefix}while {self._make_cond()}:"]
        lines.extend(self._generate_body(depth + 1, max_nest - 1))
        return lines

    def _for_stmt(self, depth: int, max_nest: int) -> List[str]:
        prefix = self._indent(depth)
        var = self._random_name(1)
        lines = [f"{prefix}for {var} in range({self._random_num()}):"]
        lines.extend(self._generate_body(depth + 1, max_nest - 1))
        return lines

    def generate(self, max_nest: int = 3) -> Tuple[str, List[int]]:
        """Generate one program.

        Returns:
            code: the full source code string.
            depths: per-character depth values.
        """
        fn_name = self.forced_fn_name or self._random_name()
        n_args = self.rng.randint(0, 3)
        args = ", ".join(self._random_name() for _ in range(n_args))
        lines = [f"def {fn_name}({args}):"]
        lines.extend(self._generate_body(1, max_nest))
        lines.append(f"    return {self._make_expr()}")

        if self.strip_formatting:
            code = ""
            depths = []
            for line in lines:
                stripped = line.lstrip(" ")
                indent_count = len(line) - len(stripped)
                depth = indent_count // INDENT_SPACES
                for ch in stripped:
                    code += ch
                    depths.append(depth)
                code += ";"
                depths.append(depth)
            return code, depths
        else:
            code = ""
            depths = []
            for line in lines:
                stripped = line.lstrip(" ")
                indent_count = len(line) - len(stripped)
                depth = indent_count // INDENT_SPACES
                for ch in line:
                    code += ch
                    depths.append(depth)
                code += "\n"
                depths.append(depth)

            return code, depths

    def generate_batch(self, n: int, max_nest: int = 3) -> List[Tuple[str, List[int]]]:
        return [self.generate(max_nest) for _ in range(n)]


def _ascii_tokenize(text: str) -> np.ndarray:
    """Convert ASCII text to uint8 token ids. Non-ASCII chars become 0."""
    arr = np.frombuffer(text.encode("ascii", errors="replace"), dtype=np.uint8)
    return arr


def _pad_sequences(
    tokens_list: List[np.ndarray],
    depths_list: List[np.ndarray],
    max_seq_len: int,
    pad_token_id: int = 0,
    pad_depth: int = -1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pad sequences to max_seq_len. Returns tokens, depths, mask."""
    batch_size = len(tokens_list)
    tokens = np.full((batch_size, max_seq_len), pad_token_id, dtype=np.int32)
    depths = np.full((batch_size, max_seq_len), pad_depth, dtype=np.int32)
    mask = np.zeros((batch_size, max_seq_len), dtype=np.float32)

    for i, (t, d) in enumerate(zip(tokens_list, depths_list)):
        length = min(len(t), max_seq_len)
        tokens[i, :length] = t[:length]
        depths[i, :length] = d[:length]
        mask[i, :length] = 1.0

    return tokens, depths, mask


def create_synthetic_dataset(
    config,
    split: str = "train",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a synthetic dataset.

    Returns:
        tokens: (num_samples, max_seq_len) int32
        depths: (num_samples, max_seq_len) int32
        mask:   (num_samples, max_seq_len) float32
    """
    if split == "train":
        n = config.num_train_samples
    else:
        n = config.num_val_samples

    gen = CodeGenerator(
        seed=config.seed if split == "train" else config.seed + 999,
        strip_formatting=config.strip_formatting,
    )
    samples = gen.generate_batch(n, max_nest=3)

    tokens_list = []
    depths_list = []
    for code, depths in samples:
        t = _ascii_tokenize(code)
        d = np.array(depths, dtype=np.int32)
        tokens_list.append(t)
        depths_list.append(d)

    tokens, depths, mask = _pad_sequences(
        tokens_list, depths_list, config.max_seq_len
    )
    return tokens, depths, mask


def make_dataloader(
    tokens: np.ndarray,
    depths: np.ndarray,
    mask: np.ndarray,
    batch_size: int,
    rng: jax.Array,
    shuffle: bool = True,
):
    """Create a simple dataloader that yields batches."""
    n = tokens.shape[0]
    indices = np.arange(n)
    if shuffle:
        indices = jax.random.permutation(rng, indices)

    for start in range(0, n, batch_size):
        batch_idx = indices[start : start + batch_size]
        yield tokens[batch_idx], depths[batch_idx], mask[batch_idx]
