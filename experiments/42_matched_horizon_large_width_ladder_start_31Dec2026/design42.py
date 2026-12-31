"""Frozen Wave 5 design and compact, random-access window assignments."""
from bisect import bisect_right
import csv
from dataclasses import asdict, dataclass
from itertools import accumulate
import math
import random
import sys

FIT_WIDTHS = (256, 320, 384, 448, 576, 704)
TARGET_WIDTHS = (896, 960, 1024, 1088)
STARTS = 4
CTX = 128
RECORD_TOKENS = CTX + 1
VOCAB = 8192
TRUNK_STEPS = 4992
FINAL_STEP = 3 * TRUNK_STEPS
ALLOCATION_SEED = 420001
KNOWN_TRAIN_TOKENS = 126_698_974
DM4_PHASE0_TRAIN_TOKENS = 983_083_281


@dataclass(frozen=True)
class Width:
    width: int

    @property
    def depth(self):
        return self.width // 64

    @property
    def body(self):
        return 13 * self.depth * self.width**2

    @property
    def full(self):
        return self.body + 2 * VOCAB * self.width

    @property
    def batch(self):
        return self.depth**3

    @property
    def paired(self):
        return self.width in TARGET_WIDTHS

    def seed(self, start):
        return 420000 + 100 * self.depth + start

    def rate(self, step):
        return rate(step, 0.0006 * math.sqrt(768 / self.width), FINAL_STEP)


def rate(step, peak, final_step):
    if not 1 <= step <= final_step:
        raise ValueError("step is outside the training schedule")
    return peak * min(1., step / 40, (final_step + 1 - step) / 80)


WIDTHS = tuple(Width(width) for width in FIT_WIDTHS + TARGET_WIDTHS)
FAMILIES = tuple((width, start) for width in WIDTHS for start in range(STARTS))
DEMANDS = tuple(TRUNK_STEPS * width.batch for width, _ in FAMILIES)
REQUIRED_WINDOWS = 3 * sum(DEMANDS)


def permutation(size, seed):
    """Return a bijective affine ordering of range(size) using two integers."""
    if size < 2:
        return 1, 0
    rng = random.Random(seed)
    stride = rng.randrange(1, size)
    while math.gcd(stride, size) != 1:
        stride = rng.randrange(1, size)
    return stride, rng.randrange(size)


@dataclass(frozen=True)
class Assignment:
    offset: int
    trunk_windows: int
    capacity: int
    stride: int
    phase: int

    def window(self, arm, index, start_seed):
        """Map one stream index to a global window ID in constant space."""
        n = self.trunk_windows
        if arm == "trunk" and 0 <= index < n:
            rank = self.offset + index
        elif arm == "fresh" and 0 <= index < 2 * n:
            rank = self.offset + n + index
        elif arm == "repeat" and 0 <= index < 2 * n:
            cycle, within = divmod(index, n)
            stride, phase = permutation(n, start_seed + 2_000_000 + cycle)
            rank = self.offset + (stride * within + phase) % n
        else:
            raise ValueError("index is outside the registered stream")
        return (self.stride * rank + self.phase) % self.capacity

    def batches(self, arm, batch_size, start_seed):
        n = self.trunk_windows
        if arm not in ("trunk", "fresh", "repeat") or batch_size < 1 or n % batch_size:
            raise ValueError("unknown arm or unaligned batch size")
        stop = n if arm == "trunk" else 2 * n
        step_offset = 0 if arm == "trunk" else n // batch_size
        # Cache each cycle's permutation so repeat batching stays linear.
        repeat_orders = (
            tuple(permutation(n, start_seed + 2_000_000 + cycle) for cycle in range(2))
            if arm == "repeat" else ()
        )
        for first in range(0, stop, batch_size):
            if arm == "repeat":
                cycle, within = divmod(first, n)
                stride, phase = repeat_orders[cycle]
                ranks = (self.offset + (stride * i + phase) % n
                         for i in range(within, within + batch_size))
                ids = tuple((self.stride * rank + self.phase) % self.capacity for rank in ranks)
            else:
                ids = tuple(self.window(arm, i, start_seed) for i in range(first, first + batch_size))
            yield step_offset + first // batch_size + 1, ids


def allocate(capacity, trunk_demands, seed=ALLOCATION_SEED):
    if not trunk_demands or any(type(n) is not int or n < 1 for n in trunk_demands):
        raise ValueError("each family requires a positive integer trunk size")
    required = 3 * sum(trunk_demands)
    if capacity < required:
        raise ValueError(f"fresh capacity short by {required - capacity:,} complete windows")
    stride, phase = permutation(capacity, seed)
    offsets = accumulate((3 * n for n in trunk_demands), initial=0)
    return tuple(Assignment(offset, n, capacity, stride, phase)
                 for offset, n in zip(offsets, trunk_demands))


def locate(window_id, shard_ends):
    """Return the shard ordinal and local first-token index for a window."""
    if not shard_ends or not 0 <= window_id < shard_ends[-1]:
        raise ValueError("window ID is outside the corpus")
    shard = bisect_right(shard_ends, window_id)
    previous = shard_ends[shard - 1] if shard else 0
    return shard, (window_id - previous) * RECORD_TOKENS


@dataclass(frozen=True)
class BranchStart:
    """Receipt fields read from the shared trunk and each restored branch."""
    step: int
    target_tokens: int
    model_sha256: str
    optimizer_sha256: str
    rng_sha256: str


def check_branch_starts(width, trunk, fresh, repeat):
    if (not width.paired or trunk.step != TRUNK_STEPS or trunk.target_tokens != 12 * width.body
            or fresh != trunk or repeat != trunk):
        raise ValueError("continuations must restore the same registered trunk state and counters")
    for digest in (trunk.model_sha256, trunk.optimizer_sha256, trunk.rng_sha256):
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("branch receipt requires all three state fingerprints")


@dataclass(frozen=True)
class Inventory:
    width: int
    depth: int
    split: str
    body_params: int
    full_count_params: int
    stored_params: int
    batch_windows: int
    starts: int
    paired_starts: int
    trunk_steps: int
    final_step: int
    trunk_targets_per_start: int
    added_fresh_targets_per_start: int
    final_fresh_targets_per_start: int
    fresh_windows_all_starts: int
    min_u16_bytes_all_starts: int
    trained_targets_all_starts: int
    body_6nd_flops_all_starts: int
    matmul_flops_all_starts: int
    checkpoint_payload_bytes_one: int


def inventory():
    for model in WIDTHS:
        body, width, depth = model.body, model.width, model.depth
        paired_starts = STARTS if model.paired else 0
        fresh = 36 * body * STARTS
        trained = fresh + 24 * body * paired_starts
        stored = model.full + (2 * depth + 1) * width
        # Forward and backward through body/head matrices and ideal causal attention.
        matmul_per_target = 6 * (body + VOCAB * width + (CTX + 1) * depth * width)
        yield Inventory(width, depth, "target" if model.paired else "fit", body, model.full,
                        stored, model.batch, STARTS, paired_starts, TRUNK_STEPS, FINAL_STEP,
                        12 * body, 24 * body, 36 * body, fresh // CTX,
                        fresh // CTX * RECORD_TOKENS * 2, trained, 6 * body * trained,
                        matmul_per_target * trained, 12 * stored)


def main():
    rows = [asdict(row) for row in inventory()]
    writer = csv.DictWriter(sys.stdout, rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
