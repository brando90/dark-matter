"""Deterministic implementation tests. All streams, states and losses are synthetic."""
from dataclasses import replace
import hashlib
from io import BytesIO
from pathlib import Path
import struct
import tempfile
import unittest

from design42 import (
    CTX, DEMANDS, FAMILIES, FINAL_STEP, FIT_WIDTHS, RECORD_TOKENS, REQUIRED_WINDOWS,
    TARGET_WIDTHS, TRUNK_STEPS, WIDTHS, BranchStart, allocate, check_branch_starts,
    inventory, locate, rate,
)
from forecast42 import fit_means, forecast
from preflight42 import (
    CORPUS, KNOWN_TRAIN_TOKENS, TRAIN4, VAL, check_rows, dated_receipt, read_xy, verify_corpus,
    verify_files,
)

HEADER = "width,start,step,arm,loss"
ANCHOR = dict(index=4, tokens=KNOWN_TRAIN_TOKENS, sha256=TRAIN4)


def fit_fixture():
    return [HEADER] + [
        f"{model.width},{start},{FINAL_STEP},fresh,{1.8 + (model.body / 1e6)**(-0.35) + start / 1000}"
        for model in WIDTHS[:6] for start in range(4)
    ]


class ScheduleTests(unittest.TestCase):
    def test_ten_width_exact_horizons(self):
        self.assertEqual(len(FAMILIES), 40)
        self.assertEqual(len({model.seed(s) for model, s in FAMILIES}), 40)
        for model, row in zip(WIDTHS, inventory(), strict=True):
            with self.subTest(width=model.width):
                self.assertEqual(12 * model.body, TRUNK_STEPS * model.batch * CTX)
                self.assertEqual(36 * model.body, FINAL_STEP * model.batch * CTX)
                self.assertEqual(row.min_u16_bytes_all_starts,
                                 row.fresh_windows_all_starts * RECORD_TOKENS * 2)
                self.assertEqual(row.trained_targets_all_starts,
                                 4 * 36 * model.body + row.paired_starts * 24 * model.body)
                self.assertEqual(row.body_6nd_flops_all_starts,
                                 6 * model.body * row.trained_targets_all_starts)
                self.assertEqual(row.checkpoint_payload_bytes_one,
                                 12 * (model.full + (2 * model.depth + 1) * model.width))
        self.assertEqual(sum(row.paired_starts for row in inventory()), 16)
        self.assertEqual(sum(row.fresh_windows_all_starts for row in inventory()), REQUIRED_WINDOWS)

    def test_real_scale_plan_is_compact_and_complete(self):
        assignments = allocate(REQUIRED_WINDOWS, DEMANDS)
        self.assertEqual(len(assignments), 40)
        self.assertEqual(assignments[0].offset, 0)
        for left, right in zip(assignments, assignments[1:]):
            self.assertEqual(left.offset + 3 * left.trunk_windows, right.offset)
        last = assignments[-1]
        self.assertEqual(last.offset + 3 * last.trunk_windows, REQUIRED_WINDOWS)
        self.assertLess(last.window("fresh", 2 * last.trunk_windows - 1, 0), REQUIRED_WINDOWS)

    def test_learning_rate_edges(self):
        for model in WIDTHS:
            with self.subTest(width=model.width):
                peak = model.rate(TRUNK_STEPS)
                self.assertAlmostEqual(model.rate(1), peak / 40)
                self.assertEqual(model.rate(TRUNK_STEPS + 1), peak)
                self.assertEqual(model.rate(FINAL_STEP - 79), peak)
                self.assertAlmostEqual(model.rate(FINAL_STEP), peak / 80)
        with self.assertRaises(ValueError):
            WIDTHS[0].rate(FINAL_STEP + 1)

    def test_checkpoint_alignment_rejects_each_mismatched_field(self):
        model = WIDTHS[-1]
        trunk = BranchStart(TRUNK_STEPS, 12 * model.body, "1" * 64, "2" * 64, "3" * 64)
        check_branch_starts(model, trunk, replace(trunk), replace(trunk))
        for field, wrong in (("step", TRUNK_STEPS - 1), ("target_tokens", 12 * model.body - 1),
                             ("model_sha256", "4" * 64), ("optimizer_sha256", "5" * 64),
                             ("rng_sha256", "6" * 64)):
            with self.subTest(field=field):
                altered = replace(trunk, **{field: wrong})
                with self.assertRaises(ValueError):
                    check_branch_starts(model, trunk, altered, trunk)
                with self.assertRaises(ValueError):
                    check_branch_starts(model, trunk, trunk, altered)
        with self.assertRaises(ValueError):
            check_branch_starts(WIDTHS[0], trunk, trunk, trunk)


class StreamTests(unittest.TestCase):
    def test_fresh_records_unique_across_families_and_repeat_cycles(self):
        for capacity in (30, 31, 47, 48):
            with self.subTest(capacity=capacity):
                assignments = allocate(capacity, (4, 6))
                self.assertEqual(assignments, allocate(capacity, (4, 6)))
                fresh_ladder = []
                for family, n in zip(assignments, (4, 6), strict=True):
                    trunk = [family.window("trunk", i, 17) for i in range(n)]
                    fresh = [family.window("fresh", i, 17) for i in range(2 * n)]
                    repeat = [family.window("repeat", i, 17) for i in range(2 * n)]
                    self.assertEqual(sorted(repeat[:n]), sorted(trunk))
                    self.assertEqual(sorted(repeat[n:]), sorted(trunk))
                    self.assertTrue(set(fresh).isdisjoint(repeat))
                    fresh_ladder.extend(trunk + fresh)
                self.assertEqual(len(fresh_ladder), 30)
                self.assertEqual(len(set(fresh_ladder)), 30)
                self.assertTrue(all(0 <= i < capacity for i in fresh_ladder))

    def test_batch_cursor_alignment_and_index_parity(self):
        assignment, = allocate(21, (6,))
        trunk = list(assignment.batches("trunk", 2, 42))
        fresh = list(assignment.batches("fresh", 2, 42))
        repeat = list(assignment.batches("repeat", 2, 42))
        self.assertEqual([j for j, _ in trunk + fresh], list(range(1, 10)))
        self.assertEqual([(j, len(b), rate(j, 1., 9)) for j, b in fresh],
                         [(j, len(b), rate(j, 1., 9)) for j, b in repeat])
        for arm, batches in (("trunk", trunk), ("fresh", fresh), ("repeat", repeat)):
            flat = [window for _, batch in batches for window in batch]
            self.assertEqual(flat, [assignment.window(arm, i, 42) for i in range(len(flat))])
        with self.assertRaises(ValueError):
            list(assignment.batches("fresh", 4, 42))
        with self.assertRaises(ValueError):
            assignment.window("fresh", 12, 42)

    def test_capacity_short_by_one_rejects_entire_allocation(self):
        with self.assertRaisesRegex(ValueError, "short by 1 complete windows"):
            allocate(29, (4, 6))
        with self.assertRaises(ValueError):
            allocate(100, (0,))

    def test_shard_tails_and_shifted_target_positions(self):
        fixture = [
            struct.pack(f"<{n}H", *range(base, base + n))
            for base, n in ((0, 2 * RECORD_TOKENS + 1), (1000, 4 * RECORD_TOKENS + 17))
        ]
        seen = set()
        for window in range(6):
            shard, offset = locate(window, (2, 6))
            inputs, targets = read_xy(BytesIO(fixture[shard]), offset)
            self.assertEqual(len(inputs), CTX)
            self.assertEqual(inputs[1:], targets[:-1])
            self.assertEqual(targets[-1], (1000 if shard else 0) + offset + CTX)
            footprint = {(shard, i) for i in range(offset, offset + RECORD_TOKENS)}
            self.assertTrue(seen.isdisjoint(footprint))
            seen.update(footprint)
        self.assertEqual(locate(2, (2, 6)), (1, 0))
        with self.assertRaises(ValueError):
            locate(6, (2, 6))
        with self.assertRaisesRegex(ValueError, "short"):
            read_xy(BytesIO(fixture[0]), 2 * RECORD_TOKENS)


class CorpusTests(unittest.TestCase):
    def test_known_receipt_blocks_before_files_are_opened(self):
        report = dated_receipt()
        self.assertEqual(report["status"], "blocked")
        self.assertEqual(report["required_windows"], 1_074_438_144)
        self.assertEqual(report["minimum_train_u16_bytes"], 277_205_041_152)
        manifest = dict(corpus=CORPUS, revision="b" * 40, tokenizer_sha256="c" * 64, train=[ANCHOR])
        with self.assertRaisesRegex(ValueError, f"{report['exp41_window_deficit']:,}"):
            verify_corpus(manifest, Path("missing-corpus-fixture"))

    def test_shard_identity_order_split_and_tail_checks(self):
        other = dict(index=5, tokens=RECORD_TOKENS + 9, sha256="a" * 64)
        ends = check_rows([ANCHOR, other])
        self.assertEqual(ends, (982162, 982163))
        for invalid in (dict(other, index=0), dict(other, index=4),
                        dict(other, sha256=TRAIN4), dict(other, sha256=VAL),
                        dict(other, tokens=RECORD_TOKENS - 1)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                check_rows([ANCHOR, invalid])
        with self.assertRaises(ValueError):
            check_rows([other, ANCHOR])

    def test_local_verification_rejects_bad_lengths_hashes_and_ids(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp:
            root = Path(temp)
            path = root / "fixture.u16"
            block = struct.pack("<3H", 0, 1, 8191)
            path.write_bytes(block)
            expected = hashlib.sha256(block).hexdigest()
            verify_files(root, [(path.name, 3, expected)])
            with self.assertRaisesRegex(ValueError, "length"):
                verify_files(root, [(path.name, 2, expected)])
            with self.assertRaisesRegex(ValueError, "digest"):
                verify_files(root, [(path.name, 3, "0" * 64)])
            path.write_bytes(struct.pack("<3H", 0, 1, 8192))
            with self.assertRaisesRegex(ValueError, "vocabulary"):
                verify_files(root, [(path.name, 3, expected)])
            with self.assertRaisesRegex(ValueError, "missing corpus file"):
                verify_files(root, [("missing.u16", 1, expected)])


class ForecastTests(unittest.TestCase):
    def test_split_is_fixed_exact_and_disjoint(self):
        self.assertEqual(FIT_WIDTHS, (256, 320, 384, 448, 576, 704))
        self.assertEqual(TARGET_WIDTHS, (896, 960, 1024, 1088))
        self.assertTrue(set(FIT_WIDTHS).isdisjoint(TARGET_WIDTHS))
        data = fit_fixture()
        self.assertEqual(fit_means(data), fit_means([HEADER, *reversed(data[1:])]))

    def test_rejects_target_leakage_duplicate_missing_and_invalid_fit_inputs(self):
        data = fit_fixture()
        for invalid in (
            data + [f"896,0,{FINAL_STEP},fresh,3.0"],
            data + [data[1]], data[:-1],
            [*data[:-1], "704,3,4992,fresh,3.0"],
            [*data[:-1], f"704,3,{FINAL_STEP},repeat,3.0"],
            [*data[:-1], f"704,3,{FINAL_STEP},fresh,nan"],
            [*data[:-1], f"704,3,{FINAL_STEP},fresh,-1"],
        ):
            with self.subTest(last=invalid[-1]), self.assertRaises(ValueError):
                fit_means(invalid)

    def test_pinned_fitter_predicts_four_synthetic_targets_per_count(self):
        data = ("\n".join(fit_fixture()) + "\n").encode()
        receipt = forecast(data)
        self.assertEqual(receipt["target_widths"], TARGET_WIDTHS)
        self.assertEqual(receipt["fit_csv_sha256"], hashlib.sha256(data).hexdigest())
        prediction = receipt["forecasts"]["body"]["predictions"]
        self.assertEqual(len(prediction), 4)
        self.assertEqual(len(receipt["forecasts"]["full"]["predictions"]), 4)
        for model, pred in zip(WIDTHS[-4:], prediction, strict=True):
            self.assertAlmostEqual(pred, 1.8015 + (model.body / 1e6)**(-0.35), delta=0.002)


if __name__ == "__main__":
    unittest.main()
