"""Check fresh-window capacity and verify an authorized local RefinedWeb manifest."""
import argparse
from array import array
from dataclasses import asdict
import hashlib
from itertools import accumulate
import json
from pathlib import Path
import re
import struct
import sys

from design42 import (
    DEMANDS, DM4_PHASE0_TRAIN_TOKENS, FAMILIES, KNOWN_TRAIN_TOKENS, RECORD_TOKENS,
    REQUIRED_WINDOWS, VOCAB, allocate, locate,
)

CORPUS = "tiiuae/falcon-refinedweb"
TRAIN4 = "16199f17e00b1512a4880f4bb25dc09d66cf930dd2d16a7f991a7d2917cf9aa7"
VAL = "1c778d409e1c3ef212a9152e3d860f833e749e60df8b6676b2b2585c977a8084"
BPT = "84ca9965405e36e4d00a58da20b0250dd5b467f8627fe00ecb585b580891afd0"
VAL_TOKENS = 6_920_590
CHUNK = 1 << 20


def digest_string(text, digits=64):
    return isinstance(text, str) and re.fullmatch(f"[0-9a-f]{{{digits}}}", text) is not None


def shard_path(root, relative):
    path = root / relative
    if not path.resolve().is_relative_to(root) or not path.is_file():
        raise ValueError(f"missing corpus file or path outside corpus root: {relative}")
    return path


def digest_file(path, check_tokens=False):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(CHUNK):
            digest.update(block)
            if check_tokens:
                if len(block) % 2:
                    raise ValueError(f"partial uint16 token in {path.name}")
                tokens = array("H", block)
                if sys.byteorder != "little":
                    tokens.byteswap()
                if max(tokens) >= VOCAB:
                    raise ValueError(f"token ID outside bpe8k vocabulary in {path.name}")
    return digest.hexdigest()


def read_xy(stream, first_token):
    """Read a single fixed-size record from an already validated shard."""
    stream.seek(first_token * 2)
    block = stream.read(RECORD_TOKENS * 2)
    if len(block) != RECORD_TOKENS * 2:
        raise ValueError("short training window")
    tokens = struct.unpack(f"<{RECORD_TOKENS}H", block)
    return tokens[:-1], tokens[1:]


def verify_files(root, files):
    root = root.resolve()
    paths = [(shard_path(root, name), tokens, expected) for name, tokens, expected in files]
    for path, tokens, _ in paths:
        if tokens is not None and path.stat().st_size != 2 * tokens:
            raise ValueError(f"uint16 length differs from manifest: {path.name}")
    for path, tokens, expected in paths:
        if digest_file(path, check_tokens=tokens is not None) != expected:
            raise ValueError(f"file digest differs from manifest: {path.name}")


def check_rows(train):
    if not isinstance(train, list) or not train:
        raise ValueError("training shard manifest must be a nonempty list")
    ids, digests, capacities = [], [], []
    for row in train:
        if (type(row["index"]) is not int or not 4 <= row["index"] <= 99999
                or type(row["tokens"]) is not int or row["tokens"] < RECORD_TOKENS
                or not digest_string(row["sha256"])):
            raise ValueError("invalid training shard ID, token count or digest")
        ids.append(row["index"])
        digests.append(row["sha256"])
        capacities.append(row["tokens"] // RECORD_TOKENS)
    if ids != sorted(set(ids)):
        raise ValueError("training shard IDs must be unique, ascending and exclude shards 0–3")
    if len(set(digests + [VAL])) != len(digests) + 1:
        raise ValueError("duplicate training shard content or validation digest")
    if train[0] != {"index": 4, "tokens": KNOWN_TRAIN_TOKENS, "sha256": TRAIN4}:
        raise ValueError("training shard 4 must match the dated provenance anchor")
    return tuple(accumulate(capacities))


def verify_corpus(manifest, root):
    if (manifest["corpus"] != CORPUS or not digest_string(manifest["revision"], 40)
            or not digest_string(manifest["tokenizer_sha256"])):
        raise ValueError("expected a pinned RefinedWeb revision and DM4 bpe8k tokenizer digest")
    train = manifest["train"]
    shard_ends = check_rows(train)
    assignments = allocate(shard_ends[-1], DEMANDS)
    files = [
        (f"tok/bpe8k/train-{row['index']:05}.u16", row["tokens"], row["sha256"]) for row in train
    ]
    files += [
        ("tok/bpe8k/val-00000.u16", VAL_TOKENS, VAL),
        ("bpt.json", None, BPT),
        ("tokenizers/bpe8k.json", None, manifest["tokenizer_sha256"]),
    ]
    verify_files(root, files)

    last_shard, last_offset = locate(shard_ends[-1] - 1, shard_ends)
    if last_shard != len(train) - 1 or last_offset + RECORD_TOKENS > train[-1]["tokens"]:
        raise ValueError("last complete window differs from shard boundaries")
    families = [dict(width=model.width, start=start, seed=model.seed(start), batch=model.batch,
                     arms=["trunk", "fresh", "repeat"] if model.paired else ["trunk", "fresh"],
                     assignment=asdict(assignment))
                for (model, start), assignment in zip(FAMILIES, assignments, strict=True)]
    return dict(status="local_files_verified", corpus=CORPUS, revision=manifest["revision"],
                capacity_windows=shard_ends[-1], required_windows=REQUIRED_WINDOWS,
                train_shards=train, shard_ends=shard_ends, families=families)


def dated_receipt():
    # Full 8-shard total is an upper bound because its per-shard tails are unknown.
    receipt_windows = KNOWN_TRAIN_TOKENS // RECORD_TOKENS
    phase0_upper = DM4_PHASE0_TRAIN_TOKENS // RECORD_TOKENS
    return dict(status="blocked", evidence_date="2026-12-30", required_windows=REQUIRED_WINDOWS,
                minimum_train_u16_bytes=REQUIRED_WINDOWS * RECORD_TOKENS * 2,
                exp41_train_shard_windows=receipt_windows,
                exp41_window_deficit=REQUIRED_WINDOWS - receipt_windows,
                dm4_phase0_windows_upper_bound=phase0_upper,
                dm4_phase0_window_deficit_lower_bound=REQUIRED_WINDOWS - phase0_upper)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        help="approved local manifest; omit to report the dated capacity gap")
    parser.add_argument("--root", type=Path, help="local DM4 data directory with authorized assets")
    args = parser.parse_args()
    if (args.manifest is None) != (args.root is None):
        parser.error("--manifest and --root must be provided together")
    if args.manifest is None:
        print(json.dumps(dated_receipt(), indent=2))
        return 2
    try:
        manifest_bytes = args.manifest.read_bytes()
        receipt = verify_corpus(json.loads(manifest_bytes), args.root)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"BLOCKED: {exc}\n")
    receipt["manifest_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
