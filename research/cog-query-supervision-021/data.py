"""Deterministic, paired data for COG-QUERY-SUPERVISION-021.

The prefix is deliberately still a packed key/value table.  Only the query is
tokenized: no model receives its two parsed key IDs, contributor positions,
layout ID, or any gold HOLD signal.  ``Batch.model_inputs()`` returns the entire
permitted inference input.  This is a compound-query study, not raw-prefix NLP.

Canonical splits are ``train``, ``dev``, ``test_seen``, ``test_held_pairs``,
``test_held_layouts``, and ``test_joint``.  Each has an independent RNG namespace.
Held-pair base queries satisfy (q0 + 3*q1) % 5 == 0.  TRAIN also excludes the
reverse of every held pair, so reversal counterfactuals cannot leak back into
the training ordered-pair set.  Held layouts are combinations of familiar
words, clause directions, clause order, and connectors; no token is held out.

The fixed 5% auxiliary-label policy selects exactly one position in each block
of 20 training histories.  Thus 2,700 * 32 histories contain exactly 4,320
eligible histories, independently of architecture and supervision arm.  The
0%, 5%, and 100% masks are nested.  All randomness uses local, domain-separated
Python RNGs and never consumes a model's Python or Torch RNG state.

Primary family views, in order: base, query_reverse, selected_value_change,
unrelated_value_change, prefix_permute.  All non-base changes are guaranteed
effective, with the required target invariances checked by an independent
token-query oracle.  Aggregate targets are secondary: sum(values) modulo 8.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import random
from typing import Any, Iterable

import torch


N_KEYS = 16
N_VALUES = 8
MAX_QUERY_LENGTH = 64
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
VOCABULARY = (
    "<pad>", "<bos>", "<eos>", "please", "give", "report", "first",
    "second", "and", ";", ".", *tuple(f"k{i}" for i in range(N_KEYS)),
)
TOKEN_TO_ID = {word: index for index, word in enumerate(VOCABULARY)}
VOCAB_SIZE = len(VOCABULARY)
KEY_TOKEN_START = TOKEN_TO_ID["k0"]

# Layout bits: wrapper, per-clause key/role order, clause presentation order,
# and connector.  Atomic patterns occur on both sides of this partition.
HELD_LAYOUT_IDS = (3, 6, 9, 12)
TRAIN_LAYOUT_IDS = tuple(i for i in range(16) if i not in HELD_LAYOUT_IDS)
FAMILY_VIEWS = (
    "base", "query_reverse", "selected_value_change",
    "unrelated_value_change", "prefix_permute",
)
SPLIT_NAMES = (
    "train", "dev", "test_seen", "test_held_pairs", "test_held_layouts",
    "test_joint",
)
_ALIASES = {
    "seen": "test_seen", "test": "test_seen", "heldout": "test_held_pairs",
    "held_pairs": "test_held_pairs", "heldlayout": "test_held_layouts",
    "held_layout": "test_held_layouts", "heldboth": "test_joint",
}
_HELD_PAIR_SPLITS = frozenset(("test_held_pairs", "test_joint"))
_HELD_LAYOUT_SPLITS = frozenset(("test_held_layouts", "test_joint"))


def is_held_pair(q0: int, q1: int) -> bool:
    """The original UNIFIED-020 forward ordered-pair exclusion predicate."""
    return (q0 + 3 * q1) % 5 == 0


TRAIN_PAIRS = tuple(
    (a, b) for a in range(N_KEYS) for b in range(N_KEYS)
    if a != b and not is_held_pair(a, b) and not is_held_pair(b, a)
)
HELD_PAIRS = tuple(
    (a, b) for a in range(N_KEYS) for b in range(N_KEYS)
    if a != b and is_held_pair(a, b)
)


def canonical_split(split: str) -> str:
    result = _ALIASES.get(split, split)
    if result not in SPLIT_NAMES:
        raise ValueError(f"Unknown split {split!r}; choose one of {SPLIT_NAMES}.")
    return result


def _seed(domain: str, *parts: Any) -> int:
    message = json.dumps(("COG-QUERY-SUPERVISION-021-v1", domain, *parts),
                         separators=(",", ":"), ensure_ascii=True).encode()
    return int.from_bytes(hashlib.blake2b(message, digest_size=16).digest(), "big")


def _rng(domain: str, *parts: Any) -> random.Random:
    return random.Random(_seed(domain, *parts))


def render_query(q0: int, q1: int, layout_id: int) -> tuple[int, ...]:
    """Render two semantic output roles as one ordinary closed-vocabulary query.

    This function is only part of the generator.  Model callers get its token
    output, never ``q0``, ``q1``, or ``layout_id``.
    """
    if not (0 <= q0 < N_KEYS and 0 <= q1 < N_KEYS and q0 != q1):
        raise ValueError("A query needs two distinct keys in [0, 16).")
    if not 0 <= layout_id < 16:
        raise ValueError("layout_id must be in [0, 16).")
    wrapper = "report" if layout_id & 1 else "give"
    key_first = bool(layout_id & 2)
    clauses_reversed = bool(layout_id & 4)
    connector = ";" if layout_id & 8 else "and"
    clauses = []
    for role, key in (("first", q0), ("second", q1)):
        clauses.append([f"k{key}", role] if key_first else [role, f"k{key}"])
    if clauses_reversed:
        clauses.reverse()
    words = ["<bos>", "please", wrapper, *clauses[0], connector,
             *clauses[1], ".", "<eos>"]
    ids = tuple(TOKEN_TO_ID[word] for word in words)
    if len(ids) > MAX_QUERY_LENGTH:
        raise RuntimeError("Generator query exceeds its declared length.")
    return ids + (PAD_ID,) * (MAX_QUERY_LENGTH - len(ids))


def decode_query(tokens: Iterable[int]) -> str:
    """Readable query, for audit only; ignores padding and boundary markers."""
    words = []
    for token in tokens:
        value = int(token)
        if not 0 <= value < VOCAB_SIZE:
            raise ValueError("Query token is outside the closed vocabulary.")
        if value not in (PAD_ID, BOS_ID, EOS_ID):
            words.append(VOCABULARY[value])
    return " ".join(words)


def parse_query_oracle(tokens: Iterable[int]) -> tuple[int, int]:
    """Independent semantic role parser; no generator layout/targets needed.

    The two role words each have exactly one immediately adjacent key.  This
    algorithm does not depend on the order in which the clauses are written.
    It is an evaluation/generator diagnostic and must never be a model input.
    """
    ids = [int(t) for t in tokens]
    if len(ids) != MAX_QUERY_LENGTH:
        raise ValueError("Oracle expects the complete padded query.")
    if any(t < 0 or t >= VOCAB_SIZE for t in ids):
        raise ValueError("Out-of-vocabulary token.")
    if ids[0] != BOS_ID or ids.count(EOS_ID) != 1:
        raise ValueError("Query boundary markers are invalid.")
    end = ids.index(EOS_ID)
    if any(t != PAD_ID for t in ids[end + 1:]) or PAD_ID in ids[:end]:
        raise ValueError("Padding must follow EOS exclusively.")
    result = []
    for role in ("first", "second"):
        role_id = TOKEN_TO_ID[role]
        positions = [i for i, t in enumerate(ids[:end]) if t == role_id]
        if len(positions) != 1:
            raise ValueError("Each output role must appear exactly once.")
        i = positions[0]
        neighbors = [ids[j] for j in (i - 1, i + 1) if 0 <= j < end]
        keys = [t - KEY_TOKEN_START for t in neighbors
                if KEY_TOKEN_START <= t < KEY_TOKEN_START + N_KEYS]
        if len(keys) != 1:
            raise ValueError("A role must have one unambiguous adjacent key.")
        result.append(keys[0])
    if result[0] == result[1]:
        raise ValueError("The two requested keys must differ.")
    return result[0], result[1]


def label_eligible(data_seed: int, history_index: int) -> bool:
    """Architecture-independent exact-5% membership; no sample features used."""
    if history_index < 0:
        raise ValueError("history_index must be nonnegative.")
    block, offset = divmod(history_index, 20)
    chosen = _seed("label-position", int(data_seed), block) % 20
    return offset == chosen


def label_membership(data_seed: int, history_index: int, fraction: float) -> bool:
    if fraction == 0.0:
        return False
    if fraction == 1.0:
        return True
    if fraction == 0.05:
        return label_eligible(data_seed, history_index)
    raise ValueError("This frozen study supports label fractions 0, 0.05, and 1.")


@dataclass(frozen=True)
class _Record:
    k: tuple[int, ...]
    v: tuple[int, ...]
    tokens: tuple[int, ...]
    values: tuple[int, int]
    contributors: tuple[int, int]
    family_id: str
    layout_id: int


def _record(data_seed: int, history_index: int, n_records: int,
            split: str, view_index: int = 0) -> _Record:
    if not 3 <= n_records <= N_KEYS:
        raise ValueError("n_records must be in [3, 16], including a distractor.")
    if history_index < 0 or not 0 <= view_index < len(FAMILY_VIEWS):
        raise ValueError("History/view index is outside the supported range.")
    split = canonical_split(split)
    g = _rng("history", int(data_seed), split, int(history_index), n_records)
    pair_pool = HELD_PAIRS if split in _HELD_PAIR_SPLITS else TRAIN_PAIRS
    q0, q1 = g.choice(pair_pool)
    remaining = [i for i in range(N_KEYS) if i not in (q0, q1)]
    keys = [q0, q1, *g.sample(remaining, n_records - 2)]
    g.shuffle(keys)
    values = [g.randrange(N_VALUES) for _ in range(n_records)]
    first, second = keys.index(q0), keys.index(q1)
    values[first] = g.randrange(N_VALUES)
    values[second] = g.choice([v for v in range(N_VALUES) if v != values[first]])
    layouts = HELD_LAYOUT_IDS if split in _HELD_LAYOUT_SPLITS else TRAIN_LAYOUT_IDS
    layout = g.choice(layouts)
    family_id = f"{split}:{int(data_seed)}:{n_records}:{history_index}"
    mutation = _rng("counterfactual", int(data_seed), split, int(history_index), n_records)

    if view_index == 1:
        q0, q1 = q1, q0
    elif view_index == 2:
        # A third value makes the change real while retaining unequal answers.
        values[first] = mutation.choice([v for v in range(N_VALUES)
                                         if v not in (values[first], values[second])])
    elif view_index == 3:
        other = mutation.choice([i for i in range(n_records) if i not in (first, second)])
        values[other] = (values[other] + mutation.randrange(1, N_VALUES)) % N_VALUES
    elif view_index == 4:
        permutation = list(range(n_records))
        mutation.shuffle(permutation)
        if permutation == list(range(n_records)):
            permutation = permutation[1:] + permutation[:1]
        keys = [keys[i] for i in permutation]
        values = [values[i] for i in permutation]

    contributors = (keys.index(q0), keys.index(q1))
    answers = (values[contributors[0]], values[contributors[1]])
    return _Record(tuple(keys), tuple(values), render_query(q0, q1, layout),
                   answers, contributors, family_id, layout)


@dataclass(frozen=True)
class Batch:
    k: torch.Tensor
    v: torch.Tensor
    tokens: torch.Tensor
    values: torch.Tensor
    contributors: torch.Tensor
    label_mask: torch.Tensor
    # These two audit-only fields must not be passed to a model.
    family_ids: tuple[str, ...] = ()
    layout_ids: tuple[int, ...] = ()

    def to(self, device: str | torch.device) -> "Batch":
        return replace(self, **{name: getattr(self, name).to(device)
                                for name in ("k", "v", "tokens", "values",
                                             "contributors", "label_mask")})

    @property
    def aggregate(self) -> torch.Tensor:
        return self.values.sum(dim=-1) % N_VALUES

    @property
    def lengths(self) -> torch.Tensor:
        return (self.tokens != PAD_ID).sum(dim=-1)

    def model_inputs(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The only permitted model arguments; intentionally excludes targets."""
        return self.k, self.v, self.tokens


def _tensor_batch(records: list[_Record], labels: list[bool],
                  device: str | torch.device) -> Batch:
    return Batch(
        k=torch.tensor([r.k for r in records], dtype=torch.long, device=device),
        v=torch.tensor([r.v for r in records], dtype=torch.long, device=device),
        tokens=torch.tensor([r.tokens for r in records], dtype=torch.long, device=device),
        values=torch.tensor([r.values for r in records], dtype=torch.long, device=device),
        contributors=torch.tensor([r.contributors for r in records], dtype=torch.long, device=device),
        label_mask=torch.tensor(labels, dtype=torch.bool, device=device),
        family_ids=tuple(r.family_id for r in records),
        layout_ids=tuple(r.layout_id for r in records),
    )


def make_batch(data_seed: int, step: int, batch_size: int = 32,
               n_records: int = 8, split: str = "train",
               label_fraction: float = 0.05,
               device: str | torch.device = "cpu") -> Batch:
    """One deterministic batch; ``step`` is zero-based and independent of model.

    The global history index is ``step * batch_size + row``.  Keep batch_size
    fixed during the declared run so continuation preserves the exposure tape.
    Non-training splits never enable auxiliary training labels.
    """
    if step < 0 or batch_size < 1:
        raise ValueError("step must be nonnegative and batch_size positive.")
    if label_fraction not in (0.0, 0.05, 1.0):
        raise ValueError("label_fraction must be 0, 0.05, or 1.")
    split = canonical_split(split)
    start = step * batch_size
    indices = range(start, start + batch_size)
    records = [_record(data_seed, i, n_records, split) for i in indices]
    labels = [split == "train" and label_membership(data_seed, i, label_fraction)
              for i in indices]
    return _tensor_batch(records, labels, device)


def make_family_batch(seed: int, batch_size: int, n_records: int,
                      split: str, view_index: int,
                      device: str | torch.device = "cpu") -> Batch:
    """Aligned family view; reuse seed/size/load/split across all five views.

    For multiple chunks, use a separately recorded seed per chunk.  All target
    indices are recomputed after prefix permutation.  label_mask is always off.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    records = [_record(seed, i, n_records, split, view_index)
               for i in range(batch_size)]
    return _tensor_batch(records, [False] * batch_size, device)


def oracle_from_inputs(k: torch.Tensor, v: torch.Tensor,
                       tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact diagnostic values/contributors derived from inference inputs alone.

    No model is called, and no Batch target or hidden generator object is read.
    This must be used only by the data contract tests or evaluation diagnostics.
    """
    if k.ndim != 2 or v.shape != k.shape or tokens.shape != (k.shape[0], MAX_QUERY_LENGTH):
        raise ValueError("Oracle input shapes violate the data contract.")
    answers, contributors = [], []
    for keys, vals, query in zip(k.detach().cpu().tolist(), v.detach().cpu().tolist(),
                                 tokens.detach().cpu().tolist()):
        if len(set(keys)) != len(keys) or any(x < 0 or x >= N_KEYS for x in keys):
            raise ValueError("Prefix keys must be unique and in [0, 16).")
        if any(x < 0 or x >= N_VALUES for x in vals):
            raise ValueError("Prefix values must be in [0, 8).")
        q0, q1 = parse_query_oracle(query)
        if q0 not in keys or q1 not in keys:
            raise ValueError("A requested key is absent from the prefix.")
        ix = (keys.index(q0), keys.index(q1))
        contributors.append(ix)
        answers.append((vals[ix[0]], vals[ix[1]]))
    return (torch.tensor(answers, dtype=torch.long, device=k.device),
            torch.tensor(contributors, dtype=torch.long, device=k.device))


def _record_input_bytes(record: _Record) -> bytes:
    # Fixed-width members, with a length prefix; no targets/IDs/layout metadata.
    return bytes((len(record.k), *record.k, *record.v, *record.tokens))


def input_digest(batch: Batch) -> str:
    """Canonical SHA-256 over permitted inputs, independent of labels/device."""
    digest = hashlib.sha256()
    for keys, vals, tokens in zip(batch.k.detach().cpu().tolist(),
                                 batch.v.detach().cpu().tolist(),
                                 batch.tokens.detach().cpu().tolist()):
        digest.update(bytes((len(keys), *keys, *vals, *tokens)))
    return digest.hexdigest()


def audit_exposure(data_seed: int, steps: int = 2700, batch_size: int = 32,
                   n_records: int = 8, split: str = "train",
                   label_fraction: float = 0.05) -> dict[str, Any]:
    """Model-free full exposure/uniqueness accounting, suitable for a manifest.

    Uniqueness is checked on actual serialized inference inputs, not merely on
    RNG seeds or sample IDs.  Returned target and label digests are separate.
    This does not run neural forward/backward passes or access old holdouts.
    """
    if steps < 1 or batch_size < 1:
        raise ValueError("steps and batch_size must be positive.")
    if label_fraction not in (0.0, 0.05, 1.0):
        raise ValueError("label_fraction must be 0, 0.05, or 1.")
    split = canonical_split(split)
    tape, target_tape, label_tape = (hashlib.sha256() for _ in range(3))
    seen: set[bytes] = set()
    duplicate_count = eligible_count = token_count = 0
    seen_tokens: set[int] = set()
    pair_set: set[tuple[int, int]] = set()
    layout_set: set[int] = set()
    for i in range(steps * batch_size):
        record = _record(data_seed, i, n_records, split)
        encoded = _record_input_bytes(record)
        fingerprint = hashlib.sha256(encoded).digest()
        duplicate_count += fingerprint in seen
        seen.add(fingerprint)
        tape.update(encoded)
        target_tape.update(bytes((*record.values, *record.contributors)))
        eligible = split == "train" and label_membership(data_seed, i, label_fraction)
        eligible_count += eligible
        label_tape.update(bytes((int(eligible),)))
        token_count += sum(token != PAD_ID for token in record.tokens)
        seen_tokens.update(record.tokens)
        pair_set.add(parse_query_oracle(record.tokens))
        layout_set.add(record.layout_id)
    return {
        "schema": "cog_query_supervision_021.exposure.v1",
        "data_seed": int(data_seed), "split": split, "steps": steps,
        "batch_size": batch_size, "n_records": n_records,
        "history_presentations": steps * batch_size,
        "unique_input_histories": len(seen), "duplicate_input_histories": duplicate_count,
        "nonpadding_query_tokens": token_count,
        "packed_record_presentations": steps * batch_size * n_records,
        "label_fraction": label_fraction, "eligible_histories": eligible_count,
        "contributor_labels": 2 * eligible_count,
        "input_sha256": tape.hexdigest(), "target_sha256": target_tape.hexdigest(),
        "label_sha256": label_tape.hexdigest(),
        "token_ids_seen": sorted(seen_tokens), "layout_ids_seen": sorted(layout_set),
        "ordered_pair_count": len(pair_set),
        "forward_held_pairs_present": sum(is_held_pair(*pair) for pair in pair_set),
        "reverse_held_pairs_present": sum(is_held_pair(*pair[::-1]) for pair in pair_set),
    }


def audit_split_overlap(seed: int, size: int = 256,
                        n_records: int = 8) -> dict[str, Any]:
    """Check actual fresh panels for input collisions and pair/layout leakage."""
    if size < 1:
        raise ValueError("size must be positive.")
    fingerprints = {}
    split_pairs = {}
    split_layouts = {}
    for split in SPLIT_NAMES:
        records = [_record(seed, i, n_records, split) for i in range(size)]
        fingerprints[split] = {hashlib.sha256(_record_input_bytes(r)).hexdigest() for r in records}
        split_pairs[split] = {parse_query_oracle(r.tokens) for r in records}
        split_layouts[split] = {r.layout_id for r in records}
    collisions = {
        f"{a}:{b}": len(fingerprints[a] & fingerprints[b])
        for index, a in enumerate(SPLIT_NAMES) for b in SPLIT_NAMES[index + 1:]
    }
    return {
        "schema": "cog_query_supervision_021.splits.v1", "seed": int(seed),
        "families_per_split": size, "n_records": n_records,
        "input_collisions_between_splits": collisions,
        "held_pair_training_overlap": {
            split: len({p for pair in split_pairs[split] for p in (pair, pair[::-1])}
                       & set(TRAIN_PAIRS)) for split in sorted(_HELD_PAIR_SPLITS)
        },
        "held_layout_training_overlap": {
            split: len(split_layouts[split] & set(TRAIN_LAYOUT_IDS))
            for split in sorted(_HELD_LAYOUT_SPLITS)
        },
        "held_token_training_overlap_expected": "All token IDs are shared, by design.",
    }


def data_contract() -> dict[str, Any]:
    """A JSON-serializable disclosure of the frozen data interface and priors."""
    train_tokens = {token for layout in TRAIN_LAYOUT_IDS for key in range(N_KEYS)
                    for token in render_query(key, (key + 1) % N_KEYS, layout)}
    test_tokens = {token for layout in HELD_LAYOUT_IDS for key in range(N_KEYS)
                   for token in render_query(key, (key + 1) % N_KEYS, layout)}
    return {
        "schema": "cog_query_supervision_021.data_contract.v1",
        "model_inputs": ["k", "v", "tokens"],
        "training_auxiliary_only": ["contributors", "label_mask"],
        "targets": ["values", "aggregate"],
        "packed_prefix_is_supplied": True,
        "parsed_query_components_are_supplied": False,
        "vocabulary": list(VOCABULARY), "max_query_length": MAX_QUERY_LENGTH,
        "split_names": list(SPLIT_NAMES), "family_views": list(FAMILY_VIEWS),
        "train_pair_count": len(TRAIN_PAIRS), "held_base_pair_count": len(HELD_PAIRS),
        "pair_holdout_rule": "(q0 + 3*q1) % 5 == 0; TRAIN excludes both directions",
        "train_layout_ids": list(TRAIN_LAYOUT_IDS), "held_layout_ids": list(HELD_LAYOUT_IDS),
        "unseen_test_token_ids": sorted(test_tokens - train_tokens),
        "mask_rule": "one hash-selected training-history position per consecutive block of 20",
        "expected_5percent_histories_at_2700x32": 4320,
        "scope": "synthetic tokenized compound queries over a supplied packed prefix",
    }
