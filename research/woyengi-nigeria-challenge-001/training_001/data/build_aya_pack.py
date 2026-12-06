#!/usr/bin/env python3
"""Acquire original Aya TRAIN rows only and build a bounded, deterministic pack.

No model weights, inference, teacher generation, test rows or demographics data.
API pages/tokenizer dependencies stay in an external cache supplied by the caller.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import time
import unicodedata
import urllib.parse
import urllib.request

REPO = "CohereLabs/aya_dataset"
REV = "f9ea04583f02a8f86404ff6c58bf75fe637df8a2"
COUNTS = {"hau": 2384, "ibo": 707, "yor": 10928, "eng": 2164}
SEED = "woyengi-aya-originals-001:20261206"
TOKENIZER_REPO = "Qwen/Qwen3-1.7B"
TOKENIZER_REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
TOKENIZER_FILES = {
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
}
BENCHMARK_SHA = "60c29ebc5a058d10e1c0aaf27cfdf648993392f73604c51a2cba7c0d10e739fd"
SOURCE_TRAIN_SHA = "51baa85043b569ba117f41516b32d1b0e4e2647fb203a08933f98a556fb1fb06"


def sha(value):
    return hashlib.sha256(value if isinstance(value, bytes) else value.encode("utf-8")).hexdigest()


def normalized(value):
    return " ".join(unicodedata.normalize("NFC", value).casefold().split())


def prompt_key(value):
    return " ".join(re.findall(r"\w+", normalized(value), flags=re.UNICODE))


def get(url):
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Woyengi-Aya-data-qualification/1.0"})
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.read(), dict(response.headers)
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def page(cache, language, offset):
    length = min(100, COUNTS[language] - offset)
    params = {"dataset": REPO, "config": "default", "split": "train", "where":
              f'"language_code" = \'{language}\' AND "annotation_type" = \'original-annotations\'',
              "offset": offset, "length": length}
    url = "https://datasets-server.huggingface.co/filter?" + urllib.parse.urlencode(params)
    path = cache / f"aya_original_{language}_{offset:05d}.json"
    meta_path = path.with_suffix(".meta.json")
    if path.exists() and meta_path.exists():
        body, meta = path.read_bytes(), json.loads(meta_path.read_text())
        if meta["url"] != url or meta["sha256"] != sha(body):
            raise ValueError("Cached response identity or bytes changed")
    else:
        body, headers = get(url)
        meta = {"url": url, "x_revision": headers.get("x-revision"), "sha256": sha(body), "bytes": len(body)}
        path.write_bytes(body)
        write_json(meta_path, meta)
    if meta["x_revision"] != REV:
        raise ValueError("API cache/main revision differs from the pinned Aya revision")
    data = json.loads(body)
    if data.get("partial") is not False or data["num_rows_total"] != COUNTS[language] or len(data["rows"]) != length:
        raise ValueError("Incomplete, changed or unexpected training page")
    records = []
    for wrapped in data["rows"]:
        row = wrapped["row"]
        if wrapped.get("truncated_cells") or row["language_code"] != language or row["annotation_type"] != "original-annotations":
            raise ValueError("Truncated or incorrect source row")
        records.append({**row, "source_row_index": wrapped["row_idx"]})
    return records, {**meta, "cache_file": path.name, "language": language, "offset": offset, "rows": length}


def contributor_audit(rows):
    result = {}
    for language in sorted(COUNTS):
        values = [row for row in rows if row.get("language_code", row.get("language")) == language]
        counter = Counter(row.get("user_id", row.get("contributor_group_id")) for row in values)
        result[language] = {"rows": len(values), "contributors": len(counter),
                            "largest_contributor_rows": max(counter.values(), default=0),
                            "largest_contributor_fraction": max(counter.values(), default=0) / len(values) if values else None}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--output-dir", default=str(Path(__file__).parent))
    args = parser.parse_args()
    out, cache = Path(args.output_dir).resolve(), Path(args.cache_dir).resolve()
    if cache.is_relative_to(out):
        raise ValueError("Raw acquisition/tokenizer cache must be outside the publishable data pack")
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("train.jsonl", "dev.jsonl", "manifest.json")):
        raise ValueError("Retained data pack already exists; refusing overwrite")
    benchmark_bytes = Path(args.benchmark).read_bytes()
    if sha(benchmark_bytes) != BENCHMARK_SHA:
        raise ValueError("Unexpected public development-panel bytes")
    benchmark = [json.loads(line) for line in benchmark_bytes.decode().splitlines()]
    blocked_prompts = {normalized(row["prompt"]) for row in benchmark}
    blocked_questions = {prompt_key(row["question"]) for row in benchmark if len(prompt_key(row["question"])) >= 20}
    for filename, expected in TOKENIZER_FILES.items():
        path = cache / filename
        if not path.exists():
            body, _ = get(f"https://huggingface.co/{TOKENIZER_REPO}/resolve/{TOKENIZER_REV}/{filename}")
            path.write_bytes(body)
        if sha(path.read_bytes()) != expected:
            raise ValueError("Tokenizer dependency SHA256 mismatch")
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(cache / "tokenizer.json"))
    work = [(language, offset) for language, count in COUNTS.items() for offset in range(0, count, 100)]
    source, receipts = [], []
    with ThreadPoolExecutor(max_workers=8) as executor:
        pending = [executor.submit(page, cache, language, offset) for language, offset in work]
        for completed, future in enumerate(as_completed(pending), 1):
            rows, receipt = future.result()
            source.extend(rows)
            receipts.append(receipt)
            if completed % 20 == 0 or completed == len(work):
                print(json.dumps({"source_pages": completed, "expected_pages": len(work), "rows_received": len(source)}), flush=True)
    source.sort(key=lambda row: row["source_row_index"])
    if len({row["source_row_index"] for row in source}) != sum(COUNTS.values()):
        raise ValueError("Duplicate or missing global source indices")
    if Counter(row["language_code"] for row in source) != Counter(COUNTS):
        raise ValueError("Actual original-human source counts differ")
    rejected = Counter()
    rejected_by_language = defaultdict(Counter)
    filtered, leakage_ids = [], []
    controls = re.compile(r"<\|[^>]*\|>|</?think>", re.IGNORECASE)
    for row in source:
        prompt, target = row.get("inputs"), row.get("targets")
        reason = None
        if not isinstance(prompt, str) or not isinstance(target, str) or not prompt.strip() or not target.strip():
            reason = "empty_or_nonstring"
        elif not row.get("user_id"):
            reason = "missing_contributor_id"
        elif controls.search(prompt) or controls.search(target):
            reason = "literal_chat_or_thinking_control"
        elif target.startswith(("\n", "\r")):
            reason = "target_leading_newline_template_risk"
        elif normalized(prompt) in blocked_prompts or any(
                question in candidate
                for candidate in (prompt_key(prompt), prompt_key(target))
                for question in blocked_questions):
            reason = "public_development_question_overlap"
            leakage_ids.append(row["source_row_index"])
        else:
            size = len(tokenizer.encode(prompt, add_special_tokens=False).ids) + len(tokenizer.encode(target, add_special_tokens=False).ids)
            if size > 480:
                reason = "raw_prompt_target_over_480_tokens"
            else:
                row["raw_token_count"] = size
        if reason:
            rejected[reason] += 1
            rejected_by_language[row["language_code"]][reason] += 1
        else:
            filtered.append(row)
    # Exact/punctuation-insensitive prompt families. Conflicting targets are
    # excluded conservatively instead of arbitrarily choosing one as truth.
    prompt_groups = defaultdict(list)
    for row in filtered:
        prompt_groups[prompt_key(row["inputs"])].append(row)
    distinct = []
    duplicate_removed = conflicting_removed = 0
    for key, group in sorted(prompt_groups.items()):
        if len({normalized(row["targets"]) for row in group}) > 1:
            conflicting_removed += len(group)
            continue
        distinct.append(min(group, key=lambda row: row["source_row_index"]))
        duplicate_removed += len(group) - 1
    # Add shared long-answer links. These are only observed text identities,
    # not inferred translations, semantic paraphrases or unavailable source IDs.
    parent = list(range(len(distinct)))
    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index
    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)
    answers = {}
    for index, row in enumerate(distinct):
        answer = normalized(row["targets"])
        if len(answer) >= 80:
            if answer in answers:
                union(index, answers[answer])
            else:
                answers[answer] = index
    groups = defaultdict(list)
    for index, row in enumerate(distinct):
        groups[find(index)].append(row)
    pools = {name: defaultdict(list) for name in ("train", "dev")}
    for group in groups.values():
        member_indices = sorted(row["source_row_index"] for row in group)
        group_id = "aya-observed-text-" + sha(REV + ":" + ",".join(map(str, member_indices)))[:24]
        split = "dev" if int(sha(SEED + ":split:" + group_id), 16) % 1000 < 100 else "train"
        for row in group:
            language = row["language_code"]
            pools[split][language].append({
                "id": f"aya-train-{row['source_row_index']:06d}-{language}", "language": language,
                "source_group_id": group_id, "prompt": row["inputs"], "target": row["targets"],
                "contributor_group_id": "aya-contributor-" + sha(row["user_id"])[:24],
                "raw_token_count": row["raw_token_count"], "source_row_index": row["source_row_index"],
                "source_repo_id": REPO, "source_revision": REV, "source_split": "train",
                "source_annotation_type": "original-annotations"})
    dev_per_language = min(60, *(len(pools["dev"][lang]) for lang in COUNTS), *(len(pools["train"][lang]) // 9 for lang in COUNTS))
    if dev_per_language < 10:
        raise ValueError("Too few qualified observed text groups for a useful balanced data pack")
    selected = {}
    for split, cap in (("train", dev_per_language * 9), ("dev", dev_per_language)):
        selected[split] = []
        for language in sorted(COUNTS):
            candidates = sorted(pools[split][language], key=lambda row: sha(SEED + ":select:" + row["id"]))
            selected[split].extend(candidates[:cap])
        selected[split].sort(key=lambda row: sha(SEED + ":order:" + row["id"]))
    for field in ("id", "source_group_id"):
        if {r[field] for r in selected["train"]} & {r[field] for r in selected["dev"]}:
            raise ValueError(f"Split overlap: {field}")
    if {normalized(r["prompt"]) for r in selected["train"]} & {normalized(r["prompt"]) for r in selected["dev"]}:
        raise ValueError("Normalized prompt overlap")
    files = {}
    for split, rows in selected.items():
        body = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows).encode()
        path = out / (split + ".jsonl")
        path.write_bytes(body)
        files[split] = {"path": path.name, "sha256": sha(body), "bytes": len(body), "rows": len(rows),
                        "by_language": dict(Counter(row["language"] for row in rows))}
    readme, _ = get(f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/README.md")
    if sha(readme) != "3ac54f63eec84100c155571945da01c7c18cd8ec97ea94639e2b94a6860e8573":
        raise ValueError("Pinned source README hash mismatch")
    (out / "AYA_SOURCE_README.md").write_bytes(readme)
    license_body, _ = get("https://www.apache.org/licenses/LICENSE-2.0.txt")
    if b"Apache License" not in license_body or b"Version 2.0" not in license_body:
        raise ValueError("Unexpected Apache licence body")
    (out / "LICENSE-APACHE-2.0.txt").write_bytes(license_body)
    audit = {"source_counts": COUNTS, "source_contributors": contributor_audit(source),
             "rejections": dict(rejected), "rejections_by_language": {lang: dict(counts) for lang, counts in rejected_by_language.items()},
             "qualified_before_dedup": dict(Counter(row["language_code"] for row in filtered)),
             "conflicting_prompt_rows_excluded": conflicting_removed, "duplicate_rows_removed": duplicate_removed,
             "qualified_pool_by_split": {split: {lang: len(values) for lang, values in groups.items()} for split, groups in pools.items()},
             "selected_contributors": {split: contributor_audit(rows) for split, rows in selected.items()},
             "contributor_groups_shared_across_train_dev": len({r["contributor_group_id"] for r in selected["train"]} & {r["contributor_group_id"] for r in selected["dev"]}),
             "public_development_overlap_source_indices": leakage_ids,
             "public_development_panel_sha256": BENCHMARK_SHA,
             "checks": {"id_disjoint": True, "observed_text_group_disjoint": True, "normalized_prompt_disjoint": True,
                        "public_development_exact_prompt_and_question_substring_overlap_in_prompt_or_target": False},
             "not_claimed": ["semantic paraphrase disjointness", "unobserved translation-family alignment", "statistical independence of selected groups", "annotator-disjoint development", "native-speaker quality certification", "absence of public pretraining contamination"]}
    write_json(out / "qualification_audit.json", audit)
    manifest = {"schema_version": "1.0", "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "purpose": "bounded original-human Nigerian-language SFT data qualification; no competitive confirmation",
                "source": {"repo_id": REPO, "revision": REV, "config": "default", "split": "train", "annotation_type": "original-annotations",
                           "source_parquet_path": "data/train-00000-of-00001.parquet", "source_parquet_lfs_sha256": SOURCE_TRAIN_SHA,
                           "full_source_parquet_downloaded": False, "api_revision_header_verified_every_page": True,
                           "source_original_rows_acquired": sum(COUNTS.values())},
                "files": files,
                "license": {"spdx": "Apache-2.0", "publisher_explicitly_permits_commercial_use": True,
                            "source_card_path": "AYA_SOURCE_README.md", "source_card_sha256": sha(readme),
                            "license_text_path": "LICENSE-APACHE-2.0.txt", "license_text_sha256": sha(license_body),
                            "attribution": "Aya Open Science Initiative contributors; Cohere Labs; see source card citation and notices."},
                "selection": {"seed": SEED, "total_per_language_cap": 600, "actual_train_per_language": dev_per_language * 9,
                              "actual_dev_per_language": dev_per_language, "oversampling": False, "source_text_modified": False,
                              "group_basis": "punctuation-insensitive exact normalized prompt identity; conservative conflicting-target exclusion; shared normalized answer >=80 characters links surviving rows",
                              "split_rule": "SHA256(seed + ':split:' + group_id) modulo1000 <100 is dev; otherwise train; select balanced capped rows within each split by a separate ID hash",
                              "scope": "only observed text families are grouped; no translation IDs or semantic alignment are available"},
                "tokenizer_prefilter": {"repo_id": TOKENIZER_REPO, "revision": TOKENIZER_REV, "file_sha256": TOKENIZER_FILES,
                                       "tokenizers_version": importlib.metadata.version("tokenizers"),
                                       "rule": "separate raw prompt+target token lengths <=480, add_special_tokens=False; no source truncation; trainer must independently enforce official templated <=512",
                                       "model_weights_loaded": False},
                "api_page_receipts": sorted(receipts, key=lambda row: (row["language"], row["offset"])),
                "qualification_audit": {"path": "qualification_audit.json", "sha256": sha((out / "qualification_audit.json").read_bytes())},
                "builder_sha256": sha(Path(__file__).read_bytes()),
                "protected_test_rows_accessed": False, "demographics_rows_accessed": False,
                "training_launched": False, "teacher_generation_used": False}
    write_json(out / "manifest.json", manifest)
    print(json.dumps({"status": "ready", "files": files, "manifest_sha256": sha((out / "manifest.json").read_bytes()),
                      "audit": audit}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
