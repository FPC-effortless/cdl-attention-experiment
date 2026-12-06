#!/usr/bin/env python3
"""Bounded, inference-only fixed-choice pilot; imports ML libraries only in worker.

Official APIs checked 2026-12-06:
https://huggingface.co/Qwen/Qwen3-1.7B (enable_thinking=False)
https://huggingface.co/docs/transformers/en/chat_templating
https://huggingface.co/docs/transformers/en/main_classes/text_generation
https://huggingface.co/docs/transformers/en/quantization/bitsandbytes
Greedy short classification is this pilot's protocol, not Qwen's suggested
sampling recipe. generate_total_seconds includes prefill and all generation.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import signal
import subprocess
import sys
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

LABELS = ("A", "B", "C", "D")
INVALID = "__INVALID__"
PARSER_VERSION = "single_ascii_letter_case_insensitive_v1"


def parse_label(text):
    """No substring extraction, explanations, punctuation or thinking stripping."""
    stripped = text.strip()
    return stripped.upper() if stripped in LABELS + ("a", "b", "c", "d") else None


@dataclass(frozen=True)
class Budget:
    max_examples: int = 48
    max_input_tokens: int = 1024
    max_new_tokens: int = 8
    max_total_input_tokens: int = 49152
    max_total_new_tokens: int = 384
    max_wall_seconds: float = 600
    max_errors: int = 3

    def validate(self):
        limits = {"max_examples": 2048, "max_input_tokens": 4096, "max_new_tokens": 16,
                  "max_total_input_tokens": 4194304, "max_total_new_tokens": 32768,
                  "max_wall_seconds": 3600, "max_errors": 10}
        for name, limit in limits.items():
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= limit:
                raise ValueError(f"{name} must be positive and <= {limit}")
            if name != "max_wall_seconds" and not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")

    def stop_reason(self, done, used_input, used_output, elapsed, next_input=0):
        if elapsed >= self.max_wall_seconds:
            return "walltime_budget"
        if done >= self.max_examples:
            return "example_budget"
        if used_input + next_input > self.max_total_input_tokens:
            return "total_input_token_budget"
        if used_output + self.max_new_tokens > self.max_total_new_tokens:
            return "total_output_token_budget"
        return None


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_dataset(path, expected_sha256):
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected_sha256.lower():
        raise ValueError(f"Dataset SHA256 mismatch: actual {digest}")
    rows, seen = [], set()
    for number, line in enumerate(data.decode("utf-8").splitlines(), 1):
        row = json.loads(line, object_pairs_hook=unique_keys)
        if not isinstance(row, dict):
            raise ValueError(f"Row {number}: expected object")
        for field in ("id", "language", "session_id", "source_group_id", "prompt"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"Row {number}: {field} must be a nonempty string")
        if row["id"] in seen or row.get("reference") not in LABELS:
            raise ValueError(f"Row {number}: duplicate id or non-A-D reference")
        if "label" in row and row["label"] != row["reference"]:
            raise ValueError(f"Row {number}: label/reference disagreement")
        if "choices" in row and (not isinstance(row["choices"], list) or len(row["choices"]) != 4
                                 or any(not isinstance(v, str) for v in row["choices"])):
            raise ValueError(f"Row {number}: choices must be four strings")
        rows.append(row)
        seen.add(row["id"])
    if not rows:
        raise ValueError("Empty dataset")
    return rows


def candidate_token_ids(encode, rendered_prompt, prompt_ids):
    """Require exact prompt-prefix preservation; standalone tokenization is unsafe."""
    candidates = {}
    for label in LABELS:
        combined = encode(rendered_prompt + label)
        if len(combined) != len(prompt_ids) + 1 or combined[:-1] != prompt_ids:
            return None
        candidates[label] = combined[-1]
    return candidates if len(set(candidates.values())) == 4 else None


def atomic_json(path, value):
    temporary = Path(str(path) + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def peak_process_rss_bytes():
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak if sys.platform == "darwin" else peak * 1024)
    except ImportError:
        return None


@contextmanager
def measure_forward_calls(model, synchronize, prompt_tokens):
    """Diagnostic root-model forward timing; adds synchronization/hook overhead.

    No extra forward pass. These are neither serving latency nor end-to-end TTFT.
    The first prompt-sized call is prefill; only subsequent one-token calls are
    classified as decode. Other shapes remain explicitly unclassified.
    """
    measurements, pending = [], []
    def before(module, args, kwargs):
        value = kwargs.get("input_ids")
        embedding_input = False
        if value is None:
            value = kwargs.get("inputs_embeds")
            embedding_input = value is not None
        if value is None and args:
            value = args[0]
        tokens = int(value.shape[-2 if embedding_input else -1]) if value is not None else None
        synchronize()
        pending.append((time.monotonic(), tokens))
    def after(module, args, kwargs, returned):
        synchronize()
        if not pending:
            return
        start, tokens = pending.pop()
        ordinal = len(measurements)
        phase = "prefill" if ordinal == 0 and tokens == prompt_tokens else (
            "decode_single_token" if ordinal > 0 and tokens == 1 else "other")
        measurements.append({"ordinal": ordinal, "phase": phase, "input_tokens": tokens,
                             "seconds": time.monotonic() - start, "returned_output": returned is not None})
    pre_handle = model.register_forward_pre_hook(before, with_kwargs=True)
    post_handle = None
    try:
        post_handle = model.register_forward_hook(after, with_kwargs=True, always_call=True)
        yield measurements
    finally:
        pre_handle.remove()
        if post_handle is not None:
            post_handle.remove()


def summarize_forward_timings(measurements):
    prefill = [entry for entry in measurements if entry["phase"] == "prefill"]
    decode = [entry for entry in measurements if entry["phase"] == "decode_single_token"]
    other = [entry for entry in measurements if entry["phase"] == "other"]
    return {"forward_calls": measurements,
            "prefill_forward_seconds": prefill[0]["seconds"] if prefill else None,
            "prefill_input_tokens": prefill[0]["input_tokens"] if prefill else None,
            "single_token_decode_forward_seconds": sum(entry["seconds"] for entry in decode),
            "single_token_decode_forward_calls": len(decode),
            "single_token_decode_input_tokens": sum(entry["input_tokens"] for entry in decode),
            "other_forward_seconds": sum(entry["seconds"] for entry in other),
            "other_forward_calls": len(other),
            "interpretation": "diagnostic forward timing with hook/synchronization overhead; no warmup; not serving latency or end-to-end TTFT"}


def summarize(rows, records):
    by_language = {}
    for language in sorted({row["language"] for row in rows}):
        expected = sum(row["language"] == language for row in rows)
        selected = [r for r in records if r["language"] == language]
        errors = sum(r.get("error") is not None for r in selected)
        invalid = sum(r.get("prediction") == INVALID and r.get("error") is None for r in selected)
        correct = sum(r.get("prediction") == r["reference"] for r in selected)
        supported = [r for r in selected if r.get("choice_logits", {}).get("status") == "supported"]
        choice_correct = sum(r["choice_logits"]["prediction"] == r["reference"] for r in supported)
        by_language[language] = {
            "selected_examples": expected, "completed_examples": len(selected), "errors": errors,
            "invalid_generation_outputs": invalid, "generation_correct": correct,
            "generation_accuracy_on_completed": correct / len(selected) if selected else None,
            "coverage": len(selected) / expected, "choice_scoring_supported": len(supported),
            "choice_correct": choice_correct,
            "choice_accuracy": choice_correct / len(selected) if selected and len(supported) == len(selected) else None,
        }
    return {"by_language": by_language, "completed_examples": len(records),
            "complete_selected_panel": len(records) == len(rows),
            "scope": "development pilot only; generation and restricted-choice scoring are separate"}


def worker(config):
    output = Path(config["output_dir"])
    budget = Budget(**config["budget"])
    started = config["monotonic_start"]
    if not config["allow_download"]:
        os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    device = config["device"]
    if device.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required but unavailable; no model download or CPU fallback attempted")
        torch.cuda.set_device(device)
        if config["dtype"] == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("Requested GPU does not support bfloat16")
    elif device != "cpu" or not config["allow_cpu"]:
        raise RuntimeError("CPU requires explicit --device cpu --allow-cpu")
    if device == "cpu" and (config["dtype"] != "float32" or config["quantization"] != "none"):
        raise RuntimeError("This bounded CPU path requires float32 and no quantization")
    torch.set_num_threads(config["cpu_threads"])
    torch.manual_seed(config["seed"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GenerationConfig
    versions = {}
    for package in ("torch", "transformers", "accelerate", "bitsandbytes", "safetensors", "huggingface-hub"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    environment = {"python": sys.version, "platform": platform.platform(), "packages": versions,
                   "device": device, "cuda_runtime": torch.version.cuda, "cpu_threads": torch.get_num_threads(),
                   "deterministic_algorithms": True, "tf32": False, "warmup_generations": 0}
    if device.startswith("cuda:"):
        environment["gpu_name"] = torch.cuda.get_device_name(device)
        environment["gpu_total_bytes"] = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.reset_peak_memory_stats(device)
    atomic_json(output / "environment.json", environment)
    common = {"revision": config["revision"], "local_files_only": not config["allow_download"],
              "trust_remote_code": False}
    load_start = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(config["model"], **common)
    template = tokenizer.get_chat_template()
    if not template:
        raise RuntimeError("Checkpoint has no official chat template")
    thinking_supported = "enable_thinking" in template
    if config["model"].startswith("Qwen/Qwen3-") and not thinking_supported:
        raise RuntimeError("Qwen3 template lacks expected enable_thinking control")
    dtype = getattr(torch, config["dtype"])
    model_kwargs = {**common, "torch_dtype": dtype, "device_map": {"": device},
                    "attn_implementation": "eager", "use_safetensors": True}
    if config["quantization"] == "bnb4":
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=False)
    elif config["quantization"] == "bnb8":
        model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    model = AutoModelForCausalLM.from_pretrained(config["model"], **model_kwargs).eval()
    actual_revision = getattr(model.config, "_commit_hash", None)
    if actual_revision is not None and actual_revision != config["revision"]:
        raise RuntimeError("Loaded config revision does not match pinned revision")
    if device.startswith("cuda:"):
        torch.cuda.synchronize(device)
    model_info = {"load_seconds": time.monotonic() - load_start,
                  "logical_parameter_count": int(model.num_parameters()),
                  "stored_parameter_elements": sum(p.numel() for p in model.parameters()),
                  "model_memory_footprint_bytes": int(model.get_memory_footprint()),
                  "parameter_dtypes": dict(Counter(str(p.dtype) for p in model.parameters())),
                  "model_type": model.config.model_type, "config_commit_hash": actual_revision,
                  "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest(),
                  "thinking_control": "enable_thinking=False" if thinking_supported else "not_exposed_by_template",
                  "attention_implementation": "eager", "quantization": config["quantization"],
                  "process_peak_rss_after_load_bytes": peak_process_rss_bytes(),
                  "forward_timing_protocol": "root-model pre/post hooks; CUDA synchronization at both boundaries; no extra model pass; no warmup"}
    atomic_json(output / "model_info.json", model_info)
    rows = read_dataset(config["dataset"], config["dataset_sha256"])[:budget.max_examples]
    used_input = used_output = observed_output = done = errors = 0
    stop = None
    for index, row in enumerate(rows):
        stop = budget.stop_reason(done, used_input, used_output, time.monotonic() - started)
        if stop:
            break
        record = {key: row[key] for key in ("id", "language", "session_id", "source_group_id", "reference")}
        record.update(index=index, prediction=INVALID, error=None, prompt_truncated=False,
                      raw_output=None, decoded_output=None, output_token_ids=None,
                      choice_logits={"status": "unsupported", "reason": "generation_not_completed"})
        try:
            preparation_start = time.monotonic()
            template_kwargs = {"enable_thinking": False} if thinking_supported else {}
            text = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}],
                    tokenize=False, add_generation_prompt=True, **template_kwargs)
            inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False, truncation=False)
            prompt_ids = inputs["input_ids"][0].tolist()
            record.update(prompt_tokens=len(prompt_ids), rendered_prompt=text,
                          rendered_prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                          prompt_over_limit=len(prompt_ids) > budget.max_input_tokens)
            if len(prompt_ids) > budget.max_input_tokens:
                raise ValueError("Prompt exceeds per-example input limit; rejected without truncation")
            stop = budget.stop_reason(done, used_input, used_output, time.monotonic() - started, len(prompt_ids))
            if stop:
                break
            candidates = candidate_token_ids(lambda text: tokenizer.encode(text, add_special_tokens=False), text, prompt_ids)
            inputs = inputs.to(device)
            eos = model.generation_config.eos_token_id
            pad = tokenizer.pad_token_id
            if pad is None:
                pad = eos[0] if isinstance(eos, list) else eos
            generation = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=budget.max_new_tokens,
                eos_token_id=eos, pad_token_id=pad, use_cache=True, return_dict_in_generate=True, output_logits=True)
            record["preparation_seconds"] = time.monotonic() - preparation_start
            if device.startswith("cuda:"):
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            generation_start = time.monotonic()
            used_input += len(prompt_ids)
            # Charge the full token reservation even if generate fails after doing work.
            used_output += budget.max_new_tokens
            measurements = []
            synchronize = (lambda: torch.cuda.synchronize(device)) if device.startswith("cuda:") else (lambda: None)
            try:
                with measure_forward_calls(model, synchronize, len(prompt_ids)) as measurements, torch.inference_mode():
                    generated = model.generate(**inputs, generation_config=generation,
                        max_time=max(.001, budget.max_wall_seconds - (time.monotonic() - started)))
                synchronize()
            finally:
                record["generate_total_seconds"] = time.monotonic() - generation_start
                record["diagnostic_forward_timings"] = summarize_forward_timings(measurements)
            output_ids = generated.sequences[0, len(prompt_ids):].tolist()
            observed_output += len(output_ids)
            raw = tokenizer.decode(output_ids, skip_special_tokens=False)
            clean = tokenizer.decode(output_ids, skip_special_tokens=True)
            record.update(raw_output=raw, decoded_output=clean, output_token_ids=output_ids,
                          generated_tokens=len(output_ids), prediction=parse_label(clean) or INVALID,
                          first_generation=(done == 0), hit_output_token_limit=len(output_ids) == budget.max_new_tokens)
            logits = getattr(generated, "logits", None)
            if candidates is not None and logits:
                values = logits[0][0, [candidates[label] for label in LABELS]].float().detach().cpu()
                if not torch.isfinite(values).all():
                    raise ValueError("Non-finite next-token choice logits")
                record["choice_logits"] = {"status": "supported", "token_ids": candidates,
                    "raw_logits": dict(zip(LABELS, values.tolist())),
                    "probabilities_normalized_over_choices_only": dict(zip(LABELS, values.softmax(0).tolist())),
                    "prediction": LABELS[int(values.argmax())]}
            else:
                record["choice_logits"] = {"status": "unsupported",
                    "reason": "labels_not_single_context_compatible_tokens" if candidates is None else "raw_logits_unavailable"}
            if device.startswith("cuda:"):
                record.update(gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                              gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
        except Exception as exc:
            errors += 1
            record["prediction"] = INVALID
            record["error"] = {"type": type(exc).__name__, "message": str(exc)[:1500]}
        done += 1
        record["elapsed_seconds"] = time.monotonic() - started
        record["process_peak_rss_bytes"] = peak_process_rss_bytes()
        atomic_json(output / "examples" / f"{index:06d}.json", record)
        progress = {"completed_examples": done, "errors": errors, "input_tokens": used_input,
                    "generated_tokens_observed": observed_output, "output_tokens_reserved": used_output,
                    "elapsed_seconds": time.monotonic() - started}
        atomic_json(output / "progress.json", progress)
        print(json.dumps(progress), flush=True)
        if errors >= budget.max_errors:
            stop = "error_budget"
            break
    atomic_json(output / "worker_status.json", {"status": "completed" if done == len(rows) else "stopped",
                                                "stop_reason": stop, "completed_examples": done})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-config", help=argparse.SUPPRESS)
    parser.add_argument("--model")
    parser.add_argument("--revision")
    parser.add_argument("--dataset")
    parser.add_argument("--dataset-sha256")
    parser.add_argument("--output-dir")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float16")
    parser.add_argument("--quantization", choices=("none", "bnb4", "bnb8"), default="none")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261206)
    for name, default in asdict(Budget()).items():
        parser.add_argument("--" + name.replace("_", "-"), type=float if name == "max_wall_seconds" else int, default=default)
    args = parser.parse_args()
    if args.worker_config:
        config = json.loads(Path(args.worker_config).read_text())
        try:
            worker(config)
        except Exception as exc:
            atomic_json(Path(config["output_dir"]) / "worker_status.json",
                        {"status": "failed", "error": {"type": type(exc).__name__, "message": str(exc)[:1500]}})
            raise
        return
    try:
        budget = Budget(**{name: getattr(args, name) for name in asdict(Budget())})
        budget.validate()
        if not args.model or not re.fullmatch(r"[\w.-]+/[\w.-]+", args.model):
            raise ValueError("--model must be an explicit Hugging Face owner/repository")
        if not args.revision or not re.fullmatch(r"[0-9a-f]{40}", args.revision):
            raise ValueError("--revision must be a full lowercase 40-hex commit")
        if not args.dataset_sha256 or not re.fullmatch(r"[0-9a-f]{64}", args.dataset_sha256):
            raise ValueError("--dataset-sha256 must be a full lowercase SHA256")
        if args.device != "cpu" and not re.fullmatch(r"cuda:\d+", args.device):
            raise ValueError("--device must be cpu or an explicit cuda:index")
        if args.device == "cpu" and not args.allow_cpu:
            raise ValueError("CPU requires explicit --allow-cpu")
        if not 1 <= args.cpu_threads <= 64:
            raise ValueError("--cpu-threads must be between 1 and 64")
        if not args.dataset or not args.output_dir:
            raise ValueError("--dataset and --output-dir are required")
        rows = read_dataset(args.dataset, args.dataset_sha256)[:budget.max_examples]
        output = Path(args.output_dir).resolve()
        output.mkdir(parents=True, exist_ok=False)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Runner validation failed: {exc}\n")
    (output / "examples").mkdir()
    config = vars(args).copy()
    config.update(output_dir=str(output), dataset=str(Path(args.dataset).resolve()), budget=asdict(budget),
                  started_utc=datetime.now(timezone.utc).isoformat(), monotonic_start=time.monotonic(),
                  parser_version=PARSER_VERSION, runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  selected_examples=len(rows), panel_selection="first max_examples in hashed dataset order",
                  training=False, trust_remote_code=False)
    atomic_json(output / "run_config.json", config)
    with (output / "selected_dataset.jsonl").open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    timed_out = interrupted = False
    with (output / "worker.log").open("x", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--worker-config", str(output / "run_config.json")],
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=(os.name == "posix"))
        def interrupted_signal(signum, frame):
            raise KeyboardInterrupt
        old_sigterm = signal.signal(signal.SIGTERM, interrupted_signal)
        try:
            process.wait(timeout=max(.001, budget.max_wall_seconds - (time.monotonic() - config["monotonic_start"])))
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            timed_out = isinstance(exc, subprocess.TimeoutExpired)
            interrupted = not timed_out
            try:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
            except ProcessLookupError:
                pass
            process.wait()
        finally:
            signal.signal(signal.SIGTERM, old_sigterm)
    records = [json.loads(path.read_text()) for path in sorted((output / "examples").glob("*.json"))]
    with (output / "predictions.jsonl").open("x", encoding="utf-8") as generated_file, \
         (output / "choice_predictions.jsonl").open("x", encoding="utf-8") as choice_file:
        for record in records:
            generated_file.write(json.dumps({"id": record["id"], "prediction": record["prediction"]}) + "\n")
            choice = record.get("choice_logits", {})
            choice_file.write(json.dumps({"id": record["id"], "prediction": choice.get("prediction", "__UNSUPPORTED__")}) + "\n")
    report = summarize(rows, records)
    report.update(process_exit_code=process.returncode, hard_walltime_exceeded=timed_out,
                  interrupted=interrupted,
                  elapsed_seconds=time.monotonic() - config["monotonic_start"],
                  walltime_scope="worker load + inference; supervisor termination/reaping/reporting adds small overhead")
    status = output / "worker_status.json"
    report["worker_status"] = json.loads(status.read_text()) if status.exists() else None
    atomic_json(output / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if timed_out or interrupted or process.returncode or not report["complete_selected_panel"]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
