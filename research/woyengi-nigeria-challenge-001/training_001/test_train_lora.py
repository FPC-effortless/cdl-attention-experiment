"""Small synthetic engineering checks. No pretrained model or GPU is loaded."""
import copy
import io
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace

import train_lora as runner


class TemplateFixture:
    """Character tokenizer imitates only the checked template boundary contract."""
    eos_token, eos_token_id = "<EOS>", 1
    all_special_tokens = ["<EOS>"]

    def apply_chat_template(self, messages, **kwargs):
        prefix = "USER:" + messages[0]["content"] + ":ASSISTANT:"
        if len(messages) == 1:
            return prefix
        return prefix + messages[-1]["content"].lstrip("\n") + self.eos_token + "\n"

    def encode(self, text, **kwargs):
        if text.endswith(self.eos_token):
            return [ord(char) + 2 for char in text[:-len(self.eos_token)]] + [1]
        return [ord(char) + 2 for char in text]


class EngineeringTests(unittest.TestCase):
    def test_exact_assistant_mask_and_unmodified_diacritics(self):
        row = {"id": "synthetic", "language": "yor", "source_group_id": "fixture",
               "prompt": "P", "target": "e\u0323\u0301"}
        record = runner.encode_assistant(TemplateFixture(), row, 512)
        n = record["prompt_tokens"]
        self.assertEqual(record["labels"][:n], [-100] * n)
        self.assertEqual(record["labels"][n:], [ord(c) + 2 for c in row["target"]] + [1])
        self.assertEqual(record["supervised_tokens"], 4)
        for target in ("\nanswer", "literal <EOS>", "<think>hidden</think>"):
            with self.assertRaises(ValueError):
                runner.encode_assistant(TemplateFixture(), {**row, "target": target}, 512)
        with self.assertRaisesRegex(ValueError, "overlength"):
            runner.encode_assistant(TemplateFixture(), row, 2)

    def test_token_prefix_merging_is_rejected(self):
        class MergingFixture(TemplateFixture):
            def encode(self, text, **kwargs):
                result = super().encode(text, **kwargs)
                return [99] + result[1:] if text.endswith(self.eos_token) else result
        with self.assertRaisesRegex(ValueError, "prefix_mismatch"):
            runner.encode_assistant(MergingFixture(), {"id": "s", "language": "eng",
                "source_group_id": "g", "prompt": "P", "target": "A"}, 512)

    def test_caps_and_checkpoint_identity_fail_closed(self):
        for changed in ({"max_sequence_tokens": 513}, {"max_optimizer_steps": 201},
                        {"max_wall_seconds": 2701}, {"max_wall_seconds": 60}):
            with self.assertRaises(ValueError):
                runner.Limits(**changed).validate()
        runner.check_identity({"recipe_sha256": "same", "data_sha256": "same"},
                              {"recipe_sha256": "same", "data_sha256": "same"})
        for wrong in ({"recipe_sha256": "changed"}, {"data_sha256": "changed"}, {}):
            with self.assertRaises(ValueError):
                runner.check_identity(wrong, {"recipe_sha256": "same", "data_sha256": "same"})
        with self.assertRaisesRegex(ValueError, "selected_cuda_device"):
            runner.check_identity({"selected_cuda_device": "cuda:0"}, {"selected_cuda_device": "cuda:1"})

    def test_supervisor_sigterm_reaps_sleeping_worker(self):
        before = signal.getsignal(signal.SIGTERM)
        command = [sys.executable, "-c", "import os,signal,time;time.sleep(0.1);os.kill(os.getppid(),signal.SIGTERM);time.sleep(30)"]
        with open(os.devnull, "w") as sink:
            result = runner.supervise(command, sink, sink, 5)
        self.assertEqual(result["stop_reason"], "supervisor_sigterm")
        self.assertIsNotNone(result["worker_returncode"])
        self.assertEqual(signal.getsignal(signal.SIGTERM), before)
        with self.assertRaises(ProcessLookupError):
            os.kill(result["worker_pid"], 0)

    def test_supervisor_error_also_reaps_sleeping_worker(self):
        from unittest.mock import patch
        real_popen = subprocess.Popen
        def interrupted_popen(*args, **kwargs):
            process = real_popen(*args, **kwargs)
            real_wait = process.wait
            calls = 0
            def wait(*wait_args, **wait_kwargs):
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise RuntimeError("fixture supervisor failure")
                return real_wait(*wait_args, **wait_kwargs)
            process.wait = wait
            return process
        with patch.object(runner.subprocess, "Popen", side_effect=interrupted_popen):
            with open(os.devnull, "w") as sink:
                result = runner.supervise([sys.executable, "-c", "import time;time.sleep(30)"], sink, sink, 5)
        self.assertEqual(result["stop_reason"], "supervisor_error")
        with self.assertRaises(ProcessLookupError):
            os.kill(result["worker_pid"], 0)

    def test_masked_shifted_loss_has_no_prompt_target_gradient(self):
        import torch
        torch.set_num_threads(1)
        logits = torch.zeros((1, 6, 8), requires_grad=True)
        labels = torch.tensor([[-100, -100, -100, 4, 5, 1]])
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 8), labels[:, 1:].reshape(-1))
        loss.backward()
        self.assertTrue(torch.equal(logits.grad[:, :2], torch.zeros_like(logits.grad[:, :2])))
        self.assertGreater(float(logits.grad[:, 2:5].abs().sum()), 0)
        self.assertEqual(float(logits.grad[:, 5].abs().sum()), 0)

    def test_tiny_architecture_resume_and_budget_rollback(self):
        import torch
        torch.set_num_threads(1)

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Embedding(16, 4)
                self.dropout = torch.nn.Dropout(0.3)
                self.head = torch.nn.Linear(4, 16)

            def forward(self, input_ids, labels, **kwargs):
                logits = self.head(self.dropout(self.embed(input_ids)))
                return SimpleNamespace(loss=torch.nn.functional.cross_entropy(
                    logits[:, :-1].reshape(-1, 16), labels[:, 1:].reshape(-1)))

        def new_parts():
            random.seed(17)
            torch.manual_seed(17)
            model = TinyModel()
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, foreach=False)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1 - 0.1 * step)
            scaler = torch.amp.GradScaler("cpu", enabled=False)
            return model, optimizer, scheduler, scaler

        rows = [{"id": "synthetic-1", "language": "eng", "input_ids": [2, 3, 4, 1],
                 "labels": [-100, -100, 4, 1], "supervised_tokens": 2},
                {"id": "synthetic-2", "language": "yor", "input_ids": [2, 5, 6, 7, 1],
                 "labels": [-100, -100, 6, 7, 1], "supervised_tokens": 3}]

        def step(parts, examples=rows):
            return runner.optimizer_group(torch, parts[0], examples, *parts[1:], torch.device("cpu"),
                                          time.monotonic() + 30, 0, use_amp=False)

        uninterrupted = new_parts()
        first = step(uninterrupted)
        self.assertEqual(first["supervised_tokens"], 5)
        saved_model = copy.deepcopy(uninterrupted[0].state_dict())
        saved = runner.training_state(torch, *uninterrupted[1:], {"optimizer_steps": 1})
        buffer = io.BytesIO()
        torch.save(saved, buffer)
        step(uninterrupted, rows[:1])
        expected = copy.deepcopy(uninterrupted[0].state_dict())

        resumed = new_parts()
        resumed[0].load_state_dict(saved_model)
        buffer.seek(0)
        loaded = torch.load(buffer, weights_only=True)
        restored = runner.restore_training_state(torch, loaded, *resumed[1:])
        self.assertEqual(restored["optimizer_steps"], 1)
        step(resumed, rows[:1])
        for key, value in resumed[0].state_dict().items():
            self.assertTrue(torch.equal(value, expected[key]), key)
        rng_before = torch.get_rng_state().clone()
        parameters_before = copy.deepcopy(resumed[0].state_dict())
        with tempfile.TemporaryDirectory() as temporary:
            journal = runner.WorkJournal(Path(temporary))
            journal.begin_group(3, rows)
            def stop_after_backward(stage, row):
                journal(stage, row)
                if stage == "completed_backward":
                    raise runner.BudgetStop("fixture_stop_after_actual_backward")
            with self.assertRaises(runner.BudgetStop):
                runner.optimizer_group(torch, resumed[0], rows, *resumed[1:], torch.device("cpu"),
                                       time.monotonic() + 30, 0, use_amp=False,
                                       attempt_callback=stop_after_backward)
            journal.finish_group("incomplete_discarded", "fixture_budget_stop")
            receipt = json.loads((Path(temporary) / "work_accounting.json").read_text())
            self.assertEqual(receipt["counts"]["started_rows"], 1)
            self.assertEqual(receipt["counts"]["completed_forward_input_tokens"], 4)
            self.assertEqual(receipt["counts"]["completed_backward_supervised_tokens"], 2)
            self.assertEqual(len(receipt["incomplete_groups"]), 1)
            self.assertTrue(receipt["counts_are_lower_bounds"])
        self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))
        for key, value in resumed[0].state_dict().items():
            self.assertTrue(torch.equal(value, parameters_before[key]), key)
        self.assertTrue(all(parameter.grad is None for parameter in resumed[0].parameters()))


if __name__ == "__main__":
    unittest.main()
