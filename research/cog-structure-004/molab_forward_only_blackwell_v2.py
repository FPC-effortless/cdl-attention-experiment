# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo", "pyarrow>=21"]
# ///
"""Public-input-only, bounded COG numerical diagnostic for MoLab Blackwell."""
import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _(mo):
    mo.md("""# COG-STRUCTURE-004 — compiled forward, original eager backward

This notebook retrieves pinned public research source and the official WikiText
validation parquet. It regenerates the exact 60-document fixture and verifies
its published checksum before any GPU computation. It uses no private archive,
checkpoint, decryption key, or account credential.

The Native COG architecture, fresh initialization, seed 9301, batch 4, context
2048 bytes, AdamW configuration and numerical tolerances remain frozen.
Only the frozen affine forward is compiled, with the precision control. The
original backward callable and outer scalar/paired autograd remain eager.
Strict deterministic execution applies before CUDA. The fresh native diagnostic
and two exact real-capture replays must pass before the unchanged five-arm gate.
Execution is limited to 20 minutes. Blackwell evidence is supplemental; this
does not qualify the original T4 execution or start full training.
""")
    return


@app.cell
def _(mo):
    run_public_button = mo.ui.run_button(label="Run forward-only execution diagnostic")
    run_public_button
    return (run_public_button,)


@app.cell
def _():
    def run_public_experiment(source_commit, execution_wrapper_commit, wall_seconds=1200):
        """Fetch public inputs, run in the foreground, and return fresh evidence."""
        import hashlib
        import importlib.util
        import io
        import json
        import os
        from pathlib import Path
        import re
        import signal
        import subprocess
        import sys
        import tempfile
        import time
        import urllib.error
        import urllib.request
        import zipfile

        base_commit = "21f6b21bd031d5aff58ab6c9a16724047d8a88a5"
        revision = "b08601e04326c79dfdd32d625aee71d232d685c3"
        corpus_sha = "002f9dcb30fb812c98673b1d2430ce22203f72239004359d4d8c40a9f4fc37ca"
        parquet_sha = "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"
        parquet_name = "validation-00000-of-00001.parquet"
        parquet_url = ("https://huggingface.co/datasets/Salesforce/wikitext/resolve/"
                       + revision + "/wikitext-103-raw-v1/" + parquet_name)
        new_sources = {
            "research/cog-structure-004/native_isolation.py": "822a910ca0b41578da02047e605abeca5b0680d655af21366cd923b9973e65b6",
            "research/cog-structure-004/scan_oracle.py": "7da38372c4ccb8527fd99a5b1f2d412d1d6c5a81c12357179cbc88e17e8a805e",
            "research/cog-structure-004/tensor_capture.py": "ce41373e6af443ea75c368cece6e2bd6ad0de0df18e192e70e6c334bdd5b8a33",
            "research/cog-structure-004/run_diagnostic.py": "8cbf6c87b28104f3da220f44ce9cfd36fd5af18453fa389697dde6efc9b2418e",
            "research/cog-structure-004/qualify_compiler.py": "14bc4d912f30c3a82aed6c1f903d0789e5594de394324728811eb683a3d6e73d",
        }
        execution_sources = {'research/cog-structure-004/forward_only_policy.py': '233c131fd044e598f379f5e5198ffc79a30b4f429ad0d0686463e06cec69585f', 'research/cog-structure-004/forward_only_worker.py': '94646dec0ff5fc6a22a597ab5cae568a88eb070d357776f552d2bb9973fef86b', 'research/cog-structure-004/forward_only_campaign.py': 'ed23206677178b3213f7cc47f0e1b68bcec467802ba604cbbcb73e53fb4b2d2b'}
        base_sources = {
            "research/cog-structure-003/preflight.py": "3aa7149129b68e0c1cb7b670a92ef2a98182c4581812f05ab1cba020e8d48e10",
            "research/cog-structure-002/runtime.py": "65a659058ab74a33dc27f54b0b46149365cf1bbf9949cb0c4dc6ae90f544db3d",
            "research/cog-structure-001/structure.py": "86c668d62ce1aec114650f12b1db6819f9f497c85bc9c34cd7023992465f1106",
            "research/cog-lm-context-002-paired/tri_parent.py": "954590745aae2ed3f0305af002850b24b2f384256aa9c0d1ec09b4b2f686ce24",
            "research/cog-lm-context-002-paired/pack.py": "e712a59677d905e7983be2ab8117617292eaabb316df60b324a79d7f5d88d08e",
            "research/cog-lm-context-002-paired/WIKITEXT_MANIFEST.json": "805c55dd790cd5a64a497f740a2e9b95b2b77f117e2865f5dce613d863d1de1d",
        }
        receipt = {
            "schema_version": 1, "status": "setup_failed", "stage": "configuration",
            "scope": "public-input supplemental Blackwell numerical diagnostic",
            "source_commit": source_commit, "public_base_commit": base_commit,
            "execution_wrapper_commit": execution_wrapper_commit,
            "policy": "affine_forward_no_contraction_eager_backward",
            "strict_deterministic_algorithms_requested": True,
            "corpus_revision": revision, "corpus_sha256": corpus_sha,
            "private_input_used": False, "credentials_used": False,
            "hardware_scope": "secondary_blackwell", "original_t4_reproduction": False,
            "qualification_passed": False, "full_training_started": False,
            "execution_wall_seconds": wall_seconds, "setup_wall_seconds": 300,
            "downloaded_inputs": {}, "torch_installation_performed": False,
        }
        if not isinstance(source_commit, str) or re.fullmatch(r"[0-9a-f]{40}", source_commit) is None:
            receipt["error_kind"] = "unpublished_source_commit"
            return {"receipt": receipt, "evidence": None}
        if not isinstance(execution_wrapper_commit, str) or re.fullmatch(r"[0-9a-f]{40}", execution_wrapper_commit) is None:
            receipt["error_kind"] = "unpublished_execution_wrapper_commit"
            return {"receipt": receipt, "evidence": None}
        if type(wall_seconds) is not int or not 1 <= wall_seconds <= 1200:
            receipt["error_kind"] = "invalid_wall_budget"
            return {"receipt": receipt, "evidence": None}

        started = time.monotonic()
        setup_deadline = started + 300
        evidence_bytes = None
        with tempfile.TemporaryDirectory(prefix="cog-public-input-", dir="/tmp") as temporary:
            root = Path(temporary)
            output = root / "output"
            stdout_path = root / "PUBLIC_WRAPPER_STDOUT.log"
            stderr_path = root / "PUBLIC_WRAPPER_STDERR.log"
            dependency_log = root / "PUBLIC_DEPENDENCY_SETUP.log"
            process = None

            def sha(path):
                with path.open("rb") as handle:
                    return hashlib.file_digest(handle, "sha256").hexdigest()

            def fetch(url, relative, expected, byte_limit):
                remaining = setup_deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Public input setup budget exhausted")
                destination = root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                # No cookies, credentials, auth headers, or local private files.
                with urllib.request.urlopen(url, timeout=min(30, remaining)) as response:
                    content = response.read(byte_limit + 1)
                if len(content) > byte_limit:
                    raise ValueError("Public input size limit exceeded")
                actual = hashlib.sha256(content).hexdigest()
                if actual != expected:
                    raise ValueError("Pinned public input checksum mismatch")
                destination.write_bytes(content)
                receipt["downloaded_inputs"][relative] = {
                    "url": url, "sha256": actual, "bytes": len(content), "verified": True,
                }
                return destination

            try:
                receipt["stage"] = "public_source_download"
                for commit, sources in ((source_commit, new_sources), (base_commit, base_sources),
                                        (execution_wrapper_commit, execution_sources)):
                    for relative, expected in sources.items():
                        url = ("https://raw.githubusercontent.com/FPC-effortless/"
                               "cdl-attention-experiment/" + commit + "/" + relative)
                        fetch(url, relative, expected, 2 * 1024 * 1024)
                receipt["stage"] = "public_validation_download"
                raw = root / "public_validation"
                raw.mkdir()
                fetch(parquet_url, "public_validation/" + parquet_name, parquet_sha, 16 * 1024 * 1024)

                receipt["stage"] = "public_manifest_verification"
                manifest_path = root / "research/cog-lm-context-002-paired/WIKITEXT_MANIFEST.json"
                manifest = json.loads(manifest_path.read_text())
                if (manifest["source_revision"] != revision
                        or manifest["dev"]["sha256"] != corpus_sha
                        or manifest["dev"]["saved_articles"] != 60
                        or manifest["input_files"][parquet_name]["sha256"] != parquet_sha
                        or manifest["input_files"][parquet_name]["url"] != parquet_url):
                    raise ValueError("Public manifest does not match the frozen inputs")

                receipt["stage"] = "pyarrow_availability"
                if importlib.util.find_spec("pyarrow") is None:
                    remaining = setup_deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("Public input setup budget exhausted")
                    # Only the public parquet reader may be installed. Torch is untouched.
                    dependency_env = dict(os.environ)
                    dependency_env.pop("PIP_INDEX_URL", None)
                    dependency_env.pop("PIP_EXTRA_INDEX_URL", None)
                    dependency_env["PIP_CONFIG_FILE"] = os.devnull
                    with dependency_log.open("wb") as dep_log:
                        subprocess.run([sys.executable, "-m", "pip", "--disable-pip-version-check",
                                        "install", "--quiet", "--no-deps", "--index-url",
                                        "https://pypi.org/simple", "pyarrow>=21"],
                                       stdout=dep_log, stderr=subprocess.STDOUT,
                                       env=dependency_env, timeout=min(120, remaining), check=True)
                    receipt["pyarrow_installation_performed"] = True
                else:
                    receipt["pyarrow_installation_performed"] = False

                receipt["stage"] = "exact_public_fixture_reconstruction"
                pack_path = root / "research/cog-lm-context-002-paired/pack.py"
                spec = importlib.util.spec_from_file_location("cog_public_pack", pack_path)
                pack = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(pack)
                rawdev = list(pack.docs(pack.rows(raw, pack.SPLITS["dev"])))
                if len(rawdev) != 60:
                    raise ValueError("The frozen public validation split must have 60 documents")
                seen_title, seen_text = set(), set()
                fixture = root / "dev.jsonl"
                with fixture.open("w", encoding="utf-8", newline="\n") as handle:
                    for title, text in rawdev:
                        title_id, text_id = pack.hx(pack.norm(title)), pack.hx(pack.norm(text))
                        if title_id in seen_title or text_id in seen_text:
                            continue
                        seen_title.add(title_id)
                        seen_text.add(text_id)
                        handle.write(json.dumps({"id": "wiki:" + title_id, "text": text},
                                                ensure_ascii=False, separators=(",", ":")) + "\n")
                if len(seen_title) != 60 or sha(fixture) != corpus_sha:
                    raise ValueError("Regenerated public fixture differs from the frozen fixture")
                receipt["fixture"] = {"sha256": sha(fixture), "bytes": fixture.stat().st_size,
                                      "documents": len(seen_title), "verified": True}
                receipt["setup_elapsed_seconds"] = time.monotonic() - started
                if time.monotonic() > setup_deadline:
                    raise TimeoutError("Public input setup budget exhausted")

                receipt["stage"] = "bounded_gpu_diagnostic"
                environment = dict(os.environ)
                environment["TMPDIR"] = str(root)
                environment["PYTHONDONTWRITEBYTECODE"] = "1"
                for variable, name in (("TRITON_CACHE_DIR", "triton-cache"),
                                       ("TORCHINDUCTOR_CACHE_DIR", "inductor-cache"),
                                       ("TORCH_COMPILE_DEBUG_DIR", "compile-debug"),
                                       ("CUDA_CACHE_PATH", "cuda-cache"),
                                       ("XDG_CACHE_HOME", "xdg-cache")):
                    environment[variable] = str(root / name)
                command = [sys.executable, str(root / "research/cog-structure-004/forward_only_campaign.py"),
                           "--validation-jsonl", str(fixture), "--output-dir", str(output),
                           "--wall-seconds", str(wall_seconds), "--secondary-blackwell"]
                execution_start = time.monotonic()
                with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
                    process = subprocess.Popen(command, cwd=root, env=environment,
                                               stdout=stdout, stderr=stderr, process_group=0)
                    try:
                        process.wait(timeout=wall_seconds)
                        receipt["timed_out"] = False
                    except subprocess.TimeoutExpired:
                        receipt["timed_out"] = True
                    finally:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait()
                receipt["execution_elapsed_seconds"] = time.monotonic() - execution_start
                receipt["returncode"] = process.returncode
                receipt["status"] = ("diagnostic_complete" if process.returncode == 0
                                     and not receipt["timed_out"] else "diagnostic_failed")
                receipt["stage"] = "evidence_packaging"
            except BaseException as error:
                receipt["error_kind"] = type(error).__name__
                if isinstance(error, urllib.error.HTTPError):
                    receipt["http_status"] = error.code
            finally:
                if process is not None:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                receipt["total_elapsed_seconds"] = time.monotonic() - started
                # Only new outputs from this public-input run are exported.
                files = []
                if output.is_dir() and not output.is_symlink():
                    for path in sorted(output.iterdir()):
                        if path.is_file() and not path.is_symlink():
                            files.append((path.name, path))
                for path in (stdout_path, stderr_path, dependency_log):
                    if path.is_file():
                        files.append((path.name, path))
                receipt["files"] = {name: sha(path) for name, path in files}
                if sum(path.stat().st_size for _, path in files) > 512 * 1024 * 1024:
                    receipt["evidence_limit_exceeded"] = True
                    files = [(name, path) for name, path in files if path.suffix in (".json", ".log")]
                receipt["exported_files"] = {name: sha(path) for name, path in files}
                buffer = io.BytesIO()
                with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
                    for name, path in files:
                        archive.write(path, arcname=name)
                    archive.writestr("PUBLIC_INPUT_WRAPPER_RECEIPT.json",
                                     json.dumps(receipt, indent=2, allow_nan=False) + "\n")
                evidence_bytes = buffer.getvalue()
        # Ordinary unwinding removes all temporary source, dataset and evidence files.
        receipt["ordinary_temporary_cleanup_completed"] = True
        return {"receipt": receipt, "evidence": evidence_bytes}

    return (run_public_experiment,)


@app.cell
def _(mo, run_public_button, run_public_experiment):
    mo.stop(not run_public_button.value)
    _result = run_public_experiment("1e97984a112f8136d1fb11c92b88c87816577b70",
                                    "1e04d30f568392924c945b3da2646fa8a187c2b7")
    _receipt = _result["receipt"]
    _status = _receipt["status"]
    _message = "Status: **" + _status + "**. Stage: " + _receipt["stage"] + "."
    if "error_kind" in _receipt:
        _message += " Error category: " + _receipt["error_kind"] + "."
    if "http_status" in _receipt:
        _message += " HTTP status: " + str(_receipt["http_status"]) + "."
    _displays = [mo.md(_message)]
    if _result["evidence"] is not None:
        _displays.append(mo.download(data=_result["evidence"],
                                    filename="COG_STRUCTURE004_forward_only_blackwell_evidence.zip",
                                    mimetype="application/zip", label="Download forward-only evidence"))
    mo.vstack(_displays)
    return


if __name__ == "__main__":
    app.run()
