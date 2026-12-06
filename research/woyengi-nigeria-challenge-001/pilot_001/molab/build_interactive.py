"""Generate the self-contained interactive notebook from three frozen public inputs."""
import base64
import hashlib
import json
from pathlib import Path
import textwrap
import zlib

HERE = Path(__file__).resolve().parent


def build():
    import runtime
    sources = {}
    for name, digest in runtime.PilotRuntime.SOURCE_HASHES.items():
        raw = (HERE.parent / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Frozen source hash mismatch: " + name)
        sources[name] = raw.decode("utf-8")
    compile(sources["run_baseline.py"], "run_baseline.py", "exec")
    payload = json.dumps(sources, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    encoded = base64.b85encode(zlib.compress(payload, 9)).decode("ascii")
    helpers = (HERE / "runtime.py").read_text()
    if helpers.count("__PUBLIC_INPUT_PAYLOAD__") != 1:
        raise ValueError("Expected one public payload marker")
    helpers = helpers.replace("__PUBLIC_INPUT_PAYLOAD__", encoded)
    template = (HERE / "notebook_template.py").read_text()
    if template.count("    # __FOREGROUND_RUNTIME__") != 1:
        raise ValueError("Expected one runtime marker")
    notebook = template.replace("    # __FOREGROUND_RUNTIME__", textwrap.indent(helpers, "    "))
    compile(notebook, "interactive_pilot.py", "exec")
    path = HERE / "interactive_pilot.py"
    path.write_text(notebook)
    receipt = {"schema": "nigeria-molab-build-v1", "created_for_date": "2026-12-06",
               "notebook_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "runtime_sha256": hashlib.sha256((HERE / "runtime.py").read_bytes()).hexdigest(),
               "template_sha256": hashlib.sha256((HERE / "notebook_template.py").read_bytes()).hexdigest(),
               "payload_sha256": hashlib.sha256(payload).hexdigest(),
               "sources": runtime.PilotRuntime.SOURCE_HASHES,
               "contract": runtime.PilotRuntime.contract(), "provider_execution_performed": False,
               "admission_receipt_embedded": False, "credentials_embedded": False}
    (HERE / "BUILD_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"notebook_sha256": receipt["notebook_sha256"], "source_hashes_verified": True,
                      "inference_started": False}))


if __name__ == "__main__":
    build()
