import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full", app_title="Nigeria Challenge — interactive baseline pilot")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell(hide_code=True)
def _():
    # __FOREGROUND_RUNTIME__
    return (PilotRuntime,)


@app.cell(hide_code=True)
def _(PilotRuntime, mo):
    mo.vstack([
        mo.md("""
        # Nigeria Challenge: interactive baseline pilot

        Run the two fixed public language models on the same 48 development examples.
        This is an inference-only development check. It does not train a Woyengi model
        or establish a competitive benchmark win.

        **Before Run:** attach the free GPU through MoLab's notebook specifications
        control. Upload the root operator's admission receipt and enter its separately
        supplied SHA-256. That receipt must establish that Kaggle kernel **150011758,
        version 1** has reached a terminal state and that this MoLab GPU is free.
        Recover and assess the original outputs first. If they are usable, this
        fallback must not run. An unexplained failure also does not admit another run.

        Inference uses one CUDA GPU, sequential NF4/FP16 runs, at most 650 worker
        seconds per model, and a combined experiment budget of 1,800 seconds.
        Stay in this interactive notebook while it runs. Use marimo's interrupt
        control to stop the foreground cell; scoped checkpoints remain recoverable.

        This notebook is public. Upload only the compact admission JSON, with no
        credentials, personal data, signed URLs, or unrelated provider inventory.
        """),
        mo.ui.table([{"model": m, "revision": r} for _, m, r in PilotRuntime.MODELS],
                    selection=None, pagination=False, label="Frozen public models"),
        mo.md("Timing belongs to the observed MoLab hardware and NF4/FP16 execution. It is not a T4 timing result.")
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    gpu_refresh = mo.ui.run_button(label="Refresh GPU qualification")
    gpu_refresh
    return (gpu_refresh,)


@app.cell(hide_code=True)
def _(PilotRuntime, gpu_refresh, mo):
    gpu_refresh.value
    qualification = PilotRuntime.qualify_gpu()
    _gpu_rows = [{"GPU": item["name"], "VRAM GiB": round(item["total_memory_bytes"] / 1024**3, 2),
                  "CUDA capability": str(item["compute_capability"])} for item in qualification.get("gpus", [])]
    mo.vstack([
        mo.md("## GPU qualification"),
        mo.md("CUDA device discovery passed. Model and NF4 compatibility will be observed during the run."
              if qualification["qualified"] else "Attach exactly one CUDA GPU with at least 15 GiB, then refresh. Inference is blocked."),
        mo.ui.table(_gpu_rows, selection=None, pagination=False) if _gpu_rows else mo.md("No qualifying GPU observed."),
        mo.md("Torch: `" + qualification.get("torch", "unavailable") + "`; CUDA runtime: `"
              + str(qualification.get("cuda_runtime", "unavailable")) + "`. No model inference occurs in this cell.")
    ])
    return (qualification,)


@app.cell(hide_code=True)
def _(mo):
    receipt_file = mo.ui.file(filetypes=[".json"], multiple=False, kind="area", max_size=16384,
                              label="Root admission receipt (JSON)")
    receipt_sha = mo.ui.text(max_length=64, full_width=True, label="Separately supplied receipt SHA-256")
    mo.vstack([mo.md("## Admission"), receipt_file, receipt_sha,
               mo.md("The notebook validates an operator attestation; it has no Kaggle credentials and does not query or cancel Kaggle.")])
    return receipt_file, receipt_sha


@app.cell(hide_code=True)
def _(PilotRuntime, mo, receipt_file, receipt_sha):
    admission = {"ok": False, "message": "Waiting for a terminal-state receipt and matching SHA-256."}
    if receipt_file.value and receipt_sha.value:
        try:
            _checked_receipt = PilotRuntime.validate_admission(receipt_file.value[0].contents, receipt_sha.value.strip())
            admission = {"ok": True, "receipt": _checked_receipt,
                         "message": "Receipt validated: Kaggle status " + _checked_receipt["provider_status"] + "."}
        except Exception as _error:
            admission = {"ok": False, "message": "Admission refused: " + str(_error)}
    mo.md(admission["message"]).callout(kind="success" if admission["ok"] else "warn")
    return (admission,)


@app.cell(hide_code=True)
def _(admission, mo, qualification):
    run_pilot = mo.ui.run_button(label="Run both frozen baselines — one attempt, at most 30 minutes",
                                disabled=not (admission["ok"] and qualification["qualified"]),
                                kind="warn", full_width=True)
    run_pilot
    return (run_pilot,)


@app.cell(hide_code=True)
def _(PilotRuntime, admission, mo, qualification, receipt_file, receipt_sha, run_pilot):
    mo.stop(not run_pilot.value, mo.md("Inference starts only after you select Run."))
    mo.stop(not admission["ok"] or not qualification["qualified"], mo.md("Admission or GPU qualification is incomplete."))
    _root = PilotRuntime.output_root()
    mo.stop(_root.exists(), mo.md("An attempt already exists in this workspace. Recover its evidence below; rerunning is refused."))

    def _show_progress(stage, rows, archive):
        _results = PilotRuntime.results(_root)
        _items = [mo.md("## " + stage), mo.ui.table(rows, selection=None, pagination=False),
                  mo.download(data=archive.read_bytes(), filename="nigeria_molab_pilot_001_evidence.zip",
                              mimetype="application/zip", label="Download current scoped evidence")]
        if _results:
            _items.append(mo.ui.table(_results, selection=None, pagination=False,
                                      label="Development results from the frozen runner; inspect coverage"))
        mo.output.replace(mo.vstack(_items))

    pilot_result = PilotRuntime.execute(receipt_file.value[0].contents, receipt_sha.value.strip(), _root, _show_progress)
    return (pilot_result,)


@app.cell(hide_code=True)
def _(mo):
    refresh_evidence = mo.ui.run_button(label="Recover or refresh this workspace's evidence")
    mo.vstack([mo.md("## Recover evidence after completion or interruption"), refresh_evidence,
               mo.md("The ZIP contains only the fixed inputs, admission/protocol receipts, hardware and dependency provenance, and model outputs. Model caches and credentials are excluded. A missing or incomplete report remains incomplete.")])
    return (refresh_evidence,)


@app.cell(hide_code=True)
def _(PilotRuntime, mo, refresh_evidence):
    mo.stop(not refresh_evidence.value)
    _existing_root = PilotRuntime.output_root()
    mo.stop(not _existing_root.is_dir(), mo.md("No local attempt exists yet."))
    _existing_archive = PilotRuntime.envelope(_existing_root)
    _existing_rows = PilotRuntime.results(_existing_root)
    mo.vstack([
        mo.ui.table(PilotRuntime.summary(_existing_root), selection=None, pagination=False),
        mo.ui.table(_existing_rows, selection=None, pagination=False) if _existing_rows else mo.md("No completed model report is available."),
        mo.download(data=_existing_archive.read_bytes(), filename="nigeria_molab_pilot_001_evidence.zip",
                    mimetype="application/zip", label="Download scoped evidence ZIP")
    ])
    return


if __name__ == "__main__":
    app.run()
