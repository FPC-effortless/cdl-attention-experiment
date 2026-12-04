"""Read-only, exact-version monitoring for the approved COG-021 job."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys

BASE = Path('/workspace/scratch/a350bffea894')
BUNDLE = BASE / 'cog021_bundle'
OUTPUT = BASE / 'cog021_run_output'
REF = 'eweewee2/cog-query-supervision-021-20261204-8f2b1caa6cd7'
RUN_SHA = '13b32751e777fe77bb8cd16ef3386eda5955db4a1a69148fad927a8830edf6c6'
TERMINAL = {'COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED', 'CANCELED', 'CANCELLED'}


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def verify_download():
    roots = list((OUTPUT / 'files').rglob('EVIDENCE_SHA256.json'))
    report = {'verified_at_utc': now(), 'manifest_count': len(roots)}
    if len(roots) != 1:
        report['verification'] = 'no_unique_worker_manifest'
        return report
    manifest = roots[0]
    work = manifest.parent
    hashes = json.loads(manifest.read_text())
    total_bytes = 0
    for relative, expected in hashes.items():
        canonical = PurePosixPath(relative)
        if canonical.is_absolute() or '..' in canonical.parts or str(canonical) != relative:
            raise ValueError('Noncanonical evidence member')
        member = work / relative
        if member.is_symlink() or not member.is_file() or work.resolve() not in member.resolve().parents:
            raise ValueError('Evidence member is absent or escaped the archive')
        if digest(member) != expected:
            raise ValueError('Evidence member hash mismatch')
        total_bytes += member.stat().st_size
    build = json.loads((BUNDLE / 'BUILD_RECEIPT.json').read_text())
    for relative, expected in build['source_manifest']['files'].items():
        if digest(work / 'source' / relative) != expected:
            raise ValueError('Recovered worker source differs from approved source')
    execution = json.loads((work / 'evidence' / 'execution.json').read_text())
    if execution['job']['source_manifest_sha256'] != build['source_manifest_sha256']:
        raise ValueError('Execution source identity differs from approval')
    results = [json.loads(path.read_text()) for path in (work / 'evidence').rglob('result.json')]
    report.update(verification='all_manifest_members_and_approved_source_verified',
                  work_directory=str(work), manifest_sha256=digest(manifest),
                  approved_source_manifest_sha256=build['source_manifest_sha256'],
                  verified_members=len(hashes), verified_bytes=total_bytes,
                  worker_status=execution.get('status'), training_started=execution.get('training_started'),
                  worker_error_type=execution.get('error_type'), worker_error_message=execution.get('error_message'),
                  completed_scientific_receipts=sum(row.get('status') == 'completed' and row.get('engineering_only') is False for row in results),
                  other_fit_receipts=sum(row.get('status') != 'completed' for row in results))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', action='store_true')
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--reconcile', action='store_true')
    args = parser.parse_args()
    acceptance = json.loads((BUNDLE / 'LAUNCH_RECEIPT.json').read_text())
    raw_ref = acceptance.get('ref')
    canonical_ref = raw_ref.removeprefix('/code/') if isinstance(raw_ref, str) else None
    reconciliation_path = BUNDLE / 'RECONCILED_LAUNCH.json'
    reconciliation = json.loads(reconciliation_path.read_text()) if reconciliation_path.exists() else {}
    verified_acceptance = (acceptance.get('accepted') is True
                           or reconciliation.get('exact_provider_source_verified') is True)
    if ((not verified_acceptance and not args.reconcile) or canonical_ref != REF
            or acceptance.get('version_number') != 1 or acceptance.get('run_sha256') != RUN_SHA
            or acceptance.get('error_reported') is not False or not acceptance.get('kernel_id')):
        raise ValueError('Exact accepted submission receipt is required before monitoring')
    if digest(BUNDLE / 'run.py') != RUN_SHA:
        raise ValueError('Approved local driver changed')
    sys.path.insert(0, str(BASE / 'cog-research/research/cog-query-supervision-021/launch'))
    from provider import connect
    api = connect()
    version_ref = REF + '/1'
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.reconcile:
        destination = OUTPUT / 'provider_source'
        destination.mkdir(exist_ok=True)
        script = destination / 'run.py'
        script.touch(exist_ok=True)
        api.kernels_pull(version_ref, path=str(script), metadata=True, quiet=True)
        metadata = json.loads((destination / 'kernel-metadata.json').read_text())
        if digest(script) != RUN_SHA:
            raise ValueError('Exact provider driver differs from the approved bundle')
        returned_ref = metadata.get('id', '').removeprefix('/code/')
        if returned_ref != REF or int(metadata.get('id_no', -1)) != acceptance['kernel_id']:
            raise ValueError('Provider kernel identity differs from raw launch receipt')
        contract = {key: metadata.get(key) for key in ('is_private', 'enable_gpu', 'enable_tpu', 'enable_internet', 'machine_shape', 'docker_image')}
        if (contract['is_private'] is not True or contract['enable_gpu'] is not True
                or contract['enable_tpu'] is not False or contract['enable_internet'] is not False):
            raise ValueError('Provider privacy/GPU/internet metadata differs from the approved envelope')
        reconciliation = {'schema': 'cog021-read-only-launch-reconciliation-v1',
                          'verified_at_utc': now(), 'canonical_ref': REF, 'version': 1,
                          'kernel_id': acceptance['kernel_id'], 'attempt_id': acceptance['attempt_id'],
                          'raw_launch_receipt_sha256': digest(BUNDLE / 'LAUNCH_RECEIPT.json'),
                          'raw_ref': raw_ref, 'normalization': 'exact /code/ prefix removed',
                          'run_sha256': RUN_SHA, 'exact_provider_source_verified': True,
                          'provider_metadata': contract, 'raw_launch_receipt_preserved': True,
                          'automatic_retry_permitted': False}
        write(reconciliation_path, reconciliation)
        write(OUTPUT / 'PROVIDER_SOURCE_VERIFICATION.json', reconciliation)
    response = api.kernels_status(version_ref)
    status = str(response.status).rsplit('.', 1)[-1]
    observation = {'observed_at_utc': now(), 'ref': REF, 'version': 1,
                   'status': status, 'failure_reported': bool(response.failure_message), 'read_only': True}
    with (OUTPUT / 'STATUS_HISTORY.jsonl').open('a') as handle:
        handle.write(json.dumps(observation, allow_nan=False) + '\n')
    write(OUTPUT / 'LATEST_STATUS.json', observation)
    if args.source:
        destination = OUTPUT / 'provider_source'
        destination.mkdir(exist_ok=True)
        path = Path(api.kernels_pull(version_ref, path=str(destination), metadata=False, quiet=True))
        if digest(path) != RUN_SHA:
            raise ValueError('Exact provider driver differs from the approved bundle')
        receipt = {'verified_at_utc': now(), 'ref': REF, 'version': 1, 'run_sha256': RUN_SHA,
                   'exact_driver_verified': True, 'downloaded_path': str(path)}
        write(OUTPUT / 'PROVIDER_SOURCE_VERIFICATION.json', receipt)
        observation['exact_driver_verified'] = True
    if args.download:
        if status not in TERMINAL:
            observation['download'] = 'deferred_until_terminal'
        else:
            files, token = api.kernels_output(version_ref, str(OUTPUT / 'files'), quiet=True, force=False, page_size=100)
            if token:
                raise ValueError('Output pagination incomplete')
            download = {'downloaded_at_utc': now(), 'ref': REF, 'version': 1,
                        'file_count': len(files), 'pagination_complete': True,
                        'files': [str(Path(path).relative_to(OUTPUT)) for path in files]}
            write(OUTPUT / 'DOWNLOAD_RECEIPT.json', download)
            verified = verify_download()
            write(OUTPUT / 'OUTPUT_VERIFICATION.json', verified)
            observation['output_verification'] = verified
    print(json.dumps(observation, indent=2, allow_nan=False))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print(json.dumps({'read_only_monitor_error': type(error).__name__}))
        raise SystemExit(2)
