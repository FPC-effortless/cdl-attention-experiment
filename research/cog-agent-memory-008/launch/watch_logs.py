"""Read-only bounded log recovery; never submits or restarts a provider job."""
import hashlib
import json
from pathlib import Path
import time

from kaggle.api.kaggle_api_extended import KaggleApi

HERE = Path(__file__).resolve().parent
REF = 'eweewee2/cog-agent-memory-008-loss-repair/1'
LOG = HERE/'LIVE_LOG.jsonl'
seen = set()
if LOG.exists():
    for line in LOG.read_text().splitlines():
        try:
            item = json.loads(line)
        except ValueError:
            continue
        seen.add(hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest())
api = KaggleApi()
api.authenticate()
started = time.monotonic()
with LOG.open('a') as log, (HERE/'LOG_CONNECTIONS.jsonl').open('a') as connections:
    for attempt in range(40):
        if time.monotonic()-started > 5500:
            break
        error = None
        try:
            for item in api.kernels_logs_stream(REF):
                digest = hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                log.write(json.dumps(item)+'\n'); log.flush()
                data = str(item.get('data', ''))
                try:
                    row = json.loads(data[data.index('{'):])
                    keys = ('phase', 'active_fit', 'arm', 'updates', 'events', 'elapsed_seconds',
                            'complete', 'reuse_original_controls', 'error', 'passed')
                    small = {key: row[key] for key in keys if key in row}
                    if small:
                        print(json.dumps(small), flush=True)
                except (ValueError, TypeError):
                    if 'Traceback' in data or 'Error' in data:
                        print(data[-600:], flush=True)
        except Exception as caught:
            error = type(caught).__name__
        status = str(api.kernels_status(REF).status)
        record = dict(observed_unix=time.time(), connection_attempt=attempt,
                      error_type=error, provider_status=status)
        connections.write(json.dumps(record)+'\n'); connections.flush()
        print(json.dumps(record), flush=True)
        if status.endswith(('.COMPLETE', '.ERROR', '.CANCELLED', '.CANCELED')):
            break
        time.sleep(5)
