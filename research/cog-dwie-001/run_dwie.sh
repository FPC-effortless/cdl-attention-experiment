#!/usr/bin/env bash
set -euo pipefail
# Invoke from cog-real-relations-002 after fully verified source staging.
REL2="$(pwd)"
BASE="${BASE:-$(dirname "$REL2")/cog-real-relations}"
PYTHON="${PYTHON:-$(dirname "$REL2")/cog-bench/.venv/bin/python}"
OUT="${OUT:-$REL2/dwie-benchmark}"
export BASE PYTHON OUT REL2
mkdir -p "$OUT/cog-real-relations" "$OUT/cog-real-relations-002"
exec 9>"$OUT/.benchmark.lock"
flock -n 9 || { echo 'DWIE run already active.'; exit 0; }
dataset="$OUT/cog-real-relations/upstream/dataset"
"$PYTHON" external/convert_dwie.py --source "${DWIE_SOURCE:-dwie-mirror-local}" --custody "${DWIE_CUSTODY:-DWIE_MIRROR_CUSTODY.json}" --out "$dataset"
cp "$BASE/train.py" "$BASE/audit.py" "$BASE/analyze.py" "$BASE/measure_requests.py" "$OUT/cog-real-relations/"
cp evidence.py analyze_002.py measure_002.py "$OUT/cog-real-relations-002/"
"$PYTHON" - <<'PY'
import os
from pathlib import Path
out=Path(os.environ['OUT'])
p=out/'cog-real-relations/train.py'
s=p.read_text()
old='    cross={z for z in exact if not by_sent[z[0]]&by_sent[z[1]]}'
new='''    if "annotation_sentences" in d:
        by_sent=list(map(set,d["annotation_sentences"]))
        cross={z for z in exact if by_sent[z[0]] and by_sent[z[1]] and not by_sent[z[0]]&by_sent[z[1]]}
    else:
        cross={z for z in exact if not by_sent[z[0]]&by_sent[z[1]]}'''
assert old in s
p.write_text(s.replace(old,new))
p=out/'cog-real-relations/audit.py'
s=p.read_text().replace("            gold['noncooccurring']+=sum(not(ids[a]&ids[b]) for a,b,_ in z)","            ids=list(map(set,d.get('annotation_sentences',ids)))\n            gold['noncooccurring']+=sum(bool(ids[a] and ids[b] and not(ids[a]&ids[b])) for a,b,_ in z)")
p.write_text(s)
p=out/'cog-real-relations-002/measure_002.py'
s=p.read_text().replace("    model=Model('local',96)", "    n_codes=json.loads(Path(f'../cog-real-relations/local-{seed}.json').read_text())['train_relation_types']\n    model=Model('local',n_codes)").replace('Readout(96)','Readout(n_codes)')
p.write_text(s)
PY
ln -sfn ../cog-real-relations/upstream "$OUT/cog-real-relations-002/upstream"
cd "$OUT/cog-real-relations"
"$PYTHON" audit.py > audit.log
jobs=()
for s in 107 113 127; do
    for arm in local attention; do
        if [[ ! -s "$arm-$s.json" || ! -s "$arm-$s.predictions.json" ]]; then
            "$PYTHON" -u train.py --kind "$arm" --epochs 4 --threads 1 --seed "$s" > "$arm-$s.log" 2>&1 &
            jobs+=("$!")
        fi
    done
done
for job in "${jobs[@]}"; do wait "$job"; done
"$PYTHON" analyze.py > analyze.log
"$PYTHON" measure_requests.py > profile.log
cd "$OUT/cog-real-relations-002"
jobs=()
for s in 107 113 127; do
    if [[ ! -s "fit-$s.json" ]]; then
        "$PYTHON" -u evidence.py --seed "$s" > "fit-$s.log" 2>&1 &
        jobs+=("$!")
    fi
done
for job in "${jobs[@]}"; do wait "$job"; done
"$PYTHON" analyze_002.py > analysis.log
"$PYTHON" measure_002.py > profile.log
