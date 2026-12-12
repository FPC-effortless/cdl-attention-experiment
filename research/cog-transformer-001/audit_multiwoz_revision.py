"""Real MultiWOZ 2.2 state revision audit on official development/test dialogues.
Extract changed established slots and unchanged controls from successive user states.
"""
import argparse,collections,hashlib,json,re,urllib.request
from pathlib import Path
BASE="https://raw.githubusercontent.com/budzianowski/multiwoz/master/data/MultiWOZ_2.2/"
SOURCES={
"dev/dialogues_001.json":"e7ddb563e4da5766ea820cc826dead77e7ca219c19b761e218d62d9c999a252e",
"dev/dialogues_002.json":"ede6a2c17fd6c5846214b8cabc1ef8f7cc8be01cfbacaa162bcafec9e87724e9",
"test/dialogues_001.json":"d6f43876cf130fdb2dfa8f96bc056b0995354137f02122e004925d01264ed386",
"test/dialogues_002.json":"89af95d8f596a448e733d59b31be78f1dd1632eddd99d5cb298a3fcb1ac9d185",
}
def canonical(values):
    return sorted(set(" ".join(s.lower().split()) for s in values if s.strip()))
def state(turn):
    out={}
    for frame in turn.get("frames",[]):
        st=frame.get("state")
        if st is None:continue
        for slot,values in st.get("slot_values",{}).items():
            v=canonical(values)
            if v:
                if slot in out and out[slot]!=v:raise ValueError("conflicting frame slot")
                out[slot]=v
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--cache",required=True);a=p.parse_args()
    cache=Path(a.cache);cache.mkdir(parents=True,exist_ok=True)
    receipt={"scope":"natural annotated state transitions; no neural quality result; slot changes are not necessarily explicit corrections","source":"MultiWOZ 2.2 official dialogue JSON","splits":{},"source_hashes":{}}
    seen=set()
    for split in ("dev","test"):
        counts=collections.Counter();keys=collections.Counter()
        for path,digest in SOURCES.items():
            if not path.startswith(split+"/"):continue
            local=cache/(path.replace("/","-"))
            if not local.exists():
                with urllib.request.urlopen(BASE+path,timeout=120) as r:local.write_bytes(r.read())
            h=hashlib.sha256(local.read_bytes()).hexdigest()
            if h!=digest:raise ValueError(f"source hash mismatch {path}: {h}")
            receipt["source_hashes"][path]=h
            for d in json.loads(local.read_text()):
                id=d["dialogue_id"]
                if id in seen:raise ValueError("duplicate dialogue")
                seen.add(id);counts["dialogues"]+=1;prev=None;history_bytes=0
                for turn in d["turns"]:
                    history_bytes+=len(turn["utterance"].encode())
                    if turn["speaker"]!="USER":continue
                    now=state(turn);counts["user_turns"]+=1
                    if prev is not None:
                        changed={s for s in prev.keys()&now.keys() if prev[s]!=now[s]}
                        stable={s for s in prev.keys()&now.keys() if prev[s]==now[s]}
                        new=now.keys()-prev.keys();removed=prev.keys()-now.keys()
                        counts["established_value_changes"]+=len(changed)
                        counts["unchanged_established_slots"]+=len(stable)
                        counts["new_slots"]+=len(new);counts["removed_slots"]+=len(removed)
                        if changed:
                            counts["revision_turns"]+=1;counts["revision_with_preservation_control"]+=int(bool(stable))
                            counts["revision_after_512_history_bytes"]+=int(history_bytes>512)
                            counts["revision_after_2048_history_bytes"]+=int(history_bytes>2048)
                            for s in changed:keys[s]+=1
                            # Previous-state-copy baseline cannot predict changed values by definition.
                            # Current utterance exact substring availability is diagnostic, not accuracy.
                            current=" ".join(turn["utterance"].lower().split())
                            counts["changed_slots_with_literal_new_value"]+=sum(any(re.search(r"(?<!\w)"+re.escape(v)+r"(?!\w)",current) for v in now[s]) for s in changed)
                    prev=now
        if counts["dialogues"]!=1000:raise ValueError(f"unexpected split size: {counts}")
        receipt["splits"][split]={"counts":dict(counts),"changed_slots_by_type":dict(keys)}
        print(json.dumps({"split":split,**receipt["splits"][split]}),flush=True)
    Path(a.out).write_text(json.dumps(receipt,indent=2))
if __name__=="__main__":main()
