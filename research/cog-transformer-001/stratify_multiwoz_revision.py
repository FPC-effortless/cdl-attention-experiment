"""MultiWOZ revision strata: observed lexical overlap and cue proxies, not semantic labels."""
import argparse,collections,hashlib,json,re,urllib.request
from pathlib import Path
from audit_multiwoz_revision import BASE,SOURCES,state
TOK=re.compile(r"[a-z0-9]+")
CUE=re.compile(r"\b(actually|instead|rather|change|changed|make that|not anymore|on second thought|i meant|sorry|no longer)\b",re.I)
STOP=set("a an the i me my we our you your is are was were be been to of for in on at and or it that this please would could can want need".split())
def tokens(s):return set(TOK.findall(s.lower()))-STOP
def literal(v,text):return bool(re.search(r"(?<!\w)"+re.escape(v)+r"(?!\w)"," ".join(text.lower().split())))
def overlap(x,y):
    a,b=tokens(x),tokens(y)
    return len(a&b)/len(a|b) if a|b else None
def bucket(x):return "unknown" if x is None else "low" if x<.2 else "medium" if x<.5 else "high"
def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    cache=Path(a.cache);cache.mkdir(parents=True,exist_ok=True);out=Path(a.out)
    out.mkdir(parents=True,exist_ok=False)
    receipt={"scope":"lexical and cue proxies only; low overlap does not prove semantic paraphrase or explicit correction","thresholds":{"low":"Jaccard < .2","medium":".2 <= Jaccard < .5","high":">= .5"},"splits":{},"sources":{}}
    for split in ("dev","test"):
        c=collections.Counter();slotrows=[];turnrows=[]
        for path,digest in SOURCES.items():
            if not path.startswith(split+"/"):continue
            local=cache/path.replace("/","-")
            if not local.exists():
                with urllib.request.urlopen(BASE+path,timeout=120) as r:local.write_bytes(r.read())
            h=hashlib.sha256(local.read_bytes()).hexdigest()
            if h!=digest:raise ValueError("source mismatch")
            receipt["sources"][path]=h
            for d in json.loads(local.read_text()):
                previous=None;onset={};last_literal={};prev_system="";nbytes=0
                for i,t in enumerate(d["turns"]):
                    utter=t["utterance"];nbytes+=len(utter.encode())
                    if t["speaker"]!="USER":prev_system=utter;continue
                    now=state(t)
                    old=previous or {}
                    changed={k for k in old.keys()&now.keys() if old[k]!=now[k]}
                    stable={k for k in old.keys()&now.keys() if old[k]==now[k]}
                    if changed:
                        c["revision_turns"]+=1;c["revision_with_preservation"]+=int(bool(stable))
                        tags=[]
                        for slot in sorted(changed):
                            orig=onset.get(slot)
                            last=last_literal.get(slot)
                            j=overlap(orig[1],utter) if orig else None
                            l=overlap(last[1],utter) if last else None
                            new_literal=any(literal(v,utter) for v in now[slot])
                            old_literal=any(literal(v,utter) for v in old[slot])
                            cue=bool(CUE.search(utter));sys_new=any(literal(v,prev_system) for v in now[slot])
                            row={"dialogue_id":d["dialogue_id"],"turn":i,"slot":slot,"previous_values":old[slot],"new_values":now[slot],"onset_turn":orig[0] if orig else None,"last_literal_turn":last[0] if last else None,"onset_jaccard":j,"last_literal_jaccard":l,"overlap_bucket":bucket(j),"explicit_cue_proxy":cue,"new_value_literal":new_literal,"old_value_literal":old_literal,"previous_system_mentions_new_value":sys_new,"unchanged_slots":sorted(stable),"history_bytes":nbytes}
                            slotrows.append(row);tags.append(row)
                            c["slots_"+bucket(j)]+=1;c["slots_cue"]+=int(cue);c["slots_low_and_cue"]+=int(bucket(j)=="low" and cue);c["slots_low_and_no_literal"]+=int(bucket(j)=="low" and not new_literal)
                            c["slots_user_initiated_proxy"]+=int(bucket(j)=="low" and cue and not sys_new)
                            c["slots_system_value_mention_proxy"]+=int(sys_new)
                        # Conservative turn bucket: every changed slot must share the bucket.
                        bs={r["overlap_bucket"] for r in tags};b=next(iter(bs)) if len(bs)==1 else "mixed"
                        cue=bool(CUE.search(utter));c["turns_"+b]+=1;c["turns_cue"]+=int(cue)
                        if stable:
                            c["preservation_turns_"+b]+=1;c["preservation_turns_cue"]+=int(cue)
                            c["preservation_turns_low_and_cue"]+=int(b=="low" and cue)
                            # Conservative turn gate: all changed values low-overlap, no new value in preceding system turn.
                            c["preservation_turns_user_initiated_proxy"]+=int(b=="low" and cue and not any(r["previous_system_mentions_new_value"] for r in tags))
                            c["preservation_turns_system_value_mention_proxy"]+=int(any(r["previous_system_mentions_new_value"] for r in tags))
                            c["preservation_turns_user_proxy_no_literal"]+=int(b=="low" and cue and not any(r["previous_system_mentions_new_value"] or r["new_value_literal"] for r in tags))
                        turnrows.append({"dialogue_id":d["dialogue_id"],"turn":i,"overlap_bucket":b,"explicit_cue_proxy":cue,"changed_slots":sorted(changed),"unchanged_slots":sorted(stable),"history_bytes":nbytes,"user_initiated_proxy":b=="low" and cue and not any(r["previous_system_mentions_new_value"] for r in tags),"system_value_mention_proxy":any(r["previous_system_mentions_new_value"] for r in tags)})
                    for k in list(onset):
                        if k not in now or k in changed:onset.pop(k,None);last_literal.pop(k,None)
                    for k,v in now.items():
                        if k not in onset:onset[k]=(i,utter)
                        if any(literal(x,utter) for x in v):last_literal[k]=(i,utter)
                    previous=now
        receipt["splits"][split]={"counts":dict(c),"changed_slots":len(slotrows)}
        for suffix,rows in (("slots",slotrows),("turns",turnrows)):
            with (out/(split+"-"+suffix+".jsonl")).open("w") as f:
                for r in rows:f.write(json.dumps(r)+"\n")
        print(json.dumps({"split":split,**dict(c),"changed_slots":len(slotrows)}),flush=True)
    (out/"manifest.json").write_text(json.dumps(receipt,indent=2))
if __name__=="__main__":main()
