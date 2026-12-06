"""Bounded upstream compatibility check; print counts and revision IDs, not raw records."""
import itertools, json
from build import ROOT, resolve, stream, normalize, keys

def main():
    cfg=json.loads((ROOT/'sources.json').read_text())
    pins=resolve(cfg)
    failed=False
    for s in cfg['sources']+cfg['reserved']:
        name=s.get('id',s['repo']+':'+s.get('split','train'))
        valid=invalid=0
        error=None
        try:
            for row in itertools.islice(stream(s,pins,cfg['seed'],False),32):
                try:
                    p=normalize(row,s['kind'])
                    if not keys(p): raise ValueError('no group key')
                    valid+=1
                except (KeyError,ValueError,TypeError,IndexError):
                    invalid+=1
        except Exception as e:
            error=type(e).__name__
        ok=valid>0 and error is None and ('id' in s or invalid==0)
        failed |= not ok
        print(json.dumps({'source':name,'revision':pins[s['repo']],'valid':valid,'invalid':invalid,'error_type':error,'probe_pass':ok}),flush=True)
    if failed: raise SystemExit('One or more source compatibility probes failed; no full materialization is qualified.')

if __name__=='__main__': main()
