from report033 import *
def finish():
    tags=write();pair=read('pair-choice.json')['best'];cal=read('cal-choice.json')['best']
    extra=[cal,pair];summary=read('summary.json');markers=('Log','Note','Memo','New fact','Item','Desk','Local file')
    for tag in extra:
        fs=load(tag);summary['results'][tag]=table(fs)
        summary['paired'][tag]={k:interval(fs,load('parent'),k) for k in fs[0] if k!='chunk_error'}
    refs=load('parent','confirm');summary['third_panel']={};summary['third_paired']={}
    for tag in ('parent','broad',cal,pair):
        ds=load(tag,'confirm');summary['third_panel'][tag]=table(ds)
        summary['third_paired'][tag]={k:interval(ds,refs,k) for k in ds[0] if k!='chunk_error'}
    summary['stress'][cal]=table(load(cal,'stress'));summary['verification']=read('verification.json')
    for tag in extra:
        a=summary['results'][tag];summary['passes'][tag]=a['freshC'][1]>=181 and all(a[f'{i}-{m}'][1]>=115 for i in (0,1) for m in markers[1:])
    (root/'summary.json').write_text(json.dumps(summary,indent=2))
    s=['','## Follow-up calibration and independent confirmation','','The original, development-selected cosine cutoff was 0.6. A subsequent sweep used historical Fresh C explicitly for calibration. Of six cutoffs, 0.1 through 0.5 preserved all three historical benchmark counts or better; 0.5 was the largest qualifying cutoff. This makes Fresh C a calibration result for the follow-up model. The third panel of 48 worlds was excluded from all fitting and calibration and uses the same three seeds, fixed weights and cutoff for every marker. A separate counterfactual distillation arm fit the difference between an altered-marker training passage and aligned clean Log gate probabilities; it restored Fresh C but had weak Note transfer.','','| Condition | Reference COG-031 | Broad COG-032 | Calibrated COG-033 | Paired distillation |','|---|---|---|---|---|']
    for m in ('freshC',*markers):
        s.append('| '+m+' | '+' | '.join(' / '.join(map(str,summary['third_panel'][tag][m])) for tag in ('parent','broad',cal,pair))+' |')
    s+=['','Triples are immediate acquisition / revised-person reversal / strict all-16. On panels A / B the calibrated checkpoint achieved the following reversal counts:']
    for m in markers:
        a=summary['results'][cal];s+=['',f"- {m}: {a['0-'+m][1]} / {a['1-'+m][1]}"]
    s+=['','## Reproduction and costs','','The final model gates both endpoint decisions at a proposed register load using a learned word-boundary risk estimate and the cosine between the candidate key and the pre-update register. Inputs to the selected risk head encode the incoming delimiter, the significant byte before the word, and word length, derived causally from a 32-byte lookback. It uses the COG-031 comparator and native weights. Supervision identifies role and assertion boundaries during training; no literal marker-name check is applied during inference. The selected structural risk fit had no Log distillation term. The comparison with its otherwise matched distilled fit is reported above. The cutoff check uses the existing register state, and the implementation adds 9,314 neural weights and a buffer of 32 byte IDs. It also scans candidate load positions; its serving latency remains unmeasured. The 129 frozen scope coefficients inherited from COG-031 are also included in each checkpoint.','','Each COG033-<seed>.pt contains full weights, scope coefficients and operating thresholds. Within the research source tree use checkpoint033.load_checkpoint(path); only that weight file is opened by the loader. Independent reload and streamed-logit comparisons are in verification.json. Original inputs, settings, per-world metrics, all new fitted heads and checkpoint hashes are included. Run fit033.py, panels033.py, trace033.py, boundary033.py, test033.py, extra033.py, anchor033.py, events033.py, replay033.py, guard033.py, stress033.py, paired033.py, calibrate033.py, confirmguard033.py, checkpoint033.py and final033.py with the inherited COG-029 Python environment. The research fits use the parent-training archives; the consolidated inference loader does not.']
    with (root/'RESULTS.md').open('a') as f:f.write('\n'.join(s)+'\n')
    pack(tags+extra)
if __name__=='__main__':finish()
