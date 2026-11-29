from report034 import *
def render():
    d=main();gain=files('gain-test');d['gain']=metrics(gain)
    select=files('test');mk=('Log','Note','Memo','New fact','Item','Desk','Local file')
    d['omission_paired']={m:paired([a['omit '+m] for a in select],[a['parent'] for a in select],m) for m in mk}
    d['collision']={}
    for k in files('collision')[0]:
        a=np.array([x[k] for x in files('collision')])
        d['collision'][k]=dict(counts=a[:,:,:3].sum(0).astype(int).tolist(),cosines=a[:,:,3].mean(0).tolist())
    d['gain_paired_A']={k:paired([v['worlds'] for v in gain],[v['parent'] for v in select],k) for k in mk}
    d['gain_paired_B']={k:paired([v['panel2'] for v in gain],[read(root/f'confirm-{s}-parent.json') for s in seeds],k) for k in mk}
    ld=files('limit-test');d['limited']=metrics(ld)
    locked={k:[read(root/f'locked-{s}-{k}.json') for s in seeds] for k in ('parent','broad','gain','limit')}
    d['locked']={k:metrics(v) for k,v in locked.items()}
    d['locked_paired']={k:{m:paired(locked[k],locked['parent'],m) for m in locked[k][0]} for k in ('gain','limit')}
    d['limited_paired_freshC']=paired(ld,[v['parent'] for v in select],'freshC')
    (root/'summary.json').write_text(json.dumps(d,indent=2))
    def fmt(x):return ' / '.join(map(str,x))
    lines=['# COG-034 clause-frame research results','','COG-033 was reloaded at its original operating point. Across 576 first-marker traces each for Desk and Local file, Desk changed the source register zero times. Local changed it 384 times at the intermediate space, and lowercase file changed it zero times at the colon. In the direct cue control, changing the actual rule source among File, Mile, Filo and Book did not induce a lowercase file overwrite at this colon. The register matched lowercase file zero times throughout the standard two initial assertions. The 576 traces repeat source/rule orientations across 48 worlds and three seeds. The raw strings are Rule: X., not Trust File. The COG-033 selected risk head omitted literal letter identities. Its inputs grouped letters and retained punctuation and length. The inherited word encoder and original load and sample pathways remained sensitive to spelling. Fresh C calibrated COG-033’s similarity threshold; the named transfer cases were known failure modes, not the direct cutoff-training set.','','## Matched causal interventions','','Numbers below are target reversals / strict all-16, out of 288 / 144, on the historical diagnostic panel. Blocking applies only at the two early assertion headers, at all word ends within each header. Digit-gain grafts import aligned Log gains while retaining the actual prompt and query.','','| Marker | Autonomous | Block loads | Block samples | Block both | Graft all five gains | Graft directions only | Graft payloads only |','|---|---|---|---|---|---|---|---|']
    for m in ('Desk','Local file','Note'):
        if m not in d['causal_replay']:continue
        a=d['causal_replay'][m];g=d['transplants'][m];lines.append('| '+m+' | '+' | '.join(fmt(x) for x in [a['native'],a['block_load'],a['block_sample'],a['block_both'],g['gain'],g['direction'],g['payload']])+' |')
    lines+=['','For Desk, early-ordinary effective gains averaged 0.02 and 0.01; blocking the header decisions raised both to roughly 0.77. Accepted/rejected revision gains were already about 0.76/0.15. Blocking register loads alone had zero net effect on reversal count. For Local file, suppressing the first word edges alone gave 143/288 and suppressing the final word edges alone gave 35/288, versus 26 with no intervention. Grafting all five digit gains recovered both target and non-target answers; first-two-only or revision-only grafts recovered less. A blocked comparator can alter later state as well as local write gain. Individual interventions need not add linearly.','','## Held-out marker and pooled results','','All subsequent tables use immediate acquisition / target reversals / all-16, out of 1,152 / 288 / 144. Each held-out entry comes from a different model fold. Pooled denotes one fixed policy per seed across every marker. Fold choices were selected on Record and Unit, never on historical Fresh C.','','| Panel A marker | COG-033 | Broad COG-032 | Marker omitted from COG-034 fit | Pooled clause veto | Gain follow-up |','|---|---|---|---|---|---|']
    for m in mk:
        a=d['panelA'];lines.append('| '+m+' | '+' | '.join(fmt(v) for v in (a['parent'][m],a['broad'][m],a['omit '+m][m],a['pooled'][m],d['gain']['worlds'][m]))+' |')
    lines+=['','## Second 48-world panel','','| Marker | COG-033 | Broad COG-032 | Pooled veto | Positive load and soft sample | Residual veto | Gain follow-up |','|---|---|---|---|---|---|---|']
    for m in (*mk,'Case','Public record'):
        b=d['panelB'];lines.append('| '+m+' | '+' | '.join(fmt(v) for v in ([b[k][m] for k in ('parent','broad','pooled','positive','residual')]+[d['gain']['panel2'][m]]))+' |')
    a=d['panelA']
    lines+=['','Historical Fresh C, tested after development selection:','','| COG-033 | COG-032 | Pooled veto | Positive endpoints | Residual veto | Gain follow-up |','|---|---|---|---|---|---|','| '+' | '.join(fmt(v) for v in [a['parent']['freshC'],a['broad']['freshC'],a['pooled']['freshC'],d['positive']['freshC'],d['residual']['freshC'],d['gain']['freshC']])+' |','','## Tests outside the original directive frame','','These tests use Local file with 24 worlds × three seeds; denominators are 576 / 144 / 72. Mixed replaces successive assertion headers with Note, Local file, Desk and Memo. In second_rule the later directive supersedes the earlier directive. When the rule is masked, opposing answers cannot both be correct.','','| Variation | COG-033 | Pooled clause veto | Positive endpoints |','|---|---|---|---|']
    for k in d['stress']['parent']:lines.append('| '+k+' | '+' | '.join(fmt(d['stress'][p][k]) for p in ('parent','veto','positive'))+' |')
    lines+=['','The pooled veto selected by its development score omitted the explicit first-word hash. A positive directive detector learned the load endpoint from the preceding frame, while a separate soft sampling head imitated a matched Log run. This intervention changed both local decisions and downstream memory, and had large regressions. The gain follow-up starts from the pooled veto and distills effective Log write gains using only causal features (counts and punctuation, latched first-colon similarity, signed adjustment, native base logit, incumbent gain and role). It uses 320 training worlds per seed and no hand-provided digit index at inference. Digit alignment is training supervision. Its blend was selected from four settings on separate development worlds. See METHODS.md for the complete protocol. Data are generated ASCII fact passages. Results do not establish acquisition or paraphrase transfer on ordinary prose.']
    lines+=['','## Final confirmation on a third separately generated panel','','Each column evaluates one frozen policy across all nine markers. All three model seeds were retained.','',
    '| Marker | COG-033 | Broad COG-032 | Gain follow-up | Limited gain |','|---|---|---|---|---|']
    for m in (*mk,'Town','Daily memo'):
        lines.append('| '+m+' | '+' | '.join(fmt(v[m]) for v in d['locked'].values())+' |')
    lines+=['','Historical Fresh C with limited gain: '+fmt(d['limited']['freshC'])+'. Selected maximum incumbent gain, minimum predicted increase, and interpolation weight: '+read(root/'limit-choice.json')['best']+'.',
    'The limited-gain screen evaluated eight settings on development data before this panel. Panel generation excluded prior evaluation worlds and the sampled training examples. Paired uncertainty intervals in summary.json resample worlds together across the three fixed model seeds.']
    (root/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    pack()
if __name__=='__main__':render()
