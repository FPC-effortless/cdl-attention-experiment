import hashlib, json, pathlib, re
import pyarrow.parquet as pq
p=pathlib.Path(__file__).parent/'data'
groups={}
for split in ('train','dev','test'):
    f=p/f'en-ud-{split}.conllu'
    blocks=f.read_text().strip().split('\n\n')
    groups[split]=[]
    for b in blocks:
        rows=[l.split('\t') for l in b.splitlines() if re.match(r'^[0-9]+\t',l)]
        groups[split].append([(int(r[0]),r[1],r[2]) for r in rows])
counts={s:{'rows':0,'sentence_token_sequence_match':0,'target_form_match':0,'target_lemma_match':0} for s in groups}
for part in ('train','test'):
    for r in pq.read_table(p/f'{part}.parquet').to_pylist():
        s=r['split']; i=int(r['sentence_id'].rsplit(' ',1)[1]); t=r['pred_token']; di=counts[s]
        src=groups[s][i-1]
        target=[x for x in src if x[0]==t][0]
        words=r['sentence'].split()
        di['rows']+=1
        di['sentence_token_sequence_match']+=list(map(str.casefold,words))==[w.casefold() for _,w,_ in src]
        di['target_form_match']+=words[t-1].casefold()==target[1].casefold()
        di['target_lemma_match']+=r['pred_lemma'].casefold()==target[2].casefold()
print(json.dumps(counts,indent=2))
