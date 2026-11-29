from prose import *
WORDS=('zero','one','two','three')
def rendered(r,swap):
    v=r['digit'];text=r['context']
    if swap:
        ori=r['answer'];v=5-v
        alt=str(v) if ori.isdigit() else WORDS[v]
        if ori.istitle():alt=alt.title()
        assert text[r['start']:r['start']+len(ori)]==ori
        text=text[:r['start']]+alt+text[r['start']+len(ori):]
    return text,v
def lexical(text,question):
    stop=set('how many what is the of an a and in do does did was were on for to from'.split())
    q=set(re.findall('[a-z]+',question.lower()))-stop;choices=[]
    for sent in re.split(r'(?<=[.!?])\s+',text.lower()):
        toks=re.findall(r'\b\w+\b',sent);over=len(q&set(toks))
        for t in toks:
            if t in ('2','3','two','three'):choices.append((over,int(t) if t.isdigit() else WORDS.index(t)))
    return max(choices,key=lambda x:x[0])[1] if choices else -1
@torch.inference_mode()
def run(seed):
    torch.set_num_threads(1);rows=[x for x in json.loads((P/'counts.json').read_text()) if x['digit'] in (2,3)];out={}
    for name in ('033','035'):
        m=base(seed) if name=='033' else rebuild(P.parent/'cog-directive-scope-035'/f'COG035-{seed}.pt','selective')
        scores=[]
        for r in rows:
            a=[]
            for swap in (False,True):
                t,v=rendered(r,swap);prompt=t+'\nQuestion: '+r['question']+'\nAnswer in one digit: ';st=None
                for chunk in ids(prompt).split(192,1):z,st=m(chunk,state=st,carry=True)
                z=z[0,-1];a.append(dict(y=v,open=int(z.argmax()),forced=int(z[48:52].argmax()),contrast=float(z[48+v]-z[48+(5-v)]),lexical=lexical(t,r['question'])))
            scores.append(dict(id=r['id'],title=r['title'],pair=a))
        out[name]=scores
    (P/f'count-{seed}.json').write_text(json.dumps(out))
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,SEEDS))
