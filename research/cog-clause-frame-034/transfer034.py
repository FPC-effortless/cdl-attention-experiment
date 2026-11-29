from positive034 import *
import marker032
@torch.inference_mode()
def run(seed):
    torch.set_num_threads(1);ws=read(ROOT/'worlds.json')[:24];choice=read(ROOT/'choice.json')['ALL']
    prev=marker032.make_rows;res={}
    for name,m in [('parent',base(seed)),('veto',loaded(seed,'ALL',choice)),('positive',positive(seed))]:
        result={}
        for condition in ('near','Trust','Please trust','second_rule','masked','mixed'):
            def render(w,n,p,src,kind,pos):
                rows=prev(w,n,p,src,kind,'near' if condition=='near' else pos);output=[]
                for t,y in rows:
                    if condition=='Trust':t=t.replace('Rule: ','Trust ')
                    if condition=='Please trust':t=t.replace('Rule: ','Please trust ')
                    if condition=='second_rule':
                        correct=t.split()[1][:-1];t='Rule: '+p[1-p.index(correct)]+'. '+t
                    if condition=='masked':t=re.sub(r'Rule: [A-Za-z]+\.',lambda x:' '*len(x[0]),t)
                    output.append((t,y))
                return output
            old_change=marker032.change
            def substitute(t,k):
                if condition=='mixed':
                    it=iter(('Note','Local file','Desk','Memo'))
                    return re.sub('Log:',lambda _:next(it)+':',t)
                return old_change(t,k)
            try:
                marker032.make_rows=render;marker032.change=substitute
                result[condition]=evaluate(m,ws,'Local file')
            finally:marker032.make_rows=prev;marker032.change=old_change
        res[name]=result
    dump(f'stress-{seed}.json',res)
if __name__=='__main__':
    while not (ROOT/'positive-choice.json').exists():time.sleep(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,SEEDS))
