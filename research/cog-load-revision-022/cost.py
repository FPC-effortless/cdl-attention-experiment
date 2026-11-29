"""Single-thread process CPU time for a fixed full passage. No GPU/serving claims."""
from contextual import *
import time
@torch.inference_mode()
def main():
    torch.set_num_threads(1);ws=worlds(8,np.random.default_rng(22910))
    x=s.old.ids([render(w,s.NAMES,'facts','File')[0][0] for w in ws])
    out={}
    for seed in SEEDS:
        m=model(seed,'revision').eval();by={}
        for a in ('native','0.5','2'):
            l=m.parent.core.blocks[0];l.__class__=CogLayer if a=='native' else ContextWrite
            if a!='native':l.alpha=float(a)
            n=sum(v.numel() for v in m.parameters());_,st=m(x,carry=True)
            def size(item):
                if torch.is_tensor(item):return item.numel()*item.element_size()
                return sum(map(size,item)) if isinstance(item,(tuple,list)) else 0
            by[a]={'params':n,'state_bytes':size(st[0])+size(st[1:]),'cpu_ms':[]}
        for rep in range(10):
            order=['native','0.5','2'] if rep%2==0 else ['2','0.5','native']
            for a in order:
                l=m.parent.core.blocks[0];l.__class__=CogLayer if a=='native' else ContextWrite
                if a!='native':l.alpha=float(a)
                m(x);start=time.process_time_ns()
                for _ in range(8):m(x)
                by[a]['cpu_ms'].append((time.process_time_ns()-start)/8e6)
        out[seed]=by
    (ROOT/'cpu.json').write_text(json.dumps(dict(shape=list(x.shape),runs=out)))
if __name__=='__main__':main()
