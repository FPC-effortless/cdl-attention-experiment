import copy, json, io, torch, sys
from native_hh import NativeLM
from fabric import CrossLayer

torch.set_num_threads(1)
def size(obj):
    if torch.is_tensor(obj):return obj.numel()*obj.element_size()
    if isinstance(obj,(tuple,list)):return sum(size(v) for v in obj)
    return 0

def check(seed):
    torch.manual_seed(seed); base=NativeLM().eval(); cross=CrossLayer(copy.deepcopy(base)).eval(); local=copy.deepcopy(cross);local.mode='local';off=copy.deepcopy(cross);off.mode='off'
    # Actual supplied WhiteMatter transcript bytes; not a language quality evaluation.
    x=torch.tensor(list(open(sys.argv[1] if len(sys.argv)>1 else '../What if all Transformer layers can reach each other.txt','rb').read()[:1024]),dtype=torch.long)[None]
    with torch.no_grad():
        z,s,reads=cross(x,trace=True); zz,ss=cross(x[:,:77],carry=True);buf=io.BytesIO();torch.save(tuple(ss),buf);buf.seek(0);from fabric import Carry
        restored=Carry(*torch.load(buf,weights_only=True)); tail,st=cross(x[:,77:],restored,carry=True)
        chunk=(z-torch.cat([zz,tail],dim=1)).abs().max().item()
        p=cross(x[:,:77]);prefix=(p-z[:,:77]).abs().max().item()
        _,short=cross(x[:,:97],carry=True)
        native=base(x);off_z=off(x);off_err=(native-off_z).abs().max().item()
        # Same weights and identical committed state; perturb deep source channel 1 only.
        _,pre=cross(x[:,:32],carry=True);b=pre.bank.clone();b[:,1,1]+=0.5;changed=pre._replace(bank=b)
        _,_,a=cross(x[:,32:33],pre,trace=True);_,_,b=cross(x[:,32:33],changed,trace=True)
        _,_,c=local(x[:,32:33],pre,trace=True);_,_,d=local(x[:,32:33],changed,trace=True)
        reach=(a[0]-b[0]).abs().max().item();control=(c[0]-d[0]).abs().max().item()
        assert chunk<2e-4 and prefix<2e-4 and off_err<2e-4 and reach>1e-4 and control==0 and size(s)==size(short)
    # Cross-depth gradient from shallow reader at block 2 into layer-2 writer at block 1.
    cross.train();cross.zero_grad();_,_,tr=cross(x[:,:64],trace=True);tr[0][:,32:].square().mean().backward();g=cross.write[1].weight.grad.abs().sum().item();assert g>0
    return dict(seed=seed,chunk_max_abs=chunk,prefix_max_abs=prefix,off_vs_native_max_abs=off_err,deep_to_shallow_delta=reach,local_control_delta=control,deep_writer_gradient_l1=g,state_bytes=size(s),native_bytes=size(s.native),fabric_bytes=size(s)-size(s.native),native_params=sum(p.numel() for p in base.parameters()),cross_params=sum(p.numel() for p in cross.parameters()),local_params=sum(p.numel() for p in local.parameters()))
if __name__=='__main__':
    rows=[check(seed) for seed in (17,29,43)];print(json.dumps(rows,indent=2));open('engineering_results.json','w').write(json.dumps(rows,indent=2)+'\n')
