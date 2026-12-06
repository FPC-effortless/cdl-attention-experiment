"""Run with exact PR159 model.py in the same directory or PYTHONPATH.
python audit_native.py. No training or benchmark claims.
"""
import torch
from model import NativeLM
from fusion import GeoBus,FusedHH

def main():
    torch.set_num_threads(1); torch.manual_seed(17)
    m=FusedHH(NativeLM('HH'),GeoBus()).eval()
    x=torch.randint(256,(1,97)); altered=x.clone(); altered[:,45:]=torch.randint(256,(1,52))
    with torch.no_grad():
        y,s=m(x,carry=True); other=m(altered)
        a,t=m(x[:,:45],carry=True); b,t=m(x[:,45:],t,carry=True)
        torch.testing.assert_close(y[:,:45],other[:,:45],rtol=1e-4,atol=1e-5)
        torch.testing.assert_close(y,torch.cat([a,b],1),rtol=1e-4,atol=1e-5)
    print('Native integration audit passed; max resume error:',(y-torch.cat([a,b],1)).abs().max().item())
if __name__=='__main__': main()
