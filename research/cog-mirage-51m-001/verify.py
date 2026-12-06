"""Engineering verification on real VOC training images; not training/evaluation."""
import argparse,json,platform,time,hashlib,sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import VOCDetection
from torchvision.datasets import voc
from torchvision.transforms import functional as TF
from model import CogPerception,parameter_report
voc.DATASET_YEAR_DICT['2007']['url']='https://thor.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar'

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--root',type=Path,default=Path('data'));p.add_argument('--device',choices=['cpu','cuda'],required=True);a=p.parse_args()
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA required; no fallback')
    dev=torch.device(a.device);torch.set_num_threads(2);torch.manual_seed(1011)
    a.root.mkdir(parents=True,exist_ok=True);ds=VOCDetection(a.root,year='2007',image_set='train',download=True)
    idx=[17,29];images=[];source=[]
    for i in idx:
        im,_=ds[i];images.append((TF.to_tensor(TF.resize(im.convert('RGB'),[512,512],antialias=True))-.5)/.5);source.append({'id':Path(ds.images[i]).stem,'sha256':hashlib.sha256(Path(ds.images[i]).read_bytes()).hexdigest()})
    x=torch.stack(images).to(dev);result={'scope':'untrained engineering checks on real train images; no performance or accuracy claim','torch':torch.__version__,'device':a.device,'hardware':torch.cuda.get_device_name(dev) if dev.type=='cuda' else platform.processor() or platform.machine(),'images':source,'models':[]}
    ids=torch.tensor([[256]+list(b'describe image:')]*len(x),device=dev)
    for mode in ['relational','attention']:
        model=CogPerception(mode).to(dev).eval();rep=parameter_report(model);print(json.dumps({'parameter_report':rep}),flush=True)
        assert 50_800_000<=rep['total']<=51_800_000,rep
        if mode=='relational':assert not any(isinstance(m,torch.nn.MultiheadAttention) for m in model.modules())
        dense,cache=model(x)
        objects=model.select(dense,k=8);texts=model.select(dense,k=8,text=True)
        k=min(len(o['boxes']) for o in objects);r=min(len(o['boxes']) for o in texts)
        assert k>0 and r>0
        coeff=torch.stack([o['mask_coefficients'][:k] for o in objects])
        boxes=torch.stack([o['boxes'][:r] for o in texts])
        region=torch.stack([o['region_features'][:2] for o in objects]);assert region.shape[1]==2
        mask=model.masks(dense['mask_basis'],coeff);ocr=model.read_text(cache,boxes)
        full,state=model.decode(cache,ids);_,first=model.decode(cache,ids[:,:5]);rest,state2=model.decode(cache,ids[:,5:],state=first)
        delta=float((full[:,5:]-rest).abs().max());print(json.dumps({'mode':mode,'float32_cached_max_abs_error':delta,'initial_test_atol':1e-5}),flush=True)
        # Original stricter float32 check failed on 2/5676 elements; preserve raw error.
        # Bound absolute FP32 error separately and test algebra in float64 below.
        if delta>1e-4:raise AssertionError('FP32 cached logit error above engineering bound')
        for st,st2 in zip(state,state2):torch.testing.assert_close(st,st2,rtol=1e-4,atol=1e-5)
        named,_=model.decode(cache,ids,regions=region[:,:1]);relation,_=model.decode(cache,ids,regions=region)
        outputs={'boxes':dense['boxes'],'class_logits':dense['class_logits'],'textness':dense['textness_logits'],'masks':mask,'ocr_ctc':ocr,'scene_byte_logits':full,'region_byte_logits':named,'relation_byte_logits':relation}
        assert all(torch.isfinite(v).all().item() for v in outputs.values())
        # Test the recurrence at higher precision without changing the architecture.
        model.language.double();mem64=cache['memory'].double()
        f64,s64=model.language(ids,mem64);_,p64=model.language(ids[:,:5],mem64);r64,q64=model.language(ids[:,5:],mem64,state=p64)
        err64=float((f64[:,5:]-r64).abs().max());torch.testing.assert_close(f64[:,5:],r64,rtol=1e-9,atol=1e-9)
        for st,st2 in zip(s64,q64):torch.testing.assert_close(st,st2,rtol=1e-9,atol=1e-9)
        rep.update({'outputs':{k:list(v.shape) for k,v in outputs.items()},'parameter_match_target':51_300_000,'cached_decode_max_abs_error':delta,'float64_cached_decode_max_abs_error':err64,'decoder_state_bytes_per_image':sum(s[0].numel()*s.element_size() for s in state),'retained_image_cache_bytes_per_image':sum(v[0].numel()*v.element_size() for v in cache.values()),'no_weight_updates':True})
        result['models'].append(rep);del model,dense,cache,outputs,mask,ocr,full,rest,named,relation
    assert abs(result['models'][0]['total']-result['models'][1]['total'])/51_300_000<.001
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
