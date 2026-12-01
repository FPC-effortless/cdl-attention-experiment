"""Offline 44.1 kHz four-stem separator for recorded_train.py checkpoints.
Chunks overlap-add with independent state resets. Not a real-time streaming claim.
"""
import argparse,pathlib,json,numpy as np,soundfile as sf,torch
from recorded_train import MusicModel,SR,STEMS,FFT,HOP,stft,features,estimates,recon
@torch.no_grad()
def separate(m,a,device,seconds=4,overlap=.5):
 n=int(seconds*SR);step=int(n*(1-overlap));assert n>FFT and 0<step<=n
 samples=len(a);assert samples>0
 out=np.zeros((4,samples,2),np.float32);den=np.zeros(samples,np.float32);w=np.maximum(np.hanning(n).astype(np.float32),.01)
 for start in range(0,samples,step):
  q=a[start:start+n];valid=len(q);p=np.pad(q,((0,n-valid),(0,0)));x=torch.from_numpy(p.T.copy()[None]).to(device);z=stft(x);masks,_=m(features(z));y=recon(estimates(masks,z),n)[0].permute(0,2,1).cpu().numpy();out[:,start:start+valid]+=y[:,:valid]*w[None,:valid,None];den[start:start+valid]+=w[:valid]
  if start+valid>=samples:break
 return out/den[None,:,None]
def main():
 p=argparse.ArgumentParser();p.add_argument('audio',type=pathlib.Path);p.add_argument('--checkpoint',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True);p.add_argument('--device',default='cuda');p.add_argument('--seconds',type=float,default=4);p.add_argument('--overlap',type=float,default=.5);a=p.parse_args();assert 0<=a.overlap<1;torch.set_num_threads(1);device=torch.device(a.device);assert device.type!='cuda' or torch.cuda.is_available();x,sr=sf.read(a.audio,dtype='float32',always_2d=True);assert sr==SR and x.shape[1]==2,'expected 44.1 kHz stereo WAV; no silent resampling';ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True);assert ck['sample_rate']==SR and ck['fft']==FFT and ck['hop']==HOP and tuple(ck['stems'])==STEMS;m=MusicModel(ck['kind'],ck['ff']);m.load_state_dict(ck['state_dict']);m=m.to(device).eval();y=separate(m,x,device,a.seconds,a.overlap);a.out.mkdir(parents=True,exist_ok=True)
 for s,q in zip(STEMS,y):sf.write(a.out/(s+'.wav'),q,SR,subtype='FLOAT')
 err=float(np.max(np.abs(y.sum(0)-x)));(a.out/'verification.json').write_text(json.dumps({'samples':len(x),'sample_rate':SR,'max_reconstruction_error':err,'independent_chunk_resets':True,'checkpoint':str(a.checkpoint),'architecture':ck['kind']},indent=2));print('MIXTURE ERROR',err)
if __name__=='__main__':main()
