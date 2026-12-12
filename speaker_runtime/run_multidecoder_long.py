"""MultiDecoder 连续分离诊断：分块和相邻波形对齐，人物归属另由自动声纹完成。"""
from pathlib import Path
import argparse,itertools,json,time
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from math import gcd
from load_multidecoder import load_model
from mixture_gain import fit_mixture_gain
from speaker_decisions import choose_local_count
p=argparse.ArgumentParser();p.add_argument('audio');p.add_argument('--output',required=True);p.add_argument('--save-windows',action='store_true');p.add_argument('--diarization-count-evidence');a=p.parse_args()
r=Path(__file__).resolve().parent;out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
x,sr=sf.read(a.audio,dtype='float32',always_2d=True);x=x.mean(axis=1);original_seconds=len(x)/sr
d=gcd(sr,8000);x=resample_poly(x,8000//d,sr//d).astype('float32')
torch.set_num_threads(2);model=load_model(r)
segments=json.loads(Path(a.diarization_count_evidence).read_text())['segments'] if a.diarization_count_evidence else []
start_time=time.monotonic();window=48000;step=24000
result=np.zeros((5,len(x)),dtype='float32');weights=np.zeros(len(x),dtype='float32');decisions=[]
for start in range(0,len(x),step):
 end=min(start+window,len(x));clip=x[start:end]
 if np.max(np.abs(clip))<1e-6:continue
 padded=np.pad(clip,(0,max(0,window-len(clip))))
 with torch.inference_mode():
  separated,selector=model(torch.from_numpy(padded)[None])
  y=separated[0,-1].cpu().numpy()[:,:len(clip)]
  predicted_count=model.decoder_select.n_srcs[int(selector[0,-1].argmax())]
  raw_predicted_count=predicted_count
  # 自动时间表在窗内累计至少0.2秒的并发人数提供下界，非真实人数输入。
  boundaries=sorted({start/8000,end/8000}|{max(start/8000,min(end/8000,s[k])) for s in segments for k in ('start','end')})
  support={count:0.0 for count in range(2,6)}
  for left,right in zip(boundaries,boundaries[1:]):
   middle=(left+right)/2
   active=len({s['speaker'] for s in segments if s['start']<=middle<s['end']})
   for count in support:
    if active>=count:support[count]+=right-left
  count_floor=max([1]+[count for count,duration in support.items() if duration>=0.2])
  selected_count,count_decision=choose_local_count(selector[0,-1].cpu().numpy(), model.decoder_select.n_srcs, count_floor)
  if selected_count!=raw_predicted_count:
   # 上游参数虽名为ground_truth，这里只传自动推断下界，报告保留两者。
   separated,_=model(torch.from_numpy(padded)[None],ground_truth=[selected_count])
   y=separated[0,-1].cpu().numpy()[:,:len(clip)]
   predicted_count=selected_count
 # SI-SNR 模型允许逐源相位/尺度不确定；拟合原混音恢复物理增益，不逐轨做 RMS 放大。
 y,gains=fit_mixture_gain(y,clip)
 if a.save_windows:
  (out/'windows').mkdir(exist_ok=True)
  np.savez_compressed(out/'windows'/f'{start:010d}.npz',audio=y,start=start,sample_rate=8000)
 fit_residual=float(np.linalg.norm(clip-y.sum(axis=0))/max(np.linalg.norm(clip),1e-12))
 overlap=min(step,len(clip));perm=tuple(range(5))
 if start and weights[start:start+overlap].max()>0:
  previous=result[:,start:start+overlap]/np.maximum(weights[start:start+overlap],1e-8)
  corr=previous@y[:,:overlap].T
  corr/=np.maximum(np.linalg.norm(previous,axis=1)[:,None]*np.linalg.norm(y[:,:overlap],axis=1)[None,:],1e-9)
  perm=max(itertools.permutations(range(5)),key=lambda q:sum(corr[i,j] for i,j in enumerate(q)))
 y=y[list(perm)]
 weight=np.maximum(np.sin(np.linspace(0,np.pi,window,dtype='float32'))**2,1e-3)[:len(clip)]
 result[:,start:end]+=y*weight;weights[start:end]+=weight
 decisions.append({'start':start/8000,'end':end/8000,'predicted_count':predicted_count,**count_decision,'stream_permutation':perm,'mixture_fit_gains':gains,'mixture_relative_residual':fit_residual})
result/=np.maximum(weights,1e-8)
length=round(original_seconds*16000)
for i,track in enumerate(result):
 track=resample_poly(track,2,1);track=np.pad(track,(0,max(0,length-len(track))))[:length]
 if not np.isfinite(track).all():raise ValueError('Nonfinite stream')
 sf.write(out/f'stream_{i}.wav',track,16000,subtype='FLOAT')
report={'backend':'MultiDecoder DPRNN Namadgi','effective_sample_rate':8000,'stored_sample_rate':16000,'seconds':original_seconds,'elapsed_seconds':time.monotonic()-start_time,'output_kind':'five slots with automatically selected local count, NOT global speaker tracks','windows':decisions}
(out/'result.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='windows'}))
