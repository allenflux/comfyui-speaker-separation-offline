"""诊断修复：时间表仅支持其中一人时，减去另一轨重复携带的波形成分。"""
from pathlib import Path
import argparse
import json
import numpy as np
import soundfile as sf

parser=argparse.ArgumentParser()
parser.add_argument('--original',required=True)
parser.add_argument('--tracks',required=True)
parser.add_argument('--diarization',required=True)
parser.add_argument('--output',required=True)
args=parser.parse_args()
original,sr=sf.read(args.original,dtype='float32')
paths=sorted(Path(args.tracks).glob('SPEAKER_*.wav'));names=[p.stem for p in paths]
tracks=np.stack([sf.read(p,dtype='float32')[0] for p in paths]);corrected=tracks.copy()
if sr!=16000 or tracks.shape[1]!=len(original):raise ValueError('Expected aligned 16 kHz audio')
segments=json.loads((Path(args.diarization)/'diarization.json').read_text())['segments']
decisions=[]
for start in range(0,len(original),sr//2):
    end=min(len(original),start+sr//2);x=tracks[:,start:end]
    norm=np.linalg.norm(x,axis=1);scale=float(np.linalg.norm(original[start:end]))
    if scale<1e-4:continue
    active={s['speaker'] for s in segments if min(s['end'],end/sr)-max(s['start'],start/sr)>0.1}
    changed=set()
    for i in range(len(x)):
        for j in range(i+1,len(x)):
            if min(norm[i],norm[j])<scale*0.2:continue
            cosine=float(np.dot(x[i],x[j])/max(float(norm[i]*norm[j]),1e-12))
            if cosine<0.98:continue
            candidates=[k for k in [i,j] if names[k] in active]
            if len(candidates)!=1:
                decisions.append({'start':start/sr,'end':end/sr,'pair':[names[i],names[j]],'status':'ambiguous_retained','cosine':cosine})
                continue
            winner=candidates[0];loser=j if winner==i else i
            if loser in changed:continue
            gain=float(np.clip(np.dot(x[loser],x[winner])/max(float(np.dot(x[winner],x[winner])),1e-12),0,2))
            fade=np.ones(end-start,dtype='float32');edge=min(160,len(fade)//2)
            fade[:edge]=np.linspace(0,1,edge);fade[-edge:]=np.linspace(1,0,edge)
            corrected[loser,start:end]-=gain*x[winner]*fade
            changed.add(loser)
            decisions.append({'start':start/sr,'end':end/sr,'winner':names[winner],'corrected_track':names[loser],'status':'shared_component_subtracted','cosine':cosine,'gain':gain})
output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
for name,track in zip(names,corrected):sf.write(output/f'{name}.wav',track,sr,subtype='FLOAT')
sf.write(output/'residual.wav',original-corrected.sum(0),sr,subtype='FLOAT')
report={'status':'diagnostic_not_accepted','source_tracks':args.tracks,'method':'conservative common-waveform subtraction; unique component retained','decisions':decisions}
(output/'duplicate_suppression.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
