"""自动整段人物识别；不接受人物真值或参考音频。"""

# [comfyui-offline] 运行前内存预检与离线安全辅助加载
def _load_offline_mem_helper():
    import importlib.util as _iu, os as _os, sys as _sys
    _k = '_comfy_offline_mem_ca89e712fd'
    _m = _sys.modules.get(_k)
    if _m is None:
        _p = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '_offline_memory.py'))
        _sp = _iu.spec_from_file_location(_k, _p)
        _m = _iu.module_from_spec(_sp)
        _sys.modules[_k] = _m
        _sp.loader.exec_module(_m)
    return _m
_om = _load_offline_mem_helper()
from pathlib import Path
import argparse,json,time,hashlib
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from math import gcd
from pyannote.audio import Pipeline

def main():
 p=argparse.ArgumentParser();p.add_argument('audio');p.add_argument('--output',required=True);p.add_argument('--clustering',choices=['vbx','agglomerative'],default='vbx');p.add_argument('--crop-embedding-context',action='store_true')
 evidence_group=p.add_mutually_exclusive_group()
 evidence_group.add_argument('--count-evidence');evidence_group.add_argument('--minimum-from-diarization',type=Path)
 args=p.parse_args()
 root=Path(__file__).resolve().parent;out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(2);wave,sr=sf.read(args.audio,dtype='float32',always_2d=True);wave=wave.mean(axis=1)
 if sr!=16000:
  d=gcd(sr,16000);wave=resample_poly(wave,16000//d,sr//d).astype('float32')
 start=time.monotonic();pipeline=_om.guarded_hf_call(Pipeline.from_pretrained, root/'models/community-1').to(torch.device('cpu'))
 if args.crop_embedding_context:
  from crop_context_embedding import CroppedContextEmbedding
  pipeline._embedding=CroppedContextEmbedding(pipeline._embedding)
 if args.clustering == 'agglomerative':
  from pyannote.audio.pipelines.clustering import AgglomerativeClustering
  # 独立消融：0.6余弦距离等于0.4相似度，与已有归属最低相似度一致。
  # 不用真值人数，也不根据本次评分调参；不改变默认VBx路线。
  pipeline.clustering=AgglomerativeClustering(metric='cosine',constrained_assignment=True)
  pipeline.clustering.instantiate({'method':'average','threshold':0.6,'min_cluster_size':1})
 count_floor=None
 source_hash=hashlib.sha256(Path(args.audio).read_bytes()).hexdigest()
 if args.count_evidence:
  evidence=json.loads(Path(args.count_evidence).read_text())
  count_floor=max((int(window['predicted_count']) for window in evidence['windows']),default=1)
  if not 1<=count_floor<=5:raise ValueError('局部模型人数证据不合法')
 elif args.minimum_from_diarization:
  previous=json.loads(args.minimum_from_diarization.read_text(encoding='utf8'))
  if previous['source_sha256']!=source_hash:raise ValueError('复核时间表不属于本次音频')
  count_floor=len(set(previous['speaker_ids']))
  if count_floor<2:raise ValueError('人物复核需要已有至少两个自动标签')
 # 实验：局部自动分离发现的同时人数是全局人数下界，不提供真值人数。
 result=pipeline({'waveform':torch.from_numpy(wave)[None,:],'sample_rate':16000},**({'min_speakers':count_floor} if count_floor else {}))
 np.save(out/'speaker_embeddings.npy',result.speaker_embeddings)
 segments=[{'speaker':str(s),'start':float(t.start),'end':float(t.end)} for t,_,s in result.speaker_diarization.itertracks(yield_label=True)]
 report={'source_sha256':source_hash,'backend':'pyannote Community-1','clustering':args.clustering,'speaker_ids':sorted({x['speaker'] for x in segments}),'segments':segments,'elapsed_seconds':time.monotonic()-start,'num_speakers_supplied':False,'automatic_count_floor':count_floor,'count_evidence':args.count_evidence}
 if args.minimum_from_diarization:
  report['minimum_from_diarization']=str(args.minimum_from_diarization)
 report['crop_embedding_context']=args.crop_embedding_context
 (out/'diarization.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='segments'}))
if __name__=='__main__':main()
