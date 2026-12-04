from pathlib import Path
import json,gzip,hashlib,itertools,statistics as st
import numpy as np
P=Path(__file__).resolve().parents[2]; E=Path(__file__).resolve().parent; V=P/'experiments/IJIT_V15'
M=json.loads((V/'input/split_manifest.json').read_text())['images']
A=json.loads((V/'results/RQ_summary/actual_metrics.json').read_text())
thresholds=np.linspace(.5,.95,10);recalls=np.linspace(0,1,101)
# Independent implementation of COCO all-area, non-crowd, per-class maxDets=100.
# Stable score ordering and ties in GT matching follow COCOeval. No new inference.
def calc(pred,c):
 events=[];ng=0
 for k,ps in pred.items():
  gt=np.asarray([r[1:] for r in M[k]['boxes'] if r[0]==c],dtype=float).reshape(-1,4);ng+=len(gt)
  dt=np.asarray([r[1:] for r in ps if r[0]==c],dtype=float).reshape(-1,5)
  if not len(dt):continue
  dt=dt[np.argsort(-dt[:,0],kind='stable')[:100]]
  match=np.zeros((10,len(dt)),dtype=bool)
  if len(gt):
   b=dt[:,1:];lo=np.maximum(b[:,None,:2],gt[None,:,:2]);hi=np.minimum(b[:,None,2:],gt[None,:,2:])
   inter=np.maximum(hi-lo,0).prod(2);iou=inter/np.maximum((b[:,2:]-b[:,:2]).prod(1)[:,None]+(gt[:,2:]-gt[:,:2]).prod(1)[None,:]-inter,np.spacing(1))
   for h,thr in enumerate(thresholds):
    used=set()
    for j in np.flatnonzero(iou.max(1)>=thr):
     vals=iou[j].copy()
     if used:vals[list(used)]=-1
     ix=len(vals)-1-int(np.argmax(vals[::-1]))
     if vals[ix]>=thr:used.add(ix);match[h,j]=True
  events.append((dt[:,0],match))
 if ng==0:return None
 if not events:return [0.]*10
 scores=np.concatenate([e[0] for e in events]);matched=np.concatenate([e[1] for e in events],axis=1)[:,np.argsort(-scores,kind='stable')]
 tp=np.cumsum(matched,axis=1);fp=np.cumsum(~matched,axis=1)
 out=[]
 for a,b in zip(tp,fp):
  r=a/ng;p=a/(a+b+np.spacing(1));p=np.maximum.accumulate(p[::-1])[::-1]
  ix=np.searchsorted(r,recalls,side='left');q=np.zeros(101);ok=ix<len(p);q[ok]=p[ix[ok]]
  out.append(float(q.mean()))
 return out
rows=[]
for i,a in enumerate(A):
 f,k,c,s=[a[x] for x in ('fold','seed','classes','scale')];v=1 if f==3 else 2
 path=V/f'results/fold{f}/version{v}/results/fold{f}_seed{k}_c{c}_scale{s}_predictions.json.gz'
 with gzip.open(path,'rt') as h:pred=json.load(h)['test']
 p=calc(pred,0);q=calc(pred,1)
 new={'pothole_ap50':p[0],'pothole_ap':st.mean(p),'crack_ap':st.mean(q)}
 err={key:new[key]-a['ap'][key] for key in new}
 rows.append({'fold':f,'seed':k,'classes':c,'scale':s,'original':a['ap'],'recomputed':new,'difference':err})
 if (i+1)%12==0:print('AP',i+1,'/72',flush=True)
maxerr=max(abs(x) for r in rows for x in r['difference'].values())
ix={(r['scale'],r['fold'],r['seed'],r['classes']):r['recomputed'] for r in rows}
summary=[]
for s in (1.,.5,.25):
 z={'scale':s,'metrics':{}}
 for key in ['pothole_ap50','pothole_ap','crack_ap']:
  b=[100*ix[s,f,k,2][key] for f in range(4) for k in (42,123,2025)];m=[100*ix[s,f,k,3][key] for f in range(4) for k in (42,123,2025)]
  d=np.array([st.mean([m[j]-b[j] for j in range(3*f,3*f+3)]) for f in range(4)])
  signs=np.array(list(itertools.product([-1,1],repeat=4)))
  z['metrics'][key]={'baseline_macro_pct':st.mean(b),'proposed_macro_pct':st.mean(m),'delta_pp':float(d.mean()),'fold_deltas_pp':d.tolist(),'fold_wins':int((d>0).sum()),'pair_wins':sum(y>x for x,y in zip(b,m)),'signflip_p_sensitivity':float((np.abs((signs*d).mean(1))>=abs(d.mean())-1e-12).mean())}
 summary.append(z)
receipt={'scope':'Independent CPU reimplementation of COCO all-area bbox AP with per-class maxDets=100 and 101 recall samples, non-crowd labels; existing saved test predictions only. No training/inference. Exploratory fold comparisons, not confirmatory.','records':len(rows),'max_absolute_error':maxerr,'within_tolerance_1e_10':maxerr<=1e-10,'summary':summary,'rows':rows}
(E/'Independent_AP_Validation_Gate.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
print('RESULT',json.dumps({k:v for k,v in receipt.items() if k!='rows'}),flush=True)
