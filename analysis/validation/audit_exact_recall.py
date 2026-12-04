from pathlib import Path
import gzip,json,numpy as np,statistics as st,math,csv,hashlib
P=Path(__file__).resolve().parents[2];V=P/'experiments/IJIT_V15';E=Path(__file__).resolve().parent;M=json.loads((V/'input/split_manifest.json').read_text());A=json.loads((V/'results/RQ_summary/actual_metrics.json').read_text());ix={(a['scale'],a['fold'],a['seed'],a['classes']):a for a in A}
def curve(pred):
 events=[];total=0
 for k,ps in pred.items():
  g=np.array([b[1:] for b in M['images'][k]['boxes'] if b[0]==0],float).reshape(-1,4);total+=len(g)
  a=np.array([p[1:] for p in ps if p[0]==0 and p[1]>=.0001],float).reshape(-1,5)
  if not len(a):continue
  a=a[np.argsort(-a[:,0],kind='stable')];b=a[:,1:];tp=np.zeros(len(a),dtype=int)
  if len(g):
   lo=np.maximum(b[:,None,:2],g[None,:,:2]);hi=np.minimum(b[:,None,2:],g[None,:,2:]);inter=np.maximum(hi-lo,0).prod(2)
   iou=inter/np.maximum((b[:,2:]-b[:,:2]).prod(1)[:,None]+(g[:,2:]-g[:,:2]).prod(1)[None,:]-inter,1e-9)
   used=set()
   for i in np.flatnonzero(iou.max(1)>=.5):
    row=iou[i].copy()
    if used:row[list(used)]=-1
    j=int(row.argmax())
    if row[j]>=.5:used.add(j);tp[i]=1
  events.append(np.column_stack((a[:,0],tp)))
 a=np.concatenate(events) if events else np.empty((0,2));a=a[np.argsort(-a[:,0],kind='stable')];t=np.cumsum(a[:,1],dtype=int);ends=np.flatnonzero(np.r_[a[:-1,0]!=a[1:,0],True]) if len(a) else []
 # only thresholds including complete score ties; earliest threshold for exact TP.
 d={}
 for i in ends:
  n=int(t[i]);d.setdefault(n,{'fp':int(i+1-n),'score':float(a[i,0])})
 return d,total,int(t[-1]) if len(t) else 0,len(a)-(int(t[-1]) if len(t) else 0)
out=[]; detail=[]
for s in (1.,.5,.25):
 for f in range(4):
  for k in (42,123,2025):
   curves=[];val=[];raw=[]
   for c in (2,3):
    v=1 if f==3 else 2; path=V/f'results/fold{f}/version{v}/results/fold{f}_seed{k}_c{c}_scale{s}_predictions.json.gz'
    with gzip.open(path,'rt') as fp:p=json.load(fp)
    a=ix[s,f,k,c];d,n,tp,fp=curve(p['test']);assert (tp,fp,n-tp)==tuple(a['test'][j] for j in ['tp','fp','fn']),(s,f,k,c,tp,fp,a['test'])
    curves.append(d)
    d,nv,tp,fp=curve(p['validation']);assert (tp,fp,nv-tp)==tuple(a['validation'][j] for j in ['tp','fp','fn'])
    val.append((d,nv));raw.append(p['test'])
   b,m=curves;common=sorted((set(b)&set(m))-{0})
   points=[{'tp':t,'recall':t/n,'fp_b':b[t]['fp'],'fp_m':m[t]['fp']} for t in common]
   wins=sum(z['fp_m']<z['fp_b'] for z in points);ties=sum(z['fp_m']==z['fp_b'] for z in points)
   r={'scale':s,'fold':f,'seed':k,'n_gt':n,'common_tp_count':len(points),'common_recall_max':max(common,default=0)/n,'wins':wins,'ties':ties,'mean_fp_b':st.mean(z['fp_b'] for z in points) if points else None,'mean_fp_m':st.mean(z['fp_m'] for z in points) if points else None,'targets':[],'validation_selected':[]}
   for target in (.05,.10,.20):
    t=math.ceil(n*target);x=next((z for z in points if z['tp']>=t),None);r['targets'].append(x)
    # choose minimum validation FP at earliest achievable TP >= target, then evaluate test at that frozen score.
    chosen=[]
    for j,(d,nv) in enumerate(val):
     t=math.ceil(nv*target);avail=[u for u in d if u>=t]
     if not avail:break
     th=d[min(avail)]['score'];filtered={key:[q for q in ps if q[1]>=th] for key,ps in raw[j].items()};_,ng,tp,fp=curve(filtered);chosen.append({'threshold':th,'tp':tp,'fp':fp,'fn':ng-tp,'precision':tp/max(tp+fp,1),'recall':tp/ng})
    r['validation_selected'].append(chosen if len(chosen)==2 else None)
   out.append(r);detail.append({'scale':s,'fold':f,'seed':k,'points':points})
 print('DONE SCALE',s,flush=True)
summary=[]
for s in (1.,.5,.25):
 a=[r for r in out if r['scale']==s];eligible=[r for r in a if r['common_tp_count']]
 z={'scale':s,'eligible_pairs':len(eligible),'mean_FP_wins_fraction_per_pair':st.mean(r['wins']/r['common_tp_count'] for r in eligible),'mean_FP_better_pairs':sum(r['mean_fp_m']<r['mean_fp_b'] for r in eligible),'mean_FP_tied_pairs':sum(r['mean_fp_m']==r['mean_fp_b'] for r in eligible),'median_common_recall_max':st.median(r['common_recall_max'] for r in a),'targets':[],'validation_selected':[]}
 for j,target in enumerate((.05,.10,.20)):
  q=[r['targets'][j] for r in a if r['targets'][j] is not None]
  z['targets'].append({'minimum_recall':target,'pairs':len(q),'wins':sum(x['fp_m']<x['fp_b'] for x in q),'ties':sum(x['fp_m']==x['fp_b'] for x in q),'fp_b':sum(x['fp_b'] for x in q),'fp_m':sum(x['fp_m'] for x in q)})
  q=[r['validation_selected'][j] for r in a if r['validation_selected'][j] is not None]
  z['validation_selected'].append({'target':target,'pairs':len(q),'fp_wins':sum(m['fp']<b['fp'] for b,m in q),'joint_wins':sum(m['fp']<b['fp'] and m['tp']>=b['tp'] for b,m in q),'precision_wins':sum(m['precision']>b['precision'] for b,m in q),'macro_recall_b':st.mean(b['recall'] for b,m in q) if q else None,'macro_recall_m':st.mean(m['recall'] for b,m in q) if q else None})
 summary.append(z)
receipt={'scope':'Post hoc exact score sweep, 144 prediction splits checked against original TP/FP/FN. No training or inference. Test diagnostic is not a deployable threshold; secondary validation-calibrated low-recall sensitivity is post hoc and not confirmation. Equal TP counts per pair, not common sensitivity across pairs. All score ties included. Pair average FP over shared attainable positive TP levels, not independent observations.','summary':summary,'pairs':out,'curves':detail}
(E/'Exact_Recall_Superiority_Audit.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2),flush=True)
