from pathlib import Path
import json,hashlib,zipfile,io,gzip,collections,statistics as st,math
import numpy as np
from PIL import Image,ImageDraw
P=Path(__file__).resolve().parent.parent; O=Path(__file__).resolve().parent
M=json.loads((P/'input/split_manifest.json').read_text()); rows=M['images']
sha=lambda x:hashlib.sha256(x).hexdigest()
Z=next((P.parent.parent/'data_raw/road_damage_static_audit').glob('*.zip'))
metrics=json.loads((P/'results/RQ_summary/actual_metrics.json').read_text())
report={'scope':'read-only V15 diagnostic; no model fit or tuning','manifest_sha256':sha((P/'input/split_manifest.json').read_bytes()),'archive_sha256':sha(Z.read_bytes()),'groups':M['counts'],'label_errors':[],'folds':[],'predictions':[]}
def iou(a,b):
 if not len(a) or not len(b):return np.zeros((len(a),len(b)))
 lo=np.maximum(a[:,None,:2],b[None,:,:2]); hi=np.minimum(a[:,None,2:],b[None,:,2:])
 inter=np.maximum(hi-lo,0).prod(2); return inter/np.maximum((a[:,2:]-a[:,:2]).prod(1)[:,None]+(b[:,2:]-b[:,:2]).prod(1)[None,:]-inter,1e-9)
def arr(v):return np.asarray(v,dtype=float).reshape(-1,4)
with zipfile.ZipFile(Z) as z:
 for k,r in rows.items():
  raw=z.read(r['label_file']); im=z.read(r['file'])
  if sha(raw)!=r['label_sha256'] or sha(im)!=r['image_sha256']:report['label_errors'].append([k,'hash'])
  if Image.open(io.BytesIO(im)).size!=(640,360):report['label_errors'].append([k,'shape'])
  expected=[]
  for line in raw.decode('utf-8-sig').splitlines():
   if not line.strip():continue
   c,x,y,w,h=map(float,line.split());expected.append([c,max(0,(x-w/2)*640),max(0,(y-h/2)*360),min(640,(x+w/2)*640),min(360,(y+h/2)*360)])
  if not np.allclose(np.asarray(expected).reshape(-1,5),np.asarray(r['boxes']).reshape(-1,5),rtol=0,atol=1e-8):report['label_errors'].append([k,'conversion'])
  for c,x1,y1,x2,y2 in r['boxes']:
   if c not in (0,1,2) or not (0<=x1<x2<=640 and 0<=y1<y2<=360):report['label_errors'].append([k,'bounds'])
 report['duplicate_hashes']=len(rows)-len({r['image_sha256'] for r in rows.values()})
 report['class_geometry']={}
 for c in range(3):
  boxes=arr([b[1:] for r in rows.values() for b in r['boxes'] if b[0]==c]); wh=boxes[:,2:]-boxes[:,:2]; area=wh.prod(1)
  report['class_geometry'][str(c)]={'count':len(boxes),'median_wh':np.median(wh,axis=0).tolist(),'small_area_lt_32sq':int((area<1024).sum()),'median_area':float(np.median(area))}
 for f in M['folds']:
  groups={k: {x for x,r in rows.items() if r['group'] in gs} for k,gs in [('train',f['train']),('validation',[f['val']]),('test',[f['test']])]}
  v=1 if f['id']==3 else 2; folder=P/f'results/fold{f["id"]}/version{v}/results'
  hist=[json.loads(x.read_text()) for x in folder.glob('*history.json')]
  report['folds'].append({'fold':f['id'],'split_counts':{k:len(x) for k,x in groups.items()},'split_overlap':sum(len(groups[x]&groups[y]) for x,y in [('train','validation'),('train','test'),('validation','test')]),'loss_finite':all(math.isfinite(r['total_loss']) for h in hist for r in h),'histories':len(hist),'epoch_counts':[len(h) for h in hist]})
  for file in sorted(folder.glob('*predictions.json.gz')):
   name=file.name; seed=int(name.split('_seed')[1].split('_')[0]); c=int(name.split('_c')[1].split('_')[0]); s=float(name.split('_scale')[1].split('_predictions')[0]); rec=next(r for r in metrics if (r['fold'],r['seed'],r['classes'],r['scale'])==(f['id'],seed,c,s))
   with gzip.open(file,'rt') as fp: pred=json.load(fp)
   for split in ['validation','test']:
    D=pred[split]; stats=collections.Counter(); scores=[]; cls=collections.Counter(); max_iou=[]; bad=0
    for k,ps in D.items():
     gt=rows[k]['boxes']; poth=arr([b[1:] for b in gt if b[0]==0]); man=arr([b[1:] for b in gt if b[0]==2]); q=np.asarray(ps,float).reshape(-1,6)
     stats['images']+=1;stats['cap300']+=len(q)==300;stats['potholes']+=len(poth)
     if len(q):
      bad+=int((~np.isfinite(q).all(1)|(q[:,2]<0)|(q[:,3]<0)|(q[:,4]>640)|(q[:,5]>360)|(q[:,4]<=q[:,2])|(q[:,5]<=q[:,3])|(q[:,1]<0)|(q[:,1]>1)|(q[:,0]<0)|(q[:,0]>=c)|(q[:,0]!=np.floor(q[:,0]))).sum())
      cls.update(map(int,q[:,0]));scores.extend(q[q[:,0]==0,1].tolist())
     t=rec[split]['threshold']; q=q[q[:,1]>=t]; p0=q[q[:,0]==0]; p0=p0[np.argsort(-p0[:,1],kind='stable')]
     ov=iou(p0[:,2:],poth); allov=iou(q[:,2:],poth)
     stats['pothole_localized_any_class']+=int((allov.max(0)>=.5).sum()) if len(q) else 0
     stats['pothole_localized_class0']+=int((ov.max(0)>=.5).sum()) if len(p0) else 0
     if len(poth):max_iou.extend(ov.max(0).tolist() if len(p0) else [0.]*len(poth))
     elig=np.flatnonzero(iou(man,poth).max(1)<.5) if len(poth) else np.arange(len(man)); stats['eligible']+=len(elig)
     mo=iou(p0[:,2:],man);used=set(); confused=set()
     for i in range(len(p0)):
      choices=[j for j in np.flatnonzero(ov[i]>=.5) if j not in used]
      if choices:used.add(max(choices,key=lambda j:ov[i,j]));stats['tp']+=1
      else:stats['fp']+=1;confused.update(j for j in elig if mo[i,j]>=.5)
     stats['confused']+=len(confused)
    match=all(stats[a]==rec[split][b] for a,b in [('tp','tp'),('fp','fp'),('eligible','manhole_eligible'),('confused','manhole_confused')]) and stats['potholes']-stats['tp']==rec[split]['fn']
    report['predictions'].append({'fold':f['id'],'seed':seed,'classes':c,'scale':s,'split':split,'keys_ok':set(D)==groups[split],'geometry_errors':bad,'metric_match':match,'stats':dict(stats),'class_counts':dict(cls),'pothole_score_quantiles':np.quantile(scores,[.5,.95,.99,1]).tolist() if scores else [],'median_best_iou':float(np.median(max_iou)) if max_iou else None})
   # save periodic progress only in diagnostic directory
  print('fold',f['id'],'audited',flush=True)
  (O/'diagnostic_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 # deterministic visual sample: first sorted test image containing pothole & manhole, or pothole, each fold
 canvas=Image.new('RGB',(3*640,4*390),'white'); draw=ImageDraw.Draw(canvas)
 visual=[]
 for f in M['folds']:
  keys=sorted(k for k,r in rows.items() if r['group']==f['test'] and any(b[0]==0 for b in r['boxes']))
  k=next((k for k in keys if any(b[0]==2 for b in rows[k]['boxes'])),keys[0]); visual.append(k)
  im=Image.open(io.BytesIO(z.read(rows[k]['file']))).convert('RGB')
  for col,c in enumerate([0,2,3]):
   tile=im.copy(); dr=ImageDraw.Draw(tile)
   if c==0:
    for cl,x1,y1,x2,y2 in rows[k]['boxes']:dr.rectangle((x1,y1,x2,y2),outline=['lime','cyan','orange'][cl],width=3)
   else:
    v=1 if f['id']==3 else 2
    with gzip.open(P/f'results/fold{f["id"]}/version{v}/results/fold{f["id"]}_seed42_c{c}_scale1.0_predictions.json.gz','rt') as fp: ps=json.load(fp)['test'][k]
    for cl,score,x1,y1,x2,y2 in sorted([b for b in ps if b[0]==0],key=lambda b:-b[1])[:10]:
     dr.rectangle((x1,y1,x2,y2),outline='red',width=2)
   canvas.paste(tile,(col*640,f['id']*390+25));draw.text((col*640+5,f['id']*390+5),f'Fold {f["id"]} {k} '+('GT' if c==0 else f'c{c} top10 pothole'),fill='black')
 canvas.save(O/'visual_sample.png');report['visual_sample_keys']=visual
(O/'diagnostic_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print('DONE',len(report['predictions']),flush=True)

