from pathlib import Path
import json, gzip, zipfile, hashlib, collections, shutil, datetime
import numpy as np, cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
P=Path(__file__).resolve().parents[1]; V=P/'experiments/IJIT_V15'; O=P/'analysis'; F=P/'figures'
M=json.loads((V/'input/split_manifest.json').read_text()); rows=M['images']
Z=next((P/'data_raw/road_damage_static_audit').glob('*.zip'))
assert hashlib.sha256(Z.read_bytes()).hexdigest()==M['source_archive_sha256']
z=zipfile.ZipFile(Z); names=['Pothole','Crack','Manhole']; colors=['#62ff77','#4cddff','#ffb347']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none','ps.fonttype':42})
keys=[]
for f in M['folds']:
 ks=sorted(k for k,r in rows.items() if r['group']==f['test'] and any(b[0]==0 for b in r['boxes']))
 keys.append(next((k for k in ks if any(b[0]==2 for b in rows[k]['boxes'])),ks[0]))
def raw(k):
 r=rows[k];b=z.read(r['file']); assert hashlib.sha256(b).hexdigest()==r['image_sha256']
 a=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR);assert a.shape==(360,640,3)
 return a
def degrade(a,s):
 return a.copy() if s==1 else cv2.resize(cv2.resize(a,(int(640*s),int(360*s)),interpolation=cv2.INTER_AREA),(640,360),interpolation=cv2.INTER_LINEAR)
def panel(ax,a,title):
 ax.imshow(cv2.cvtColor(a,cv2.COLOR_BGR2RGB));ax.set_title(title,fontsize=9,pad=4);ax.axis('off')
def rect(ax,b,color,style='-',lw=1.6):
 x1,y1,x2,y2=b;ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor=color,linestyle=style,linewidth=lw))
def gt(ax,k):
 for c,*b in rows[k]['boxes']:rect(ax,b,colors[int(c)])
def save(fig,name):
 for ext in ('png','svg','pdf','eps'):fig.savefig(F/f'{name}.{ext}',dpi=320,bbox_inches='tight',pad_inches=.08,facecolor='white')
 plt.close(fig)
fig,axs=plt.subplots(2,2,figsize=(8,5.6))
for i,(ax,k) in enumerate(zip(axs.ravel(),keys)):
 panel(ax,raw(k),f'({chr(97+i)}) Fold {i} | {M["folds"][i]["test"]}')
 gt(ax,k)
fig.legend(handles=[Patch(facecolor='none',edgecolor=c,linewidth=2,label=n) for c,n in zip(colors,names)],loc='lower center',ncol=3,frameon=False)
fig.subplots_adjust(bottom=.12,top=.94,hspace=.20,wspace=.04);save(fig,'Dataset_Examples')
k=keys[0]; a=raw(k)
fig,axs=plt.subplots(2,2,figsize=(8,5.4))
for ax,s in zip(axs.ravel()[:3],[1,.5,.25]):
 panel(ax,degrade(a,s),f'{int(s*100)}%: {int(s*640)} x {int(s*360)} -> 640 x 360')
pad=np.full((384,640,3),114,np.uint8);pad[:360]=degrade(a,.25)
panel(axs[1,1],pad,'Quarter-scale reconstructed + padding (640 x 384)')
axs[1,1].axhline(359.5,color='white',lw=1,ls='--')
fig.subplots_adjust(top=.94,bottom=.02,hspace=.20,wspace=.04);save(fig,'Resolution_Simulation')
def iou(b,c):
 lo=np.maximum(b[:2],c[:2]);hi=np.minimum(b[2:],c[2:]);i=np.maximum(hi-lo,0).prod()
 return i/max((b[2:]-b[:2]).prod()+(c[2:]-c[:2]).prod()-i,1e-9)
def match(k,pred):
 g=[np.array(b[1:]) for b in rows[k]['boxes'] if b[0]==0];used=set();out=[]
 ps=sorted([x for x in pred if x[0]==0 and x[1]>=.0001],key=lambda x:-x[1])
 for x in ps:
  b=np.array(x[2:]);js=[j for j,c in enumerate(g) if j not in used and iou(b,c)>=.5]
  if js:used.add(max(js,key=lambda j:iou(b,g[j])))
  out.append({'box':x[2:],'score':x[1],'tp':bool(js)})
 return out,{'tp':len(used),'fp':len(out)-len(used),'fn':len(g)-len(used)}
receipt={'sample_rule':'first lexicographic held-out pothole image with manhole if available, otherwise first pothole image; no outcome-based selection','source_archive_sha256':M['source_archive_sha256'],'samples':[],'inference_performed':False,'training_performed':False}
for i,k in enumerate(keys):
 s={'fold':i,'image_id':k,'image_sha256':rows[k]['image_sha256'],'label_sha256':rows[k]['label_sha256'],'ground_truth_counts':dict(collections.Counter(names[int(b[0])] for b in rows[k]['boxes'])),'predictions':{}}
 for sc in (1.,.5,.25):
  for c in (2,3):
   v=1 if i==3 else 2;path=V/f'results/fold{i}/version{v}/results/fold{i}_seed42_c{c}_scale{sc}_predictions.json.gz'
   with gzip.open(path,'rt') as fp:pred=json.load(fp)['test'][k]
   boxes,counts=match(k,pred)
   s['predictions'][f'{sc}_{c}']={'counts':counts,'top6':boxes[:6],'source':str(path.relative_to(P)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
 receipt['samples'].append(s)
for start in (0,2):
 fig,axs=plt.subplots(2,3,figsize=(10,4.8))
 for j,s in enumerate(receipt['samples'][start:start+2]):
  i=s['fold'];k=s['image_id'];a=raw(k)
  panel(axs[j,0],a,f'Fold {i}: ground truth');gt(axs[j,0],k)
  for n,c in [(1,2),(2,3)]:
   q=s['predictions'][f'1.0_{c}'];cnt=q['counts'];label='B' if c==2 else 'M'
   panel(axs[j,n],a,f'{label}: TP {cnt["tp"]} | FP {cnt["fp"]} | FN {cnt["fn"]}')
   for box in q['top6']:rect(axs[j,n],box['box'],'#62ff77' if box['tp'] else '#ff4949','-' if box['tp'] else '--',1.5)
 fig.legend(handles=[Line2D([0],[0],color='#1e8c42',lw=2,label='Prediction: TP'),Line2D([0],[0],color='#cf3030',lw=2,ls='--',label='Prediction: FP'),Patch(facecolor='none',edgecolor='#009bb8',label='GT crack'),Patch(facecolor='none',edgecolor='#dc8500',label='GT manhole'),Patch(facecolor='none',edgecolor='#269a38',label='GT pothole')],loc='lower center',ncol=3,fontsize=8,frameon=False)
 fig.subplots_adjust(bottom=.16,top=.94,wspace=.05,hspace=.22);save(fig,f'Prediction_Examples_Folds_{start}_{start+1}')
# One fixed example across all scales, showing stored actual predictions (not re-inference).
s=receipt['samples'][0];a=raw(s['image_id']);fig,axs=plt.subplots(3,3,figsize=(10,7.0))
for j,sc in enumerate((1.,.5,.25)):
 panel(axs[j,0],degrade(a,sc),f'{int(sc*100)}%: ground truth');gt(axs[j,0],s['image_id'])
 for n,c in [(1,2),(2,3)]:
  q=s['predictions'][f'{sc}_{c}'];cnt=q['counts'];panel(axs[j,n],degrade(a,sc),f'{"B" if c==2 else "M"}: TP {cnt["tp"]} | FP {cnt["fp"]} | FN {cnt["fn"]}')
  for box in q['top6']:rect(axs[j,n],box['box'],'#62ff77' if box['tp'] else '#ff4949','-' if box['tp'] else '--',1.5)
fig.legend(handles=[Line2D([0],[0],color='#1e8c42',lw=2,label='TP'),Line2D([0],[0],color='#cf3030',lw=2,ls='--',label='FP')],loc='lower center',ncol=2,frameon=False,fontsize=9)
fig.subplots_adjust(top=.95,bottom=.08,wspace=.05,hspace=.22);save(fig,'Prediction_Multi_Resolution')
# fixed real example from the first sample's YOLO label, not invented
r=rows[keys[0]]; label=z.read(r['label_file']).decode('utf-8-sig').splitlines()[0];receipt['annotation_example']={'key':keys[0],'raw_yolo_line':label,'pixel_box':r['boxes'][0]}
receipt['group_counts']=M['counts'];receipt['exclusions']=dict(collections.Counter(t for rs in M['exclusions'].values() for t in rs))
(Path(__file__).resolve().parent/'Visual_Evidence_Receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
print('SAMPLES',keys,'annotation',label,r['boxes'][0])
for s in receipt['samples']:
 print(s['fold'],s['image_id'],s['ground_truth_counts'],[(k,q['counts']) for k,q in s['predictions'].items()])
print('SAVED',len(list(F.glob('*'))),flush=True)

