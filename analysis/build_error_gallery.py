from pathlib import Path
import json,zipfile,hashlib,io,base64
import numpy as np,cv2
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
P=Path(__file__).resolve().parents[1];R=P;O=R/'figures'/'visual_evaluation';O.mkdir(exist_ok=True)
V=P/'experiments/IJIT_V15'
m=json.loads((V/'input/split_manifest.json').read_text());z=zipfile.ZipFile(next((P/'data_raw/road_damage_static_audit').glob('*.zip')))
r=json.loads((R/'analysis/sample_prediction_records.json').read_text())
def sha(b):return hashlib.sha256(b).hexdigest()
def original(k):
 a=m['images'][k];b=z.read(a['file']);assert sha(b)==a['image_sha256']
 im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR);assert im.shape==(360,640,3)
 return im
def scale(im,s):
 if s==1:return im.copy()
 return cv2.resize(cv2.resize(im,(int(640*s),int(360*s)),interpolation=cv2.INTER_AREA),(640,360),interpolation=cv2.INTER_LINEAR)
def save(fig,n):
 buf=io.BytesIO();fig.savefig(buf,format='png',dpi=150,bbox_inches='tight',pad_inches=.09,facecolor='white');plt.close(fig)
 im=Image.open(buf).convert('RGB');im.thumbnail((1800,1600));im.save(O/n,quality=88,optimize=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none','pdf.fonttype':42})
fig,ax=plt.subplots(2,2,figsize=(9,5.8))
for a,s in zip(ax.flat,r['samples']):
 a.imshow(cv2.cvtColor(original(s['image_id']),cv2.COLOR_BGR2RGB));a.set_title('Fold '+str(s['fold'])+' | original image');a.axis('off')
fig.tight_layout();save(fig,'dataset_originals.jpg')
def iou(b,c):
 lo=np.maximum(b[:2],c[:2]);hi=np.minimum(b[2:],c[2:]);x=np.maximum(hi-lo,0).prod()
 return x/max((b[2:]-b[:2]).prod()+(c[2:]-c[:2]).prod()-x,1e-9)
def match(s,records):
 gt=[np.array(b[1:]) for b in s['ground_truth'] if b[0]==0];used=set();out=[]
 for x in sorted([x for x in records if x[0]==0 and x[1]>=.0001],key=lambda x:-x[1]):
  b=np.array(x[2:]);js=[j for j,c in enumerate(gt) if j not in used and iou(b,c)>=.5]
  if js:used.add(max(js,key=lambda j:iou(b,gt[j])))
  out.append((b,bool(js)))
 return out,[g for j,g in enumerate(gt) if j not in used],dict(tp=len(used),fp=len(out)-len(used),fn=len(gt)-len(used))
def box(ax,b,c,ls):
 x1,y1,x2,y2=b;ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor=c,linestyle=ls,linewidth=2))
def panel(ax,im,title):
 ax.imshow(cv2.cvtColor(im,cv2.COLOR_BGR2RGB));ax.axis('off');ax.set_title(title,fontsize=10)
def errors(ax,s,sc,c):
 q=s['predictions'][f'{sc}_{c}'];a,miss,count=match(s,q['records']);assert count==q['counts']
 panel(ax,scale(original(s['image_id']),sc),f"{'Baseline' if c==2 else 'Proposed'} | TP {count['tp']} / FP {count['fp']} / FN {count['fn']}")
 for b,t in ([x for x in a if x[1]]+[x for x in a if not x[1]][:6]):box(ax,b,'#51ff72' if t else '#ff4545','-' if t else '--')
 for b in miss:box(ax,b,'#ffdf40',':')
def gtpanel(ax,s,sc):
 panel(ax,scale(original(s['image_id']),sc),f"Fold {s['fold']} | {int(sc*100)}% | Ground truth")
 for c,*b in s['ground_truth']:box(ax,b,['#51ff72','#43d7ff','#ffad42'][int(c)],'-')
for first in [0,2]:
 fig,axs=plt.subplots(2,3,figsize=(12,5.7))
 for row,s in enumerate(r['samples'][first:first+2]):
  gtpanel(axs[row,0],s,1.);errors(axs[row,1],s,1.,2);errors(axs[row,2],s,1.,3)
 fig.legend(handles=[Line2D([0],[0],color='#209d41',lw=2,label='TP / GT pothole'),Line2D([0],[0],color='#cf2525',lw=2,ls='--',label='FP'),Line2D([0],[0],color='#c79800',lw=2,ls=':',label='FN (missed GT)'),Line2D([0],[0],color='#00a8ce',lw=2,label='GT crack'),Line2D([0],[0],color='#dc8500',lw=2,label='GT manhole')],loc='lower center',ncol=5,frameon=False,fontsize=9)
 fig.subplots_adjust(bottom=.10,top=.94,wspace=.04,hspace=.22);save(fig,f'errors_folds_{first}_{first+1}.jpg')
fig,axs=plt.subplots(3,3,figsize=(12,8.0))
s=r['samples'][0]
for j,sc in enumerate([1.,.5,.25]):
 gtpanel(axs[j,0],s,sc);errors(axs[j,1],s,sc,2);errors(axs[j,2],s,sc,3)
fig.legend(handles=[Line2D([0],[0],color='#209d41',lw=2,label='TP / GT pothole'),Line2D([0],[0],color='#cf2525',lw=2,ls='--',label='FP'),Line2D([0],[0],color='#c79800',lw=2,ls=':',label='FN (missed GT)')],loc='lower center',ncol=3,frameon=False)
fig.subplots_adjust(bottom=.07,top=.95,wspace=.04,hspace=.22);save(fig,'errors_multiresolution.jpg')
# actual per-image counts CSV for all 24 conditions, not aggregated or estimated.
import csv
with (O/'sample_errors.csv').open('w',encoding='utf-8',newline='') as f:
 w=csv.writer(f);w.writerow(['fold','image_id','seed','scale','policy','tp','fp','fn'])
 for s in r['samples']:
  for sc in [1.,.5,.25]:
   for c in [2,3]:
    q=s['predictions'][f'{sc}_{c}'];_,_,cnt=match(s,q['records']);assert cnt==q['counts'];w.writerow([s['fold'],s['image_id'],42,sc,'baseline' if c==2 else 'proposed',cnt['tp'],cnt['fp'],cnt['fn']])
receipt={'source_dataset':'https://doi.org/10.5281/zenodo.17834373','source_authors':'Giordani et al.','source_license':'CC BY 4.0, https://creativecommons.org/licenses/by/4.0/','source_license_evidence':'https://github.com/large-road-damage-datalake/road-damage-dataset-object-detection','modifications':'resize/compression, GT and prediction overlays, FN annotations, panel layout','selection_rule':r['sample_rule'],'no_new_inference':True,'score_floor':.0001,'iou_threshold':.5,'display':'all matched TP predictions; top 6 FP by confidence; all FN boxes; counts from all retained predictions','files':{f.name:{'bytes':f.stat().st_size,'sha256':sha(f.read_bytes())} for f in O.iterdir() if f.is_file()}}
(O/'regenerated_visual_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
print('FILES',[(f.name,f.stat().st_size) for f in O.iterdir()],flush=True)

