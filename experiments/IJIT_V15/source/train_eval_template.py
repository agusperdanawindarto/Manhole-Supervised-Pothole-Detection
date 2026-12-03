from pathlib import Path
import os,sys,zipfile,json,hashlib,time,random,math,csv,traceback,gzip,collections,contextlib,io
import numpy as np
import cv2
import torch
import torchvision
from torch.utils.data import Dataset,DataLoader
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

FOLD=__FOLD__
ROOT=Path('/kaggle/working')
OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
EPOCHS=40
BATCH=16
SEEDS=[42,123,2025]
SCALES=[1.0,0.5,0.25]
SOURCE_COMMIT='6ddff4824372906469a7fae2dc3206c7aa4bbaee'
T0=time.monotonic()
def write(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def locate(name):
    xs=list(Path('/kaggle/input').rglob(name))
    if len(xs)!=1:raise RuntimeError(f'Expected one {name}: {xs}')
    return xs[0]
assert torch.cuda.is_available(),'GPU required; no CPU fallback'
torch.set_num_threads(2);cv2.setNumThreads(0)
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
torch.use_deterministic_algorithms(True,warn_only=True)
device=torch.device('cuda:0')
manifest_path=locate('split_manifest.json')
source_zip=locate('yolox_source.zip')
source_meta=json.loads(locate('source_receipt.json').read_text())
assert sha(source_zip)==source_meta['sha256'] and source_meta['commit']==SOURCE_COMMIT
with zipfile.ZipFile(source_zip) as z:z.extractall(ROOT/'pinned_yolox')
sys.path.insert(0,str(ROOT/'pinned_yolox'))
from yolox.models import YOLOX,YOLOPAFPN,YOLOXHead
from yolox.utils import postprocess
M=json.loads(manifest_path.read_text())
assert sha(manifest_path)==source_meta['manifest_sha256']
fold=M['folds'][FOLD]; rows=M['images']
# Locate original author dataset, verify every retained image and label byte against frozen local manifest.
first=next(iter(rows.values()))
base=locate(Path(first['file']).name).parent.parent
assert (base/'labels-YOLO').is_dir()
for key,r in rows.items():
    im=base/'images'/Path(r['file']).name
    lab=base/'labels-YOLO'/Path(r['label_file']).name
    assert sha(im)==r['image_sha256'] and sha(lab)==r['label_sha256'],key
split={k:[x for x,r in rows.items() if r['group'] in gs] for k,gs in [('train',fold['train']),('val',[fold['val']]),('test',[fold['test']])]}
assert not (set(split['train'])&set(split['val']) or set(split['train'])&set(split['test']) or set(split['val'])&set(split['test']))
write('run_config.json',{'fold':fold,'counts':{k:len(v) for k,v in split.items()},'seeds':SEEDS,'scales':SCALES,'epochs':EPOCHS,'batch':BATCH,'model':'YOLOX-tiny architecture (depth .33 width .375), scratch, official source pinned','commit':SOURCE_COMMIT,'manifest_sha256':sha(manifest_path),'input':[384,640],'normalization':'BGR float32 0..255, bottom padding 114','augmentation':'deterministic horizontal flip p=.5; no mosaic/mixup','optimizer':'SGD momentum .9, weight_decay .0005, lr .0025, 3 epoch warmup then cosine, fixed final epoch','NMS':0.45,'score_floor':0.0001,'max_detections':300,'torch':torch.__version__,'torchvision':torchvision.__version__,'gpu':torch.cuda.get_device_name(0),'evaluation_scope':M['status'],'data_hash_verified':True})
print('DATA_AND_GPU_VERIFIED',fold, {k:len(v) for k,v in split.items()},flush=True)
class Road(Dataset):
    def __init__(self,keys,n,seed,train=False,scale=1):
        self.keys=keys;self.n=n;self.seed=seed;self.train=train;self.scale=scale;self.epoch=0
    def __len__(self):return len(self.keys)
    def __getitem__(self,i):
        k=self.keys[i];r=rows[k]
        im=cv2.imread(str(base/'images'/Path(r['file']).name))
        assert im is not None and im.shape[:2]==(360,640)
        if self.scale!=1:
            im=cv2.resize(cv2.resize(im,(int(640*self.scale),int(360*self.scale)),interpolation=cv2.INTER_AREA),(640,360),interpolation=cv2.INTER_LINEAR)
        flip=self.train and random.Random(self.seed*1000003+self.epoch*10007+i).random()<.5
        if flip:im=im[:,::-1]
        pad=np.full((384,640,3),114,np.uint8);pad[:360]=im
        labels=[]
        for c,x1,y1,x2,y2 in r['boxes']:
            if c>=self.n:continue
            if flip:x1,x2=640-x2,640-x1
            labels.append([c,(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1])
        return torch.from_numpy(pad.transpose(2,0,1).copy()).float(),torch.tensor(labels,dtype=torch.float32).reshape(-1,5),k
def collate(batch):
    xs,ys,ks=zip(*batch)
    t=torch.zeros(len(ys),max(1,max(len(y) for y in ys)),5)
    for i,y in enumerate(ys):t[i,:len(y)]=y
    return torch.stack(xs),t,list(ks)
def loader(ds,shuffle=False):
    g=torch.Generator().manual_seed(ds.seed+ds.epoch)
    return DataLoader(ds,batch_size=BATCH,shuffle=shuffle,generator=g,num_workers=2,collate_fn=collate,pin_memory=True,drop_last=False)
def seedall(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
def model(n):
    m=YOLOX(YOLOPAFPN(depth=.33,width=.375,in_channels=[256,512,1024]),YOLOXHead(n,width=.375,in_channels=[256,512,1024]))
    for mod in m.modules():
        if isinstance(mod,torch.nn.BatchNorm2d):mod.eps=1e-3;mod.momentum=.03
    m.head.initialize_biases(.01)
    return m
def iou(a,b):
    a=np.asarray(a,dtype=float).reshape(-1,4);b=np.asarray(b,dtype=float).reshape(-1,4)
    if not len(a) or not len(b):return np.zeros((len(a),len(b)))
    lo=np.maximum(a[:,None,:2],b[None,:,:2]);hi=np.minimum(a[:,None,2:],b[None,:,2:])
    it=np.maximum(hi-lo,0).prod(2)
    return it/np.maximum((a[:,2:]-a[:,:2]).prod(1)[:,None]+(b[:,2:]-b[:,:2]).prod(1)[None,:]-it,1e-9)
def infer(m,keys,n,seed,s):
    m.eval(); out={}
    with torch.no_grad():
        for x,_,ks in loader(Road(keys,n,seed,scale=s)):
            pred=m(x.to(device,non_blocking=True))
            res=postprocess(pred,n,conf_thre=.0001,nms_thre=.45,class_agnostic=False)
            for k,v in zip(ks,res):
                if v is None:out[k]=[];continue
                a=v.detach().cpu().numpy()
                a=a[np.argsort(-(a[:,4]*a[:,5]),kind='stable')][:300]
                rec=[]
                for x1,y1,x2,y2,obj,cls,c in a:
                    x1,x2=np.clip([x1,x2],0,640);y1,y2=np.clip([y1,y2],0,360)
                    if x2>x1 and y2>y1:rec.append([int(c),float(obj*cls),float(x1),float(y1),float(x2),float(y2)])
                out[k]=rec
    return out
def match_stats(pred):
    # fixed score order greedy match to actual potholes; then test unmatched boxes against eligible manholes.
    events=[];mans=set();total=0
    for k,ps in pred.items():
        gt=rows[k]['boxes'];p=[b[1:] for b in gt if b[0]==0];man=[b[1:] for b in gt if b[0]==2]
        eligible=[j for j in range(len(man)) if not len(p) or iou([man[j]],p).max()<.5]
        total+=len(p)
        mans.update((k,j) for j in eligible)
        used=set()
        for v in sorted([q for q in ps if q[0]==0],key=lambda a:-a[1]):
            overlaps=iou([v[2:]],p)[0]; choices=[j for j in range(len(p)) if j not in used and overlaps[j]>=.5]
            hit=bool(choices)
            if hit:used.add(max(choices,key=lambda j:overlaps[j]));hits=[]
            else:
                mo=iou([v[2:]],man)[0];hits=[(k,j) for j in eligible if mo[j]>=.5]
            events.append((v[1],int(hit),hits))
    return events,total,len(mans)
def at_threshold(stats,t):
    ev,total,nman=stats;tp=fp=0;confused=set()
    for score,hit,ms in ev:
        if score<t:continue
        tp+=hit;fp+=1-hit;confused.update(ms)
    return {'threshold':float(t),'tp':tp,'fp':fp,'fn':total-tp,'recall':tp/total if total else None,'precision':tp/(tp+fp) if tp+fp else 0.,'mcr':len(confused)/nman if nman else None,'manhole_confused':len(confused),'manhole_eligible':nman}
def threshold(stats):
    ev,total,_=stats
    target=math.ceil(.8*total)
    pos=sorted((e[0] for e in ev if e[1]),reverse=True)
    return (pos[target-1],True) if target>0 and len(pos)>=target else (.0001,False)
def ap(pred):
    ids={k:i+1 for i,k in enumerate(pred)}
    cats=[{'id':i+1,'name':n} for i,n in enumerate(['pothole','crack'])]
    gt=[];dt=[]
    for k,ps in pred.items():
        for c,x1,y1,x2,y2 in rows[k]['boxes']:
            if c<2:gt.append({'id':len(gt)+1,'image_id':ids[k],'category_id':c+1,'bbox':[x1,y1,x2-x1,y2-y1],'area':(x2-x1)*(y2-y1),'iscrowd':0})
        for c,score,x1,y1,x2,y2 in ps:
            if c<2:dt.append({'image_id':ids[k],'category_id':c+1,'score':score,'bbox':[x1,y1,x2-x1,y2-y1]})
    if not dt:return {'pothole_ap50':0.,'pothole_ap':0.,'crack_ap':0.}
    with contextlib.redirect_stdout(io.StringIO()):
        a=COCO();a.dataset={'info':{},'images':[{'id':v,'width':640,'height':360} for v in ids.values()],'annotations':gt,'categories':cats};a.createIndex()
        b=a.loadRes(dt);e=COCOeval(a,b,'bbox');e.params.maxDets=[1,10,100];e.evaluate();e.accumulate()
    pr=e.eval['precision']
    def av(x):
        x=x[x>=0];return float(x.mean()) if x.size else None
    return {'pothole_ap50':av(pr[0,:,0,0,2]),'pothole_ap':av(pr[:,:,0,0,2]),'crack_ap':av(pr[:,:,1,0,2])}
def run_one(seed,n,init):
    tag=f'fold{FOLD}_seed{seed}_c{n}';seedall(seed)
    m=model(n);sd=m.state_dict()
    for k,v in init.items():
        if k in sd and sd[k].shape==v.shape:sd[k]=v.clone()
        elif k in sd and k.startswith('head.cls_preds.') and sd[k].shape[0]==3 and v.shape[0]==2:sd[k][:2].copy_(v)
    m.load_state_dict(sd);m.to(device)
    opt=torch.optim.SGD(m.parameters(),lr=.0025,momentum=.9,weight_decay=.0005,nesterov=True)
    ds=Road(split['train'],n,seed,train=True)
    hist=[];t0=time.monotonic()
    # Fixed epoch count, no selection on held-out results.
    for epoch in range(EPOCHS):
        if time.monotonic()-T0>5.6*3600:raise RuntimeError('Fold time cap reached; do not report unfinished fit')
        ds.epoch=epoch;m.train()
        lr=.0025*(min(1,(epoch+1)/3) if epoch<3 else .05+.95*.5*(1+math.cos(math.pi*(epoch-3)/(EPOCHS-3))))
        for pg in opt.param_groups:pg['lr']=lr
        sums=collections.Counter();nb=0
        for x,y,_ in loader(ds,True):
            x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True)
            opt.zero_grad(set_to_none=True);losses=m(x,y);l=losses['total_loss']
            if not torch.isfinite(l):raise RuntimeError('Nonfinite loss '+tag)
            l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),10.);opt.step()
            for key,v in losses.items():sums[key]+=float(v.detach()) if torch.is_tensor(v) else float(v)
            nb+=1
        hist.append({'epoch':epoch+1,'lr':lr,**{k:v/nb for k,v in sums.items()}});write(tag+'_history.json',hist)
        print(tag,epoch+1,round(hist[-1]['total_loss'],5),flush=True)
    train_sec=time.monotonic()-t0
    torch.save({'model':m.state_dict(),'seed':seed,'classes':n,'fold':fold,'config':'run_config.json'},OUT/(tag+'.pth'))
    results=[]
    for s in SCALES:
        val=infer(m,split['val'],n,seed,s);vs=match_stats(val);t,ok=threshold(vs)
        test=infer(m,split['test'],n,seed,s);ts=match_stats(test)
        a=at_threshold(vs,t);b=at_threshold(ts,t);a['target_reached']=ok
        rec={'fold':FOLD,'seed':seed,'classes':n,'scale':s,'train_sec':train_sec,'validation':a,'test':b,'ap':ap(test)}
        results.append(rec);write(tag+'_metrics.json',results)
        with gzip.open(OUT/(tag+'_scale'+str(s)+'_predictions.json.gz'),'wt',encoding='utf-8') as f:json.dump({'validation':val,'test':test},f)
        grid=sorted(set(np.geomspace(.0001,1,120).tolist()+[t]))
        write(tag+'_scale'+str(s)+'_curve.json',[at_threshold(ts,x) for x in grid])
    del m,opt;torch.cuda.empty_cache()
    return results
def main():
    all_results=[]
    for seed in SEEDS:
        seedall(seed);initial={k:v.detach().clone() for k,v in model(2).state_dict().items()}
        for n in (2,3):
            all_results.extend(run_one(seed,n,initial))
            write('fold_metrics.json',all_results)
    paired=[]
    for seed in SEEDS:
        ds={}
        for s in SCALES:
            a=next(r for r in all_results if r['seed']==seed and r['classes']==2 and r['scale']==s)
            b=next(r for r in all_results if r['seed']==seed and r['classes']==3 and r['scale']==s)
            delta=a['test']['mcr']-b['test']['mcr']
            ds[s]=delta
            paired.append({'fold':FOLD,'seed':seed,'scale':s,'delta_mcr':delta,'baseline_recall':a['test']['recall'],'proposed_recall':b['test']['recall'],'both_validation_target_reached':a['validation']['target_reached'] and b['validation']['target_reached']})
        for q in paired:
            if q['seed']==seed:q['gamma']=q['delta_mcr']-ds[1.]
    write('rq_paired_effects.json',paired)
    write('completion.json',{'status':'COMPLETE','completed_fits':6,'fold':FOLD,'seconds':time.monotonic()-T0})
try:main()
except Exception as e:
    write('failure.json',{'error':str(e),'traceback':traceback.format_exc(),'seconds':time.monotonic()-T0});raise
