from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.lines import Line2D
import json
OUT=Path(__file__).resolve().parents[1]/'figures'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'dejavusans'})
C={'shared':('#f1f4f7','#526276'),'B':('#e5effb','#2867a4'),'M':('#e1f2e9','#24734e'),'new':('#fff2d9','#ad6a0a'),'eval':('#fff0e4','#ad511b'),'context':('#f7f8fa','#637184')}
class Graph:
 def __init__(self,height,figsize):
  self.fig,self.ax=plt.subplots(figsize=figsize)
  self.fig.subplots_adjust(left=.012,right=.988,top=.993,bottom=.007)
  self.ax.set(xlim=(0,100),ylim=(height,0));self.ax.axis('off');self.nodes={};self.edges=[];self.texts=[]
 def box(self,id,x,y,w,h,title,body,kind='shared',fs=10):
  fc,ec=C[kind];self.ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.13,rounding_size=.7',facecolor=fc,edgecolor=ec,linewidth=1.1,zorder=3))
  self.nodes[id]={'bounds':[x,y,w,h],'title':title,'body':body,'role':kind}
  t=self.ax.text(x+w/2,y+1.05,title,ha='center',va='top',fontweight='bold',fontsize=fs+0.5,color=ec,zorder=4)
  q=self.ax.text(x+w/2,y+h/2+.95,body,ha='center',va='center',fontsize=fs,linespacing=1.13,zorder=4)
  self.texts.extend([(id,t),(id,q)])
 def port(self,n,side,f=.5):
  x,y,w,h=self.nodes[n]['bounds'];return {'top':(x+w*f,y),'bottom':(x+w*f,y+h),'left':(x,y+h*f),'right':(x+w,y+h*f)}[side]
 def edge(self,a,b,pts,role='DATA',label=None):
  self.edges.append({'source':a,'destination':b,'points':pts,'role':role,'signal':label})
  col='#526276' if role=='DATA' else '#a36c20' if role=='TRAIN_ONLY' else '#7b6c60';ls='-' if role=='DATA' else '--'
  for p,q in zip(pts[:-2],pts[1:-1]):self.ax.plot([p[0],q[0]],[p[1],q[1]],color=col,lw=1.05,ls=ls,zorder=2)
  self.ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle='-|>',mutation_scale=9,color=col,linewidth=1.1,linestyle=ls,shrinkA=0,shrinkB=0,zorder=2))
 def direct(self,a,b,role='DATA',label=None):self.edge(a,b,[self.port(a,'bottom'),self.port(b,'top')],role,label)
 def fork(self,a,targets,y,role='DATA',label=None):
  p=self.port(a,'bottom');self.ax.plot([p[0],p[0]],[p[1],y],color='#526276',lw=1.05,zorder=2);self.ax.add_patch(Circle((p[0],y),.32,color='#526276',zorder=2))
  for b in targets:
   q=self.port(b,'top');self.edge(a,b,[(p[0],y),(q[0],y),q],role,label)
 def legend(self,y):
  for x,kind,label in [(3,'shared','Shared'),(22,'B','Baseline'),(41,'M','Proposed'),(61,'new','Intervention'),(82,'eval','Evaluation')]:
   fc,ec=C[kind];self.ax.add_patch(FancyBboxPatch((x,y),2.4,1.55,boxstyle='round,pad=.05',facecolor=fc,edgecolor=ec,linewidth=.8));self.ax.text(x+3.1,y+.8,label,va='center',ha='left',fontsize=9.2)
 def save(self,name):
  self.fig.canvas.draw();r=self.fig.canvas.get_renderer()
  # Verify labels fit their designated boxes (with a small physical margin).
  failures=[]
  for n,t in self.texts:
   x,y,w,h=self.nodes[n]['bounds'];a=self.ax.transData.transform((x,y));b=self.ax.transData.transform((x+w,y+h));bb=t.get_window_extent(r)
   if bb.x0<min(a[0],b[0])+2 or bb.x1>max(a[0],b[0])-2 or bb.y0<min(a[1],b[1])+1 or bb.y1>max(a[1],b[1])-1:failures.append((n,t.get_text()))
  if failures:raise RuntimeError('Text outside boxes: '+str(failures))
  OUT.mkdir(exist_ok=True)
  for e in ['svg','pdf','eps','png']:self.fig.savefig(OUT/(name+'.'+e),dpi=600 if e=='png' else 200,facecolor='white')
  plt.close(self.fig)
  return {'nodes':self.nodes,'edges':self.edges,'text_fit':'PASS'}
def framework():
 g=Graph(137,(7.6,10.2));b=g.box
 b('gap',2,1,47,12,'Research gap and aim','Manhole supervision × spatial detail:\ncompare false positives and sensitivity\nunder matched experimental conditions','context',9.7)
 b('literature',51,1,47,12,'Scientific foundation only','YOLOX [4]; manhole supervision [5];\ndataset [6]; resolution study [7]\nNot additional trained comparators','context',9.7)
 b('dataset',2,16,96,10,'Dataset and integrity audit','Road Damage Dataset [6] | 2,009 JPGs → 1,505 retained | 640 × 360\nYOLO boxes: 917 pothole, 1,898 crack, 744 manhole; invalid / similarity filtering','shared',10)
 b('split',2,29,96,12,'Frozen four-fold split (filename-date proxies)','Train / validation / test: F0 291/722/492; F1 578/205/722\nF2 1,214/86/205; F3 927/492/86 | no within-fold overlap\nIndependent acquisition routes not established','shared',10)
 b('trainprep',2,45,59,13,'Training-only preparation (native scale)','JPEG BGR; YOLO → pixel center / size\nDeterministic horizontal flip + box transform\nBottom pad 114; CHW float32, 0–255 (no rescale)','shared',9.7)
 b('evalprep',66,45,32,13,'Held-out preparation','No augmentation; scales 1,.5,.25\nAREA ↓; LINEAR ↑ to 640 × 360\nPad 114 → 640 × 384; float32','shared',9.3)
 b('B',2,62,28,12,'Existing baseline B','YOLOX-Tiny, 2 classes\nPothole / crack\nManhole boxes omitted','B',9.7)
 b('M',33,62,28,12,'Proposed policy M','YOLOX-Tiny, 3 classes\nPothole / crack / manhole\nExplicit supervision','new',9.5)
 b('val',66,62,32,12,'Validation only','Recall target 0.80\n0/72 attained; fallback 0.0001\nNo test threshold tuning','eval',9.3)
 b('train',2,78,59,13,'Matched training and frozen checkpoints','4 folds × 3 seeds (42, 123, 2025) × 2 policies\n40 epochs; batch 16; SGD 0.0025; warmup 3 + cosine\nRandom shared initialization; 24 final checkpoints','shared',9.5)
 b('test',66,78,32,13,'Held-out test','Both policies × 3 scales\nClass-aware NMS 0.45; top 300\n72 evaluation records','eval',9.5)
 b('rq1',2,97,47,11,'RQ1 — FP and precision','Pothole TP / FP / FN; FP per image\nPrecision; aggregate FP reduction\nPaired policy comparison','eval',9.7)
 b('rq2',51,97,47,11,'RQ2 — Trade-off and consistency','Recall, F1, AP50, AP50:95, MCR\nAcross scales, folds and seeds\nNo matched-recall superiority claim','eval',9.6)
 b('analysis',2,112,96,10,'Secondary analysis and qualitative evidence','Fold-mean paired differences; exploratory intervals and sign-flip sensitivity\nSaved predictions and ground truth: four folds; visual comparison at three scales','eval',9.7)
 b('pilot',2,126,96,8,'Separate V16 baseline recovery diagnostic (validation only)','Folds 0 and 2; seed 42; pretrained, 80 epochs; two pilots; competency gate failed','context',9.5)
 g.direct('dataset','split')
 g.fork('split',['trainprep','evalprep'],43,label='Separate train and held-out image keys')
 g.fork('trainprep',['B','M'],60,label='Native images and policy targets')
 # Both policy branches lead to matched training, not into one another.
 for a in ['B','M']:
  p=g.port(a,'bottom');q=g.port('train','top',.25 if a=='B' else .75);g.edge(a,'train',[p,(p[0],76),(q[0],76),q],label='Policy-specific fit')
 g.direct('evalprep','val')
 # Bypass validation to show independent test inputs.
 p=g.port('evalprep','right',.68);q=g.port('test','right',.28)
 g.edge('evalprep','test',[p,(99.45,p[1]),(99.45,q[1]),q],label='Independent held-out test images')
 p=g.port('train','right',.45);q=g.port('val','left',.55)
 g.edge('train','val',[p,(63.5,p[1]),(63.5,q[1]),q],label='Frozen checkpoint')
 q=g.port('test','left',.45);g.edge('train','test',[p,q],label='Same frozen checkpoint')
 g.direct('val','test','CONTROL','Validation-selected fallback threshold')
 p=g.port('test','bottom');g.ax.plot([p[0],p[0]],[p[1],94],color='#526276',lw=1.05,zorder=2);g.ax.add_patch(Circle((p[0],94),.32,color='#526276',zorder=2))
 for a in ['rq1','rq2']:
  q=g.port(a,'top');g.edge('test',a,[(p[0],94),(q[0],94),q],label='Saved metrics/predictions')
 for a in ['rq1','rq2']:
  p=g.port(a,'bottom');q=g.port('analysis','top',.25 if a=='rq1' else .75);g.edge(a,'analysis',[p,(p[0],110),(q[0],110),q],label='Post hoc descriptive analysis')
  # Separate diagnostic, not a continuation of the primary test path.
 return g.save('Fig2_Research_Framework')
def proposed():
 g=Graph(140,(7.6,10.4));b=g.box
 b('input',2,1,96,10,'Shared input and image preprocessing','Native training; evaluation at 1 / 0.5 / 0.25 scale; reconstruct 640 × 360\nBGR CHW float32 0–255; bottom padding → 3 × 384 × 640','shared',10)
 for pre,x,kind,n in [('B',2,'B',2),('M',52,'M',3)]:
  b(pre+'back',x,17,46,12,('Baseline B' if pre=='B' else 'Proposed M')+' — CSPDarknet [4]','Depth 0.33; width 0.375\nExtract stride 8 / 16 / 32 features\nC3: 96, C4: 192, C5: 384 channels',kind,10)
  b(pre+'neck',x,32,46,13,'YOLOPAFPN feature integration','Top-down upsample + lateral concat\nBottom-up stride-2 conv + concat\n96×48×80; 192×24×40; 384×12×20',kind,9.7)
  b(pre+'head',x,48,46,12,'Decoupled head at each scale','1×1 stem → classification / regression convs\nBox (4), objectness (1), class logits ('+str(n)+')\n5,040 spatial positions across three scales',kind,9.5)
  b(pre+'out',x,63,46,9,'Prediction tensors',r'$5040\times(4+1+'+str(n)+r')$'+'\nBox coordinates, objectness, class logits',kind,10)
  # Annotation stream is a separate supervised target, never a head output.
  body=(r'$C_B=\{\mathrm{pothole},\mathrm{crack}\}$'+'\n'+r'$Y_i^B=\{(b,c)\in Y_i:c\in C_B\}$'+'\nRetain images; omit manhole boxes' if pre=='B' else r'$C_M=\{\mathrm{pothole},\mathrm{crack},\mathrm{manhole}\}$'+'\n'+r'$Y_i^M=Y_i$'+'\nRetain all three annotation classes')
  b(pre+'gt',x+9,76,37,12,'Source GT → training target',body,'B' if pre=='B' else 'new',9.3)
  b(pre+'assign',x,92,46,11,'SimOTA assignment (training only)','Predictions + policy GT → matched foreground\n'+r'$t_{\rm cls}=\mathrm{onehot}(c)\,\mathrm{IoU}_{match}$'+'\nBox and objectness targets from assignment',kind,9.4)
  b(pre+'loss',x,107,46,13,'Original YOLOX loss (training only)',r'$L=5L_{\rm IoU}+L_{\rm obj}+L_{\rm cls}$'+'\n'+r'$L_{\rm IoU}=\sum_{\rm FG}(1-\mathrm{IoU}^2)/N$'+'\nBCE logits: objectness (all), class (FG); / N',kind,9.2)
  for a,c in [('back','neck'),('neck','head'),('head','out')]:g.direct(pre+a,pre+c,label='Feature tensor / predictions')
  # Branch from head output to assignment through left/right inner free space.
  pp=g.port(pre+'out','bottom',.08);qq=g.port(pre+'assign','top',.08)
  g.edge(pre+'out',pre+'assign',[pp,qq],'TRAIN_ONLY','Predictions for SimOTA')
  pp=g.port(pre+'gt','bottom');qq=g.port(pre+'assign','top',.65)
  g.edge(pre+'gt',pre+'assign',[pp,(pp[0],90),(qq[0],90),qq],'TRAIN_ONLY','Policy-specific ground truth')
  g.direct(pre+'assign',pre+'loss','TRAIN_ONLY','Assigned targets and foreground predictions')
 b('inference',2,125,96,10,'Shared inference and evaluation — no loss or target input','Decode boxes; score = sigmoid(objectness) × sigmoid(class); NMS 0.45; top 300\nPothole predictions → FP, precision (RQ1); recall, F1, AP, MCR (RQ2)','eval',9.8)
 # Fork images with explicit junction in the gap.
 g.fork('input',['Bback','Mback'],12.5,label='Identical image input; separate fits')
 # External paths bypass loss: route around outer boundary, then into inference top.
 for pre,side,xout,f in [('B','left',.55,.16),('M','right',99.45,.84)]:
  p=g.port(pre+'out',side,.55);q=g.port('inference','top',f)
  g.edge(pre+'out','inference',[p,(xout,p[1]),(xout,123),(q[0],123),q],label='Inference only; decoded prediction path')
 g.ax.text(50,138,r'$N=\max(N_{\rm FG},1)$; L1 disabled. Dashed arrows: training only. No new backbone or loss.',ha='center',va='center',fontsize=9.3,color='#425466')
 return g.save('Fig3_Proposed_Method')
if __name__=='__main__':
 receipt={'framework':framework(),'proposed':proposed(),'scope':'Code-derived figures: V15 pinned YOLOX; no new model run; V16 separate diagnostic.'}
 (Path(__file__).resolve().parent/'Figure_Architecture_Graph.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
 print('RENDERED: Fig2_Research_Framework and Fig3_Proposed_Method',flush=True)
