from pathlib import Path
import json,hashlib,itertools,math,csv,statistics as st
import numpy as np
from scipy.stats import t
P=Path(__file__).resolve().parents[2];E=Path(__file__).resolve().parent;V=P/'experiments/IJIT_V15'
A=json.loads((V/'results/RQ_summary/actual_metrics.json').read_text());X=json.loads((E/'Exact_Recall_Superiority_Audit.json').read_text());I={(r['scale'],r['fold'],r['seed'],r['classes']):r for r in A}
assert len(I)==72 and len(X['pairs'])==36
# Verify source archives against the frozen inventory from the public reproducibility package.
inv=json.loads((P/'provenance/artifact_inventory.json').read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
checks=[]
for r in inv['predictions']:
 if 'IJIT_V15' in r['path']:
  p=P/r['path'];assert p.stat().st_size==r['bytes'] and sha(p)==r['sha256'],r['path'];checks.append(r)
assert len(checks)==72
assert '144' in X['scope']
counts={0:492,1:722,2:205,3:86}
resamples=np.array(list(itertools.product(range(4),repeat=4)))
signs=np.array(list(itertools.product([-1,1],repeat=4)))
def effect(d):
 a=np.asarray(d,dtype=float);n=len(a);assert n==4
 mean=float(a.mean());sd=float(a.std(ddof=1));half=float(t.ppf(.975,3)*sd/2)
 bm=a[resamples].mean(1)
 return {'fold_differences':a.tolist(),'mean':mean,'median':float(np.median(a)),'sd':sd,'paired_dz':mean/sd if sd>0 else None,'t95_sensitivity':[mean-half,mean+half],'fold_bootstrap_percentile95_sensitivity':np.quantile(bm,[.025,.975]).tolist(),'bootstrap_positive_fraction':float((bm>0).mean()),'exact_signflip_p_sensitivity':float((np.abs((signs*a).mean(1))>=abs(mean)-1e-12).mean()),'positive_folds':int((a>0).sum()),'leave_one_fold_out_means':[float(np.delete(a,j).mean()) for j in range(4)]}
def ms(z,n):
 tp,fp,fn=[z[k] for k in ['tp','fp','fn']]
 return {'FP_per_image':fp/n,'precision_pp':100*tp/max(tp+fp,1),'recall_pp':100*tp/(tp+fn),'F1_pp':100*2*tp/max(2*tp+fp+fn,1),'MCR_pp':100*z['mcr']}
scales=[];rows=[];primary=[]
for s in (1.,.5,.25):
 pairs=[(f,k,I[s,f,k,2]['test'],I[s,f,k,3]['test']) for f in range(4) for k in (42,123,2025)]
 z={'scale':s,'metrics':{},'cost':[]}
 for key in ms(pairs[0][2],counts[0]):
  diffs=[(ms(b,counts[f])[key]-ms(m,counts[f])[key])*(1 if key in ['FP_per_image','MCR_pp'] else -1) for f,k,b,m in pairs]
  d=[st.mean(diffs[3*f:3*f+3]) for f in range(4)]
  q=effect(d);q['pair_wins']=sum(x>1e-12 for x in diffs);q['baseline_macro']=st.mean(ms(b,counts[f])[key] for f,k,b,m in pairs);q['proposed_macro']=st.mean(ms(m,counts[f])[key] for f,k,b,m in pairs)
  z['metrics'][key]=q
  if key in ['FP_per_image','precision_pp']:primary.append(q)
 # Benefit = avoided FP - lambda * additional FN, positive favors M.
 dfp=[b['fp']-m['fp'] for f,k,b,m in pairs];dfn=[b['fn']-m['fn'] for f,k,b,m in pairs]
 pooled_fp=sum(dfp);pooled_fn=sum(dfn)
 macro_fp=st.mean(d/counts[f] for d,(f,k,b,m) in zip(dfp,pairs));macro_fn=st.mean(d/counts[f] for d,(f,k,b,m) in zip(dfn,pairs))
 z['cost_coefficients']={'pooled_fp_saved':pooled_fp,'pooled_fn_saved':pooled_fn,'macro_fp_saved_per_image':macro_fp,'macro_fn_saved_per_image':macro_fn,'pooled_break_even_lambda':-pooled_fp/pooled_fn if pooled_fn<0 else None,'macro_break_even_lambda':-macro_fp/macro_fn if macro_fn<0 else None}
 for lam in (1,10,50,100,500,1000,2500):
  ds=[(dfp[j]+lam*dfn[j])/counts[f] for j,(f,k,b,m) in enumerate(pairs)]
  q=effect([st.mean(ds[3*f:3*f+3]) for f in range(4)])
  z['cost'].append({'lambda_FN_over_FP':lam,'pooled_benefit':pooled_fp+lam*pooled_fn,'macro_benefit_per_image':q['mean'],'fold_positive':q['positive_folds'],'pair_positive':sum(x>1e-12 for x in ds),'fold_bootstrap_sensitivity':q['fold_bootstrap_percentile95_sensitivity']})
 z['pareto']={'FP_strict_lower_TP_not_lower':sum(a>0 and b>=0 for a,b in zip(dfp,dfn)),'both_strict':sum(a>0 and b>0 for a,b in zip(dfp,dfn)),'baseline_FP_strict_lower_TP_not_lower':sum(a<0 and b<=0 for a,b in zip(dfp,dfn))}
 # Diagnostic equal-recall comparison; native 5% has complete support across all 12 pairs.
 ex=[r for r in X['pairs'] if r['scale']==s];eligible=[r for r in ex if r['targets'][0] is not None];z['matched_recall_5pct']={'coverage':len(eligible),'FP_wins':sum(r['targets'][0]['fp_m']<r['targets'][0]['fp_b'] for r in eligible),'FP_B':sum(r['targets'][0]['fp_b'] for r in eligible),'FP_M':sum(r['targets'][0]['fp_m'] for r in eligible)}
 if len(eligible)==12:
  z['matched_recall_5pct']['fold_effect']=effect([st.mean((r['targets'][0]['fp_b']-r['targets'][0]['fp_m'])/counts[f] for r in eligible if r['fold']==f) for f in range(4)])
 scales.append(z)
# Holm for six primary descriptive contrasts; no confirmatory claim even under ideal exchangeability.
order=sorted(range(len(primary)),key=lambda j:primary[j]['exact_signflip_p_sensitivity']);mx=0
for i,j in enumerate(order):
 mx=max(mx,min(1,(len(order)-i)*primary[j]['exact_signflip_p_sensitivity']));primary[j]['holm_p_sensitivity']=mx
out={'scope':'Post hoc secondary statistical gate; 72 original prediction archives SHA-256 verified against provenance inventory; prior exact-score audit reproduced 144 validation/test TP/FP/FN counts, reused here without new training/inference. 72 actual evaluation records, 36 matched pairs; folds are proxy groups, repeated seeds averaged within each fold. No verified independent routes; training sets overlap. All inference sensitivity conditional on unverified exchangeability; bootstrap enumerates all 4^4 ordered resamples of four observed fold effects, not independent new data or valid population CI. Paired dz = mean fold difference / sample SD of fold differences; sign convention positive favors proposed. Six primary descriptive contrasts FP/image and precision at 3 scales; Holm adjusted sign-flip sensitivity. Cost lambda values illustrative, not measured economic or safety costs. No post hoc thresholds selected for deployment.','archives_verified':72,'exact_prior_audit_sha256':sha(E/'Exact_Recall_Superiority_Audit.json'),'metrics_source_sha256':sha(V/'results/RQ_summary/actual_metrics.json'),'bootstrap_resamples':256,'signflip_patterns':16,'scales':scales,'decision':'PASS_TRACEABILITY_AND_EFFECT_QUANTIFICATION; CONDITIONAL_DESCRIPTIVE_ADVANTAGE; CONFIRMATORY_SIGNIFICANCE_NOT_ESTABLISHED; GLOBAL_SUPERIORITY_NOT_ESTABLISHED'}
(E/'Statistical_Effect_Size_Gate.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf-8')
with (E/'Statistical_Effect_Size_Gate.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.writer(f);w.writerow(['scale','metric','baseline_macro','proposed_macro','beneficial_delta','paired_dz','t95_low','t95_high','bootstrap_low','bootstrap_high','signflip_p','holm_p','fold_wins','pair_wins'])
 for z in scales:
  for k,q in z['metrics'].items():w.writerow([z['scale'],k,q['baseline_macro'],q['proposed_macro'],q['mean'],q['paired_dz'],*q['t95_sensitivity'],*q['fold_bootstrap_percentile95_sensitivity'],q['exact_signflip_p_sensitivity'],q.get('holm_p_sensitivity',''),q['positive_folds'],q['pair_wins']])
for z in scales:
 print('SCALE',z['scale'],flush=True)
 for k,q in z['metrics'].items():print(k,'B/M',round(q['baseline_macro'],4),round(q['proposed_macro'],4),'effect',round(q['mean'],4),'dz',round(q['paired_dz'],4) if q['paired_dz'] is not None else None,'t95',np.round(q['t95_sensitivity'],4).tolist(),'boot',np.round(q['fold_bootstrap_percentile95_sensitivity'],4).tolist(),'p',q['exact_signflip_p_sensitivity'],'holm',q.get('holm_p_sensitivity'),'folds',q['positive_folds'],flush=True)
 print('COST',json.dumps(z['cost_coefficients']),'PARETO',z['pareto'],flush=True)
 for q in z['cost']:print('LAMBDA',q['lambda_FN_over_FP'],'pooled',q['pooled_benefit'],'macro',round(q['macro_benefit_per_image'],3),'folds',q['fold_positive'],'pairs',q['pair_positive'])
 print('MATCH',json.dumps(z['matched_recall_5pct']),flush=True)
print('GATE SAVED',flush=True)
