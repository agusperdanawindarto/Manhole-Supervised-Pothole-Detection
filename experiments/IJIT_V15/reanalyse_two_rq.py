import json, pathlib, statistics as st, itertools, csv, math
from scipy.stats import t
P=pathlib.Path.cwd(); A=P/'experiments/IJIT_V15/results/RQ_summary/actual_metrics.json'; O=P/'experiments/IJIT_V15/results/Contribution_Realignment';O.mkdir(exist_ok=True)
a=json.loads(A.read_text()); ix={(r['fold'],r['seed'],r['scale'],r['classes']):r for r in a}; assert len(ix)==72
counts={0:492,1:722,2:205,3:86}
def metrics(r):
 z=r['test'];tp,fp,fn=z['tp'],z['fp'],z['fn']
 return {'fp':fp,'fp_per_image':fp/counts[r['fold']],'precision':z['precision'],'recall':z['recall'],'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,'mcr':z['mcr'],'ap50':r['ap']['pothole_ap50'],'ap5095':r['ap']['pothole_ap']}
rows=[]; summary=[]
for s in (1.,.5,.25):
 pairs=[(f,seed,metrics(ix[f,seed,s,2]),metrics(ix[f,seed,s,3])) for f in range(4) for seed in (42,123,2025)]
 result={'scale':s,'pairs':len(pairs),'total_fp_baseline':sum(x[2]['fp'] for x in pairs),'total_fp_proposed':sum(x[3]['fp'] for x in pairs),'metrics':{}}
 result['fp_reduction_relative']=1-result['total_fp_proposed']/result['total_fp_baseline']
 for k in pairs[0][2]:
  direct=-1 if k in ('fp','fp_per_image','mcr') else 1
  ds=[direct*(p[k]-b[k]) for f,seed,b,p in pairs]; fd=[st.mean(ds[j*3:j*3+3]) for j in range(4)]; mu=st.mean(fd); se=st.stdev(fd)/2;ci=[mu-t.ppf(.975,3)*se,mu+t.ppf(.975,3)*se]
  pv=sum(abs(st.mean([v*sgn for v,sgn in zip(fd,sg)]))>=abs(mu)-1e-12 for sg in itertools.product((-1,1),repeat=4))/16
  result['metrics'][k]={'baseline_macro':st.mean(b[k] for _,_,b,p in pairs),'proposed_macro':st.mean(p[k] for _,_,b,p in pairs),'beneficial_delta':mu,'wins':sum(d>1e-12 for d in ds),'ties':sum(abs(d)<=1e-12 for d in ds),'fold_wins':sum(d>1e-12 for d in fd),'fold_deltas':fd,'exploratory_fold_t95':ci,'exact_signflip_p_sensitivity':pv}
 for f,seed,b,p in pairs:rows.append({'scale':s,'fold':f,'seed':seed,**{'baseline_'+k:v for k,v in b.items()},**{'proposed_'+k:v for k,v in p.items()}})
 summary.append(result)
out={'analysis':'post hoc descriptive secondary analysis; original gates not changed','source':str(A),'fold_test_images':counts,'all_thresholds':sorted({r['test']['threshold'] for r in a}),'validation_target_pass_count':sum(r['validation']['target_reached'] for r in a),'scales':summary,'limitations':'Signflip and t intervals are exploratory sensitivity only: folds share training data; route independence unverified; no multiplicity-adjusted confirmatory inference. Lower FP at same score floor is not equal-recall benefit; no SOTA comparison. Macro averages equal weight fold-seed. Total FP summed over repeated seed evaluations, not unique events.'}
(O/'rq_realignment.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
with (O/'paired_metrics.csv').open('w',newline='',encoding='utf-8') as fp:
 w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for r in summary:
 print('SCALE',r['scale'],'FP',r['total_fp_baseline'],r['total_fp_proposed'],'REDUCTION',round(r['fp_reduction_relative']*100,2))
 for k,m in r['metrics'].items():print(k,round(m['baseline_macro'],6),round(m['proposed_macro'],6),'wins',m['wins'],'foldwins',m['fold_wins'],'CI', [round(v,6) for v in m['exploratory_fold_t95']], 'p',m['exact_signflip_p_sensitivity'])
print('THRESHOLDS',out['all_thresholds'],'VALIDATION PASS',out['validation_target_pass_count'])

