from pathlib import Path
import csv,json
p=Path(__file__).resolve().parent
rows=list(csv.DictReader((p/"Full_PreNMS_Job_Validation.csv").open(encoding="utf-8")))
assert len(rows)==144 and len({r["file"] for r in rows})==144
assert sum(int(r["images"]) for r in rows)==54180
for r in rows:
    n=lambda k:int(r[k])
    assert n("images")==n("matching_agreement")==n("tp_fp_agreement")
    assert n("gt")-n("tp")==sum(n(k) for k in ("localization","floor_loss","nms_loss","cap_loss","class_loss","greedy_loss"))
    assert n("tp")==n("arch_tp") and n("fp")==n("arch_fp")
a=json.loads((p/"Full_PreNMS_Record_Validation.json").read_text())
for x in a["aggregate"]:
    q=[r for r in rows if r["split"]==x["split"] and int(r["classes"])==x["classes"] and float(r["scale"])==x["scale"]]
    assert len(q)==12
    for k in ("gt","raw_all","floor_all","nms_all","cap_all","cap_pothole","tp","fp","images","matching_agreement","tp_fp_agreement","localization","floor_loss","nms_loss","cap_loss","class_loss","greedy_loss"):
        assert sum(int(r[k]) for r in q)==x[k],k
print("PASS: public aggregate reconciliation, 144 jobs, 54,180 evaluations; not raw inference verification")
