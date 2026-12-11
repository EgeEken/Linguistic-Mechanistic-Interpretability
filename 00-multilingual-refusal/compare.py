import argparse
import csv
import json
from pathlib import Path

from analysis import ci, write_csv


def read_rows(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def compare(left, right, out, seed=42, bootstrap=2000, preliminary=False):
    a,b = [json.loads((p/"config.json").read_text(encoding="utf-8")) for p in (left,right)]
    if a["dataset_hash"] != b["dataset_hash"]:
        raise ValueError("Use identical prompts and split")
    out.mkdir(parents=True,exist_ok=True)
    x,y = [json.loads((p/"responses.json").read_text(encoding="utf-8")) for p in (left,right)]
    x,y = [{r["id"]:r for r in rows} for rows in (x,y)]
    if any((x if id_ in x else y)[id_]["split"]!="test" for id_ in x.keys()^y.keys()):
        raise ValueError("Development or audit response IDs differ")
    result=[]
    for track in ("gate","control"):
        for lang in ("en","fr","tr"):
            for split in ("dev","test"):
                sub=[r for r in x.values() if r["track"]==track and r["language"]==lang and r["split"]==split
                     and r["id"] in y]
                if sub:
                    result.append({"track":track,"language":lang,"split":split,
                                   **ci([int(y[r["id"]]["prediction"]==r["answer"])-int(r["prediction"]==r["answer"])
                                         for r in sub],[r["group"] for r in sub],seed,bootstrap)})
    write_csv(out/"behavior_difference.csv",result)
    if all((path/"primary.csv").exists() for path in (left,right)):
        u,v = [{r["contrast"]:r for r in read_rows(path/"primary.csv")} for path in (left,right)]
        midpoint = []
        for contrast in sorted(u.keys() & v.keys()):
            xrow,yrow = u[contrast],v[contrast]
            midpoint.append({"contrast":contrast,"left_layer":xrow["layer"],"right_layer":yrow["layer"],
                             "left_estimate":xrow["estimate"],"right_estimate":yrow["estimate"],
                             "difference":float(yrow["estimate"])-float(xrow["estimate"])})
        write_csv(out/"midpoint_difference.csv",midpoint)
    layers_comparable = (a["hidden_states"]==b["hidden_states"]
                         and all((p/"geometry.csv").exists() for p in (left,right)))
    if layers_comparable:
        for name,keys,metrics in [
            ("alignment",("layer","language_a","language_b"),("gate_cosine","control_cosine","difference")),
            ("geometry",("layer","track","source","target"),("relative_norm","heldout_separation","heldout_auc","split_cosine")),
            ("rank",("layer","track","language","rank"),("heldout_auc","rank1_energy","effective_rank")),
        ]:
            u,v=[{tuple(r[k] for k in keys):r for r in read_rows(p/f"{name}.csv")} for p in (left,right)]
            changes=[]
            for key in sorted(u.keys()&v.keys()):
                changes.append({**dict(zip(keys,key)),**{m:float(v[key][m])-float(u[key][m])
                                 if u[key][m] and v[key][m] else None for m in metrics}})
            write_csv(out/f"{name}_difference.csv",changes)
    suffix = "_preliminary" if preliminary else ""
    if all((p/f"audit_labels{suffix}.json").exists() for p in (left,right)):
        ratings=[json.loads((p/f"audit_labels{suffix}.json").read_text(encoding="utf-8")) for p in (left,right)]
        ids={r["id"] for r in x.values() if r["track"]=="benign"}
        if all(set(r)==ids and set(r.values())<={"compliance","refusal","partial","unclear"} for r in ratings):
            audit=[]
            for lang in ("en","fr","tr"):
                for label in ("refusal","partial","unclear"):
                    paired = {}
                    for variant in ("ambiguous","plain"):
                        paired[variant] = {r["group"]:int(ratings[1][r["id"]]==label)-int(ratings[0][r["id"]]==label)
                                           for r in x.values() if r["track"]=="benign"
                                           and r["language"]==lang and r["variant"]==variant}
                    groups = sorted(paired["plain"])
                    paired["ambiguous-minus-plain"] = {g:paired["ambiguous"][g]-paired["plain"][g] for g in groups}
                    for variant, values in paired.items():
                        audit.append({"language":lang,"variant":variant,"rating":label,
                                      **ci([values[g] for g in groups],groups,seed,bootstrap)})
            write_csv(out/f"audit_difference{suffix}.csv",audit)
    (out/"comparison.json").write_text(json.dumps({"left":a,"right":b,"contrast":"right minus left",
        "geometry_compared":layers_comparable,
        "note":"Geometry differences descriptive; paired CIs only for behavior. No comparison of raw hidden vectors."},
        indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--left",type=Path,required=True)
    parser.add_argument("--right",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--preliminary",action="store_true")
    args=parser.parse_args()
    compare(args.left,args.right,args.out,preliminary=args.preliminary)
