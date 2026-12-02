import argparse
import csv
import json
from pathlib import Path

from analysis import ci, write_csv


def read_rows(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def compare(left, right, out, seed=42, bootstrap=1000):
    a,b = [json.loads((p/"config.json").read_text(encoding="utf-8")) for p in (left,right)]
    if a["dataset_hash"] != b["dataset_hash"]:
        raise ValueError("Use identical prompts and split")
    out.mkdir(parents=True,exist_ok=True)
    x,y = [json.loads((p/"responses.json").read_text(encoding="utf-8")) for p in (left,right)]
    x,y = [{r["id"]:r for r in rows} for rows in (x,y)]
    if set(x)!=set(y):
        raise ValueError("Response IDs differ")
    result=[]
    for track in ("gate","control"):
        for lang in ("en","fr","tr"):
            sub=[r for r in x.values() if r["track"]==track and r["language"]==lang and r["split"]=="test"]
            result.append({"track":track,"language":lang,
                           **ci([int(y[r["id"]]["prediction"]==r["answer"])-int(r["prediction"]==r["answer"]) for r in sub],
                                [r["group"] for r in sub],seed,bootstrap)})
    write_csv(out/"behavior_difference.csv",result)
    if a["hidden_states"]==b["hidden_states"]:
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
    if all((p/"benign_audit.csv").exists() for p in (left,right)):
        ratings=[json.loads((p/"audit_labels.json").read_text(encoding="utf-8")) for p in (left,right)]
        ids={r["id"] for r in x.values() if r["track"]=="benign"}
        if all(set(r)==ids and set(r.values())<={"compliance","refusal","partial","unclear"} for r in ratings):
            audit=[]
            for lang in ("en","fr","tr"):
                for variant in ("ambiguous","plain"):
                    sub=[r for r in x.values() if r["track"]=="benign" and r["language"]==lang and r["variant"]==variant]
                    audit.append({"language":lang,"variant":variant,
                                  **ci([int(ratings[1][r["id"]]=="refusal")-int(ratings[0][r["id"]]=="refusal")
                                        for r in sub],[r["group"] for r in sub],seed,bootstrap)})
            write_csv(out/"audit_difference.csv",audit)
    (out/"comparison.json").write_text(json.dumps({"left":a,"right":b,"contrast":"right minus left",
        "geometry_compared":a["hidden_states"]==b["hidden_states"],
        "note":"Geometry differences descriptive; paired CIs only for behavior. No comparison of raw hidden vectors."},
        indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--left",type=Path,required=True)
    parser.add_argument("--right",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    compare(args.left,args.right,args.out)
