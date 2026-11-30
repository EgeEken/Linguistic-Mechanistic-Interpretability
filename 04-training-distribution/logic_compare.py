from logic_study.analysis import read_patches, cluster_bootstrap, ratio
from logic_study.data import read_json, write_json


def compare_logic(left,right,output,seed=42,n_boot=1000):
    a,b=(read_json(p/"patch_config.json") for p in (left,right))
    if a["baseline"]["dataset_hash"]!=b["baseline"]["dataset_hash"]:
        raise ValueError("Use identical logical datasets")
    formats=sorted(set(a["formats"])&set(b["formats"]))
    if len(formats)<2:
        raise ValueError("Need at least two common languages")
    def selected(directory,config):
        mid=config["baseline"]["n_layers"]//2
        return {(r["id"],r["variant"],r["source"],r["target"]):r for r in read_patches(directory)
                if r["control"]=="transfer" and r["layer"]==mid and r["source"] in formats and r["target"] in formats}
    x,y=selected(left,a),selected(right,b)
    result={"left":a["baseline"]["model"],"right":b["baseline"]["model"],
            "exploratory":a["exploratory"] or b["exploratory"],"common_formats":formats,"contrasts":[]}
    for target in formats:
        for source in formats:
            if source==target:
                continue
            cases=sorted({k[:2] for k in x.keys()&y.keys() if k[2:]==(source,target)
                          and (*k[:2],target,target) in x and (*k[:2],target,target) in y})
            values=[]
            for id_,v in cases:
                row={"id":id_}
                for side,records in (("a",x),("b",y)):
                    for direction,s in (("cross",source),("within",target)):
                        r=records[id_,v,s,target]
                        row[f"{side}_{direction}"]=[r["effect"],r["denominator"]]
                values.append(row)
            def value(r):
                return [*r["a_within"],*r["a_cross"],*r["b_within"],*r["b_cross"]]
            def gap(s):
                vals=[ratio(s[i],s[i+1]) for i in (0,2,4,6)]
                return None if any(v is None for v in vals) else float((vals[0]-vals[1])-(vals[2]-vals[3]))
            ci=cluster_bootstrap(values,value,gap,seed,n_boot)
            result["contrasts"].append({"source":source,"target":target,"n_cases":len(cases),
                                        "gap_left_minus_right":ci})
    write_json(output,result)
