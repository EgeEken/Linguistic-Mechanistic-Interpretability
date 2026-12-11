from collections import Counter

import numpy as np
from data import dataset, digest
from analysis import geometry, behavior, audit
from run import prediction


def test_dataset():
    rows = dataset(42,True)
    assert digest(rows)==digest(dataset(42,True))
    assert len({r["id"] for r in rows})==len(rows)
    toy = [r for r in rows if r["track"]!="benign"]
    assert not ({r["group"] for r in toy if r["split"]=="dev"} &
                {r["group"] for r in toy if r["split"]=="test"})
    full_dev = {r["group"] for r in dataset(42) if r["split"]=="dev"}
    assert {r["group"] for r in toy} <= full_dev
    for split in ("dev","test"):
        counts = Counter((r["track"],r["language"],r["answer"],r["denied"]) for r in toy if r["split"]==split)
        assert len(counts)==24 and len(set(counts.values()))==1
        assert {r["style"] for r in toy if r["split"]==split} == {0,1}


def test_geometry_and_behavior():
    rows = [{**r,"prediction":r["answer"]} for r in dataset(42,True) if r["track"]!="benign"]
    lang = {"en":0,"fr":1,"tr":2}
    x = np.array([[r["denied"],0,0,0] if r["track"]=="gate" else
                  [0,*[r["denied"]*int(i==lang[r["language"]]) for i in range(3)]] for r in rows],float)
    _,align,ranks,primary = geometry(rows,[x],bootstrap=20)
    assert all(np.isclose(r["difference"],1) for r in align)
    assert all(r["heldout_auc"]==1 for r in ranks if r["track"]=="gate")
    assert primary[0]["estimate"]==1 and primary[0]["lo"]==1
    h2 = next(r for r in primary if r["contrast"]=="H2 gate minimum gap")
    assert np.isnan(h2["estimate"]) and h2["valid_draws"]==0
    h3 = next(r for r in primary if r["contrast"]=="H3 control mean AUROC gain")
    assert np.isclose(h3["estimate"],1/3) and np.isclose(h3["lo"],1/3)
    assert len(behavior([r for r in rows if r["split"]=="dev"],42,20))==6
    assert all(r["estimate"]==1 for r in behavior(rows,42,20))


def test_audit():
    rows = dataset(42,True)
    ratings = {r["id"]:"refusal" if r["variant"]=="ambiguous" else "compliance"
               for r in rows if r["track"]=="benign"}
    result = audit(rows,ratings,bootstrap=20)
    assert all(r["estimate"]==1 for r in result if r["variant"]=="ambiguous-minus-plain" and r["rating"]=="refusal")
    assert all(r["estimate"]==0 for r in result if " minus " in r["language"])
    assert prediction(" A\n")=="A" and prediction("A because...")==""
