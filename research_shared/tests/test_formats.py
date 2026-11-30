from collections import defaultdict

from logic_study.experiment import select_cases


def test_paired_format_selection():
    formats=("en","fr","tr","ascii","unicode")
    records=[]
    for id_ in ("test-1","test-2"):
        for v in (0,1):
            for fmt in formats:
                for condition in ("clean","corrupt"):
                    records.append({"id":id_,"variant":v,"language":fmt,"condition":condition,"split":"test",
                                    "answer":"A","prediction":"B" if id_=="test-1" and v==1 and fmt=="ascii" else "A"})
    cases,info=select_cases(records,"correct",0,42,formats,paired=True)
    assert cases==[("test-2",0),("test-2",1)]
    assert info["selected_ids"]==1
