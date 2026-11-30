from controlled import ToyTokenizer, schedule, split_pair, logic_example, WORDS


def test_token_budget_and_split():
    a=list(schedule(42,10,8,.2))
    b=list(schedule(42,10,8,.8))
    assert a==list(schedule(42,10,8,.2))
    assert a!=b
    assert sum(len(x) for batch in a for x in batch)==sum(len(x) for batch in b for x in batch)
    assert all(len({len(x) for x in batch})==1 for batch in a+b)
    assert all(0<=split_pair(i,j)<5 for i in range(24) for j in range(24))


def test_controlled_logical_equivalence():
    tok=ToyTokenizer()
    a=logic_example(tok,"en",(0,1),1,(1,2),2)
    b=logic_example(tok,"tr",(0,1),1,(1,2),2)
    assert a["answer"]==b["answer"]=="A"
    assert a["position"]==b["position"]==2
    assert len(a["ids"])==len(b["ids"])
    assert a["ids"]!=b["ids"]
