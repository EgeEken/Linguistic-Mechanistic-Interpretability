from lens import lexical_data, prepare_examples, prompt, complete_concepts


class WordTokenizer:
    vocab = {}
    def encode(self, text, add_special_tokens=False):
        return [self.vocab.setdefault(t,len(self.vocab)) for t in text.split()]


def test_lexical_data_and_alignment():
    data = lexical_data(42)
    assert data == lexical_data(42)
    assert len(data["concepts"]) >= 100
    rows, excluded = prepare_examples(WordTokenizer(),data,("en-tr","en-fr"))
    assert rows and excluded
    assert len(rows)+len(excluded)==len(data["concepts"])*4
    assert all(len(r["candidate_ids"])==2 and r["candidate_ids"][0]!=r["candidate_ids"][1] for r in rows)
    assert all(prompt(r["source"],r["target"],"...",r["split"]) for r in rows)


def test_competent_selection():
    rows = [{"id":"a","pair":"en-tr","split":"test","layer":3,"choice_correct":c} for c in (1,0)]
    assert complete_concepts(rows,3,False)=={("a","en-tr")}
    assert not complete_concepts(rows,3,True)
