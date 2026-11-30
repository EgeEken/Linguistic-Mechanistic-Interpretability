import random
from functools import lru_cache

from logic_study.data import generate as logic_generate, entailment, LABELS, OUTCOMES, INTRO, HEAD, WORDS

FORMATS = ("en", "fr", "tr_suffix", "tr_degil")
# infinitive, past EN, habitual EN, past FR, habitual FR,
# Turkish affirmative/negative/nominalized past, affirmative/negative/nominalized habitual.
VERBS = (
    ("come", "came", "comes", "est venue", "vient", "geldi", "gelmedi", "geldiği", "gelir", "gelmez", "geldiği"),
    ("sleep", "slept", "sleeps", "a dormi", "dort", "uyudu", "uyumadı", "uyuduğu", "uyur", "uyumaz", "uyuduğu"),
    ("work", "worked", "works", "a travaillé", "travaille", "çalıştı", "çalışmadı", "çalıştığı", "çalışır", "çalışmaz", "çalıştığı"),
    ("swim", "swam", "swims", "a nagé", "nage", "yüzdü", "yüzmedi", "yüzdüğü", "yüzer", "yüzmez", "yüzdüğü"),
    ("read", "read", "reads", "a lu", "lit", "okudu", "okumadı", "okuduğu", "okur", "okumaz", "okuduğu"),
    ("write", "wrote", "writes", "a écrit", "écrit", "yazdı", "yazmadı", "yazdığı", "yazar", "yazmaz", "yazdığı"),
    ("walk", "walked", "walks", "a marché", "marche", "yürüdü", "yürümedi", "yürüdüğü", "yürür", "yürümez", "yürüdüğü"),
    ("run", "ran", "runs", "a couru", "court", "koştu", "koşmadı", "koştuğu", "koşar", "koşmaz", "koştuğu"),
    ("go", "went", "goes", "est partie", "part", "gitti", "gitmedi", "gittiği", "gider", "gitmez", "gittiği"),
    ("speak", "spoke", "speaks", "a parlé", "parle", "konuştu", "konuşmadı", "konuştuğu", "konuşur", "konuşmaz", "konuştuğu"),
    ("laugh", "laughed", "laughs", "a ri", "rit", "güldü", "gülmedi", "güldüğü", "güler", "gülmez", "güldüğü"),
    ("wait", "waited", "waits", "a attendu", "attend", "bekledi", "beklemedi", "beklediği", "bekler", "beklemez", "beklediği"),
    ("listen", "listened", "listens", "a écouté", "écoute", "dinledi", "dinlemedi", "dinlediği", "dinler", "dinlemez", "dinlediği"),
    ("play", "played", "plays", "a joué", "joue", "oynadı", "oynamadı", "oynadığı", "oynar", "oynamaz", "oynadığı"),
    ("jump", "jumped", "jumps", "a sauté", "saute", "zıpladı", "zıplamadı", "zıpladığı", "zıplar", "zıplamaz", "zıpladığı"),
    ("eat", "ate", "eats", "a mangé", "mange", "yedi", "yemedi", "yediği", "yer", "yemez", "yediği"),
    ("smile", "smiled", "smiles", "a souri", "sourit", "gülümsedi", "gülümsemedi", "gülümsediği", "gülümser", "gülümsemez", "gülümsediği"),
    ("think", "thought", "thinks", "a pensé", "pense", "düşündü", "düşünmedi", "düşündüğü", "düşünür", "düşünmez", "düşündüğü"),
)


def lang_of(fmt):
    return "tr" if fmt.startswith("tr_") else fmt


@lru_cache(maxsize=None)
def frequency(word, lang):
    from wordfreq import zipf_frequency
    return float(zipf_frequency(word, lang))


def sentence(fmt, name, verb_index, tense, positive):
    v = VERBS[verb_index]
    habitual = tense == "habitual"
    marker = None
    if fmt == "en":
        subject = f"Person {name}"
        word = v[2 if habitual else 1] if positive else v[0]
        predicate = word if positive else ("does not " if habitual else "did not ") + word
        text = subject + " " + predicate + (" every day" if habitual else " yesterday")
        marker = None if positive else "not"
    elif fmt == "fr":
        subject = f"La personne {name}"
        verb = v[4 if habitual else 3]
        word = verb.split()[-1]
        if positive:
            predicate = verb
        elif not habitual:
            aux, participle = verb.split(" ", 1)
            predicate = f"n'{aux} pas {participle}"
        else:
            predicate = ("n'" if verb[0] in "aeiouéè" else "ne ") + verb + " pas"
        text = subject + " " + predicate + (" chaque jour" if habitual else " hier")
        marker = None if positive else "pas"
    else:
        a, b, nominal = v[8:11] if habitual else v[5:8]
        time = "her gün" if habitual else "dün"
        if fmt == "tr_suffix":
            word = a if positive else b
            text = f"{name} adlı kişi {time} {word}"
            if not positive:
                endings = ("maz", "mez") if habitual else ("ma", "me")
                # Last occurrence; e.g. gülümse-me-di.
                marker = max((s for s in endings if s in word), key=word.rfind)
        else:
            word = nominal
            text = f"{name} adlı kişinin {time} {word} doğru" + ("" if positive else " değil")
            marker = None if positive else "değil"
    start = text.rfind(word)
    if start < 0:
        raise ValueError((text, word))
    marker_start = text.rfind(marker) if marker else None
    return text, (start, start+len(word)), (marker_start, marker_start+len(marker)) if marker else None, word


def proposition(fmt, item, literal):
    i = abs(literal)-1
    return sentence(fmt, item["names"][i], item["verbs"][i], item["tense"], literal > 0)


def example(fmt, item, fact, query, rules, mapping):
    lang = lang_of(fmt)
    f, r, q, a = HEAD[lang]
    sentence_text, word_span, marker_span, word = proposition(fmt, item, fact)
    start = len(f) + 1
    prefix = f"{f} {sentence_text}.\n"
    rules_text = []
    for x, y in rules:
        left, right = proposition(fmt, item, x)[0], proposition(fmt, item, y)[0]
        # Quoted propositions avoid awkward embedding of past/habitual morphology.
        rules_text.append({"en": f'If "{left}", then "{right}".',
                           "fr": f'Si « {left} », alors « {right} ».',
                           "tr": f'"{left}" doğruysa "{right}" da doğrudur.'}[lang])
    options = "; ".join(f"{label} = {WORDS[lang][OUTCOMES.index(outcome)]}"
                        for label, outcome in zip(LABELS, mapping))
    suffix = (f"{r} {' '.join(rules_text)}\n" if rules_text else "")
    suffix += f"{q} {proposition(fmt, item, query)[0]}.\n{options}\n{a}"
    return prefix, suffix, (start+word_span[0], start+word_span[1]), (
        (start+marker_span[0], start+marker_span[1]) if marker_span else None), word


def demonstrations(fmt, task):
    lang = lang_of(fmt)
    item = {"names": ["DEM1", "DEM2", "DEM3"], "verbs": [16, 17, 16], "tense": "past"}
    result = INTRO[lang]
    pairs = [(1, 2, [(1, 2)]), (-2, 1, [(1, 2)]), (2, 1, [(1, 2)])] if task == "inference" else [
        (1, 1, []), (-1, 1, []), (1, -1, [])]
    for i, (fact, query, rules) in enumerate(pairs):
        outcome = entailment(fact, rules, query)
        mapping = list(OUTCOMES)
        mapping.remove(outcome)
        mapping.insert(i, outcome)
        prefix, suffix, *_ = example(fmt, item, fact, query, rules, mapping)
        result += prefix + suffix + " " + LABELS[i] + "\n\n"
    return result


def generate(args):
    data = logic_generate(args.n_dev, args.n_test, args.seed)
    data.update({"study": "negation", "version": 1, "task": args.task, "position_mode": args.position})
    rng = random.Random(args.seed+101)
    for i in data["instances"]:
        pool = range(8) if i["split"] == "dev" else range(8, 16)
        i["verbs"] = rng.sample(list(pool), 3)
        i["tense"] = rng.choice(("past", "habitual"))
        if args.task == "polarity":
            i["query"], i["rules"], i["family"] = abs(i["fact"]), [], "polarity"
    return data


def rows(data):
    demos = {fmt: demonstrations(fmt, data["task"]) for fmt in FORMATS}
    for item in data["instances"]:
        for variant, query in enumerate((item["query"], -item["query"])):
            for fmt in FORMATS:
                for condition, fact in (("clean", item["fact"]), ("corrupt", -item["fact"])):
                    prefix, suffix, word_span, marker_span, word = example(
                        fmt, item, fact, query, item["rules"], item["mapping"])
                    shift = len(demos[fmt])
                    prefix = demos[fmt] + prefix
                    outcome = entailment(fact, item["rules"], query)
                    yield {"id": item["id"], "split": item["split"], "family": item["family"], "variant": variant,
                           "language": fmt, "condition": condition, "fact": fact, "outcome": outcome,
                           "answer": LABELS[item["mapping"].index(outcome)], "prefix": prefix, "prompt": prefix+suffix,
                           "predicate": VERBS[item["verbs"][abs(fact)-1]][0], "tense": item["tense"],
                           "word": word, "frequency": frequency(word, lang_of(fmt)),
                           "word_span": [x+shift for x in word_span],
                           "marker_span": [x+shift for x in marker_span] if marker_span else None,
                           "position_mode": data["position_mode"]}
