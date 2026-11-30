from logic_study.data import generate as logic_generate, rows as logic_rows, entailment, LABELS, OUTCOMES, read_json

FORMATS = ("en", "fr", "tr", "ascii", "unicode")
SYMBOLS = ("ascii", "unicode")


def literal(fmt, names, value):
    name = names[abs(value)-1]
    return name if value > 0 else ("!" if fmt == "ascii" else "¬") + name


def render(fmt, names, fact, rules, query, mapping, style):
    arrow = "=>" if fmt == "ascii" else "→"
    negate = "!" if fmt == "ascii" else "¬"
    # Preserve the same statement order and answer choices as Study 1.
    prefix = f"Fact: {literal(fmt, names, fact)}.\n"
    clauses = [f"{literal(fmt, names, x)} {arrow} {literal(fmt, names, y)}" for x, y in rules]
    options = "; ".join(f"{label} = {outcome}" for label, outcome in zip(LABELS, mapping))
    suffix = f"Rules: {'; '.join(clauses)}.\nConclusion: {literal(fmt, names, query)}.\n{options}\nAnswer:"
    return prefix, suffix


def demonstrations(fmt):
    neg, arrow = ("!", "=>") if fmt == "ascii" else ("¬", "→")
    text = (f"Notation: {neg}P means not P; P {arrow} Q means if P then Q, not an equivalence. "
            "Assume only the given facts and rules. Classify the conclusion as entailed "
            "(necessarily true), contradicted (necessarily false), or unknown (neither). Choose A, B or C.\n\n")
    names = ["DEM1", "DEM2", "DEM3"]
    for fact, query, mapping in [
        (1, 2, ("unknown", "entailed", "contradicted")),
        (-2, 1, ("entailed", "unknown", "contradicted")),
        (2, 1, ("unknown", "contradicted", "entailed")),
    ]:
        rules = [(1, 2)]
        prefix, suffix = render(fmt, names, fact, rules, query, mapping, 0)
        answer = LABELS[mapping.index(entailment(fact, rules, query))]
        text += prefix + suffix + " " + answer + "\n\n"
    return text


def generate(args):
    data = read_json(args.source_data) if args.source_data else logic_generate(args.n_dev, args.n_test, args.seed)
    if "study" in data:
        raise ValueError("Use a canonical Study 1 dataset, not a modified study dataset")
    return {**data, "study": "symbolic", "symbolic_version": 1}


def rows(data):
    yield from logic_rows(data)
    demos = {fmt: demonstrations(fmt) for fmt in SYMBOLS}
    for item in data["instances"]:
        for variant, query in enumerate((item["query"], -item["query"])):
            for fmt in SYMBOLS:
                for condition, fact in (("clean", item["fact"]), ("corrupt", -item["fact"])):
                    prefix, suffix = render(fmt, item["names"], fact, item["rules"], query, item["mapping"], item["style"])
                    prefix = demos[fmt] + prefix
                    outcome = entailment(fact, item["rules"], query)
                    yield {"id": item["id"], "split": item["split"], "family": item["family"],
                           "variant": variant, "language": fmt, "condition": condition, "fact": fact,
                           "outcome": outcome, "answer": LABELS[item["mapping"].index(outcome)],
                           "prefix": prefix, "prompt": prefix + suffix}
