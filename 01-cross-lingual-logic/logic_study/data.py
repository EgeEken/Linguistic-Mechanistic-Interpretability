import itertools
import json
import random
from pathlib import Path

LANGUAGES = ("en", "fr", "tr")
LABELS = ("A", "B", "C")
OUTCOMES = ("entailed", "contradicted", "unknown")
FAMILIES = ("modus_ponens", "modus_tollens", "transitivity", "affirming_consequent", "denying_antecedent")
VERSION = 1

WORDS = {
    "en": ("entailed", "contradicted", "unknown"),
    "fr": ("impliqué", "contredit", "indéterminé"),
    "tr": ("çıkar", "çelişir", "belirsiz"),
}
INTRO = {
    "en": "Assume only the given facts and rules. All rules are material implications, not equivalences. Classify the conclusion: entailed (necessarily true), contradicted (necessarily false), or unknown (neither). Choose A, B or C.\n\n",
    "fr": "Supposez uniquement les faits et les règles donnés. Les règles sont des implications, pas des équivalences. Classez la conclusion : impliqué (nécessairement vrai), contredit (nécessairement faux), ou indéterminé (ni l'un ni l'autre). Choisissez A, B ou C.\n\n",
    "tr": "Yalnızca verilen olguları ve kuralları varsayın. Kurallar mantıksal koşullu önermelerdir, çift yönlü değildir. Sonucu sınıflandırın: çıkar (kesinlikle doğru), çelişir (kesinlikle yanlış) veya belirsiz (ikisi de değil). A, B veya C'yi seçin.\n\n",
}
HEAD = {
    "en": ("Fact:", "Rules:", "Conclusion:", "Answer:"),
    "fr": ("Fait :", "Règles :", "Conclusion :", "Réponse :"),
    "tr": ("Olgu:", "Kurallar:", "Sonuç:", "Cevap:"),
}


def entailment(fact, rules, query):
    """Signed integers denote literals; rules are (antecedent, consequent)."""
    n = max(abs(x) for x in [fact, query, *itertools.chain.from_iterable(rules)])
    values = []
    for assignment in itertools.product((False, True), repeat=n):
        def truth(literal):
            value = assignment[abs(literal) - 1]
            return value if literal > 0 else not value
        if truth(fact) and all(not truth(a) or truth(b) for a, b in rules):
            values.append(truth(query))
    if not values:
        raise ValueError("Inconsistent premises")
    return "entailed" if all(values) else "contradicted" if not any(values) else "unknown"


def proposition(lang, names, literal, style):
    name = names[abs(literal) - 1]
    positive = literal > 0
    if lang == "en":
        return (f"device {name} is active" if positive else f"device {name} is not active") if style == 0 else (
            f"the {name} device is operating" if positive else f"the {name} device is not operating")
    if lang == "fr":
        return (f"l’appareil {name} est actif" if positive else f"l’appareil {name} n’est pas actif") if style == 0 else (
            f"le dispositif {name} fonctionne" if positive else f"le dispositif {name} ne fonctionne pas")
    return (f"{name} cihazı etkin" if positive else f"{name} cihazı etkin değil") if style == 0 else (
        f"{name} aygıtı çalışıyor" if positive else f"{name} aygıtı çalışmıyor")


def rule_text(lang, names, rule, style):
    a, b = (proposition(lang, names, x, style) for x in rule)
    if lang == "en":
        return f"If {a}, then {b}." if style == 0 else f"Whenever {a}, {b}."
    if lang == "fr":
        return f"Si {a}, alors {b}." if style == 0 else f"Chaque fois que {a}, {b}."
    return f"Eğer {a} ise, {b}." if style == 0 else f"{a} ise {b}."


def render(lang, names, fact, rules, query, mapping, style):
    f, r, q, a = HEAD[lang]
    prefix = f"{f} {proposition(lang, names, fact, style)}.\n"
    options = "; ".join(f"{label} = {WORDS[lang][OUTCOMES.index(outcome)]}"
                        for label, outcome in zip(LABELS, mapping))
    suffix = f"{r} {' '.join(rule_text(lang, names, rule, style) for rule in rules)}\n"
    suffix += f"{q} {proposition(lang, names, query, style)}.\n{options}\n{a}"
    return prefix, suffix


def demonstrations(lang):
    text = INTRO[lang]
    names = ["DEM1", "DEM2", "DEM3"]
    for fact, query, mapping in [
        (1, 2, ("unknown", "entailed", "contradicted")),
        (-2, 1, ("entailed", "unknown", "contradicted")),
        (2, 1, ("unknown", "contradicted", "entailed")),
    ]:
        rules = [(1, 2)]
        prefix, suffix = render(lang, names, fact, rules, query, mapping, 0)
        label = LABELS[mapping.index(entailment(fact, rules, query))]
        text += prefix + suffix + " " + label + "\n\n"
    return text


def generate(n_dev=100, n_test=500, seed=42):
    if min(n_dev, n_test) < len(FAMILIES):
        raise ValueError("Use at least five instances per split")
    rng = random.Random(seed)
    instances = []
    for split, count, style in [("dev", n_dev, 0), ("test", n_test, 1)]:
        for i in range(count):
            family = FAMILIES[i % len(FAMILIES)]
            p, q, r = [j * rng.choice((-1, 1)) for j in (1, 2, 3)]
            rules = [(p, q)]
            if family == "modus_ponens":
                fact, query = p, q
            elif family == "modus_tollens":
                fact, query = -q, p
            elif family == "transitivity":
                fact, query = p, r
                rules.append((q, r))
            elif family == "affirming_consequent":
                fact, query = q, p
            else:
                fact, query = -p, q
            # Balance query polarity; keep both continuations of each prefix.
            query *= rng.choice((-1, 1))
            mapping = rng.sample(OUTCOMES, 3)
            names = rng.sample([f"{'D' if split == 'dev' else 'T'}{j:03d}" for j in range(999)], 3)
            instances.append({
                "id": f"{split}-{i:05d}", "split": split, "family": family,
                "names": names, "fact": fact, "rules": rules,
                "query": query, "mapping": mapping, "style": style,
            })
    return {"version": VERSION, "seed": seed, "instances": instances}


def rows(dataset):
    for item in dataset["instances"]:
        for variant, query in enumerate((item["query"], -item["query"])):
            for lang in LANGUAGES:
                for condition, fact in (("clean", item["fact"]), ("corrupt", -item["fact"])):
                    prefix, suffix = render(lang, item["names"], fact, item["rules"],
                                            query, item["mapping"], item["style"])
                    prefix = demonstrations(lang) + prefix
                    outcome = entailment(fact, item["rules"], query)
                    yield {
                        "id": item["id"], "split": item["split"], "family": item["family"],
                        "variant": variant, "language": lang, "condition": condition,
                        "fact": fact, "outcome": outcome,
                        "answer": LABELS[item["mapping"].index(outcome)],
                        "prefix": prefix, "prompt": prefix + suffix,
                    }


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def key(row):
    return row["id"], row["variant"], row["language"], row["condition"]
