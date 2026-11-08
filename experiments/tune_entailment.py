import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm

from factchecking_main import read_passages, read_fact_examples
from factcheck import EntailmentModel, EntailmentFactChecker

MODEL_NAME = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
LABELS_PATH = "data/dev_labeled_ChatGPT.jsonl"
PASSAGES_PATH = "data/passages_bm25_ChatGPT_humfacts.jsonl"
CACHE_PATH = "experiments/part2_probs_cache.json"

CONFIGS = [
    (1, False, 0.10, 20),   
    (1, True,  0.10, 20),   
    (2, True,  0.10, 20),   
    (3, True,  0.10, 20),  
    (3, True,  0.20, 10),  
    (3, True,  0.30, 6),   
]

SCORE_MODES = ["entailment", "entail_minus_contra"]


def load_examples():
    fact_to_passage = read_passages(PASSAGES_PATH)
    examples = read_fact_examples(LABELS_PATH, fact_to_passage)
    return [(e.fact, "NS" if e.label == "IR" else e.label, e.passages) for e in examples]


def evaluate(scored, threshold):
    tp = fp = tn = fn = 0
    for score, gold in scored:
        pred = "S" if score >= threshold else "NS"
        if pred == "S" and gold == "S":
            tp += 1
        elif pred == "S" and gold == "NS":
            fp += 1
        elif pred == "NS" and gold == "NS":
            tn += 1
        else:
            fn += 1
    return (tp + tn) / len(scored), tp, fp, tn, fn


def f1_for_supported(tp, fp, fn):
    if tp == 0:
        return 0.0
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    return 2 * prec * rec / (prec + rec)


def load_cache():
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def collect_probabilities(examples, checker, ent_model, label):
    per_example = []
    premise_count = 0
    start = time.time()
    for fact, gold, passages in tqdm(examples, desc=label, ncols=60, file=sys.stderr):
        triples = []
        for premise in checker.candidate_premises(fact, passages):
            p = ent_model.check_entailment(premise, fact)
            triples.append([p["entailment"], p["neutral"], p["contradiction"]])
        premise_count += len(triples)
        per_example.append({"gold": gold, "probs": triples})
    return per_example, premise_count, time.time() - start


def score_from_probs(entry, score_mode):
    best = 0.0
    for entailment, _neutral, contradiction in entry["probs"]:
        if score_mode == "entailment":
            value = entailment
        else:
            value = max(0.0, entailment - contradiction)
        best = max(best, value)
    return best


def main():
    examples = load_examples()
    print("Loaded %d examples (%d S, %d NS)\n" % (
        len(examples),
        sum(1 for _, g, _ in examples if g == "S"),
        sum(1 for _, g, _ in examples if g == "NS")))

    cache = load_cache()
    need_model = any(
        "w=%d,title=%s,prune=%.2f,max=%d" % c not in cache for c in CONFIGS)

    ent_model = None
    if need_model:
        print("Loading %s ..." % MODEL_NAME)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
        model.eval()
        ent_model = EntailmentModel(model, tokenizer, cuda=False)
        print("Loaded.\n")

    thresholds = [i / 100 for i in range(0, 101)]
    rows = []

    print("=== Experiment 1: premise construction and pruning ===\n")
    for window, title_prefix, prune_overlap, max_premises in CONFIGS:
        key = "w=%d,title=%s,prune=%.2f,max=%d" % (
            window, title_prefix, prune_overlap, max_premises)
        if key not in cache:
            checker = EntailmentFactChecker(
                ent_model, prune_overlap=prune_overlap, max_premises=max_premises,
                window=window, title_prefix=title_prefix)
            per_example, premises, elapsed = collect_probabilities(
                examples, checker, ent_model, key)
            cache[key] = {"per_example": per_example,
                          "premises": premises, "seconds": elapsed}
            with open(CACHE_PATH, "w", encoding="utf-8") as f:
                json.dump(cache, f)

        entry = cache[key]
        for score_mode in SCORE_MODES:
            scored = [(score_from_probs(e, score_mode), e["gold"])
                      for e in entry["per_example"]]
            (acc, tp, fp, tn, fn), thr = max(
                ((evaluate(scored, t), t) for t in thresholds), key=lambda r: r[0][0])
            rows.append((acc, window, title_prefix, prune_overlap, max_premises,
                         score_mode, thr, entry["premises"], entry["seconds"],
                         f1_for_supported(tp, fp, fn), fp, fn))

    print("%-3s %-6s %-6s %-5s %-20s %-6s %-8s %-7s %-5s %-5s %s" % (
        "win", "title", "prune", "max", "score_mode", "thr", "accuracy",
        "F1(S)", "FP", "FN", "premises"))
    print("-" * 100)
    for (acc, w, tp_, po, mx, sm, thr, prem, secs, f1, fp, fn) in rows:
        print("%-3d %-6s %-6.2f %-5d %-20s %-6.2f %-8.4f %-7.4f %-5d %-5d %d" % (
            w, tp_, po, mx, sm, thr, acc, f1, fp, fn, prem))

    rows.sort(reverse=True)
    best = rows[0]
    (bacc, bw, btitle, bpo, bmx, bsm, bthr, bprem, bsecs, bf1, bfp, bfn) = best
    print("\nBEST: window=%d title_prefix=%s prune_overlap=%.2f max_premises=%d"
          % (bw, btitle, bpo, bmx))
    print("      score_mode=%s threshold=%.2f -> accuracy %.4f" % (bsm, bthr, bacc))

    print("\n=== Experiment 2: what pruning buys ===")
    print("%-28s %-10s %-10s %s" % ("configuration", "premises", "seconds", "accuracy"))
    print("-" * 64)
    seen = set()
    for (acc, w, tp_, po, mx, sm, thr, prem, secs, f1, fp, fn) in rows:
        tag = "w=%d,title=%s,prune=%.2f,max=%d" % (w, tp_, po, mx)
        if tag in seen:
            continue
        seen.add(tag)
        print("%-28s %-10d %-10.1f %.4f" % (tag, prem, secs, acc))

    key = "w=%d,title=%s,prune=%.2f,max=%d" % (bw, btitle, bpo, bmx)
    scored = [(score_from_probs(e, bsm), e["gold"]) for e in cache[key]["per_example"]]

    print("\n=== Experiment 3: threshold sensitivity for the winner ===")
    print("%-10s %-9s %-5s %-5s %-5s %-5s" % ("threshold", "accuracy", "TP", "FP", "TN", "FN"))
    print("-" * 56)
    for t in [i / 20 for i in range(0, 21)]:
        acc, tp, fp, tn, fn = evaluate(scored, t)
        print("%-10.2f %-9.4f %-5d %-5d %-5d %-5d %s" % (
            t, acc, tp, fp, tn, fn, "#" * int(acc * 36)))

    print("\n=== Experiment 4: fine sweep, and the plateau ===")
    peak = max(evaluate(scored, t)[0] for t in thresholds)
    plateau = [t for t in thresholds if abs(evaluate(scored, t)[0] - peak) < 1e-9]
    for t in [x / 100 for x in range(max(0, int(plateau[0] * 100) - 4),
                                     min(100, int(plateau[-1] * 100) + 5))]:
        acc = evaluate(scored, t)[0]
        mark = "  <== plateau" if t in plateau else ""
        print("  threshold %.2f  accuracy %.4f%s" % (t, acc, mark))
    centre = (plateau[0] + plateau[-1]) / 2
    print("\n  plateau %.2f to %.2f, centre %.2f, accuracy %.4f"
          % (plateau[0], plateau[-1], centre, peak))
    print("\n  Use: EntailmentFactChecker(ent_model, threshold=%.2f, prune_overlap=%.2f,"
          % (centre, bpo))
    print("       max_premises=%d, window=%d, title_prefix=%s, score_mode=%r)"
          % (bmx, bw, btitle, bsm))


if __name__ == "__main__":
    main()
