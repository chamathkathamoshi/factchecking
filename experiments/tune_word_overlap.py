import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from factchecking_main import read_passages, read_fact_examples
from factcheck import WordRecallThresholdFactChecker

LABELS_PATH = "data/dev_labeled_ChatGPT.jsonl"
PASSAGES_PATH = "data/passages_bm25_ChatGPT_humfacts.jsonl"


def load_examples():
    fact_to_passage = read_passages(PASSAGES_PATH)
    examples = read_fact_examples(LABELS_PATH, fact_to_passage)
    return [(e.fact, "NS" if e.label == "IR" else e.label, e.passages) for e in examples]


def evaluate(scores_and_golds, threshold):
    tp = fp = tn = fn = 0
    for score, gold in scores_and_golds:
        pred = "S" if score >= threshold else "NS"
        if pred == "S" and gold == "S":
            tp += 1
        elif pred == "S" and gold == "NS":
            fp += 1
        elif pred == "NS" and gold == "NS":
            tn += 1
        else:
            fn += 1
    total = tp + fp + tn + fn
    return (tp + tn) / total, tp, fp, tn, fn


def best_plateau(scored, thresholds):
    # Many thresholds tie for the best accuracy because the scores are coarse.
    # Return the middle of that run (the lower middle when it has an even
    # length), not its left edge, so the chosen threshold has room either side.
    accs = [evaluate(scored, t)[0] for t in thresholds]
    peak = max(accs)
    plateau = [t for t, a in zip(thresholds, accs) if abs(a - peak) < 1e-9]
    return plateau[(len(plateau) - 1) // 2], plateau


def f1_for_supported(tp, fp, fn):
    if tp == 0:
        return 0.0
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    return 2 * prec * rec / (prec + rec)


def main():
    examples = load_examples()
    print("Loaded %d examples (%d S, %d NS)\n" % (
        len(examples),
        sum(1 for _, g, _ in examples if g == "S"),
        sum(1 for _, g, _ in examples if g == "NS"),
    ))

    print("Baselines")
    print("  always-S : %.4f" % (sum(1 for _, g, _ in examples if g == "S") / len(examples)))
    print("  always-NS: %.4f" % (sum(1 for _, g, _ in examples if g == "NS") / len(examples)))
    print()

    thresholds = [i / 100 for i in range(0, 101)]
    results = []

    print("=== Experiment 1: preprocessing and scoring metric ===")
    print("%-18s %-10s %-10s | %-9s %-8s %s" % (
        "metric", "stopwords", "normalise", "best_thr", "accuracy", "F1(S)"))
    print("-" * 76)

    for metric in ["recall", "recall_sent", "idf_recall", "jaccard",
                   "tfidf_cosine", "tfidf_cosine_sent"]:
        for remove_stopwords in [True, False]:
            for norm in ["stem", "lemma", "none"]:
                checker = WordRecallThresholdFactChecker(
                    metric=metric, remove_stopwords=remove_stopwords,
                    stem=(norm == "stem"), lemmatize=(norm == "lemma"))
                scored = [(checker.best_score(fact, passages), gold)
                          for fact, gold, passages in examples]
                thr, _ = best_plateau(scored, thresholds)
                acc, tp, fp, tn, fn = evaluate(scored, thr)
                f1 = f1_for_supported(tp, fp, fn)
                results.append((acc, metric, remove_stopwords, norm, thr, f1))
                print("%-18s %-10s %-10s | %-9.2f %-8.4f %.4f" % (
                    metric, remove_stopwords, norm, thr, acc, f1))

    results.sort(reverse=True)
    best_acc, best_metric, best_sw, best_norm, best_thr, best_f1 = results[0]
    print("\nBEST CONFIG: metric=%s  stopwords=%s  normalise=%s  threshold=%.2f  accuracy=%.4f"
          % (best_metric, best_sw, best_norm, best_thr, best_acc))

    print("\n=== Experiment 1b: stemming vs lemmatisation, best metric only ===")
    print("Same metric and stop-word setting, only the normaliser changes.")
    for norm in ["none", "stem", "lemma"]:
        match = [r for r in results if r[1] == best_metric and r[2] == best_sw and r[3] == norm]
        if match:
            acc, _, _, _, thr, f1 = match[0]
            print("  %-6s  threshold %.2f  accuracy %.4f  F1(S) %.4f" % (norm, thr, acc, f1))

    print("\n=== Experiment 2: threshold sensitivity for the best config ===")
    checker = WordRecallThresholdFactChecker(
        metric=best_metric, remove_stopwords=best_sw,
        stem=(best_norm == "stem"), lemmatize=(best_norm == "lemma"))
    scored = [(checker.best_score(fact, passages), gold) for fact, gold, passages in examples]
    print("%-10s %-9s %-5s %-5s %-5s %-5s %s" % ("threshold", "accuracy", "TP", "FP", "TN", "FN", ""))
    print("-" * 60)
    for t in [i / 20 for i in range(0, 21)]:
        acc, tp, fp, tn, fn = evaluate(scored, t)
        print("%-10.2f %-9.4f %-5d %-5d %-5d %-5d %s" % (
            t, acc, tp, fp, tn, fn, "#" * int(acc * 40)))

    print("\n=== Experiment 3: fine sweep around the peak ===")
    chosen, plateau = best_plateau(scored, thresholds)
    centre = round(chosen * 100)
    # Integer steps, not t += 0.01: repeated float addition drifts, so a row
    # printed as 0.600 would really test 0.6000000000000001.
    for i in range(max(0, centre - 10), min(100, centre + 10) + 1):
        t = i / 100
        acc, tp, fp, tn, fn = evaluate(scored, t)
        if t == chosen:
            marker = "  <== chosen (plateau midpoint)"
        elif t in plateau:
            marker = "  <- plateau"
        else:
            marker = ""
        print("  threshold %.2f  accuracy %.4f%s" % (t, acc, marker))
    print("\n  Plateau: %.2f-%.2f (%d thresholds, identical predictions); midpoint %.2f"
          % (plateau[0], plateau[-1], len(plateau), chosen))

    print("\nPut threshold=%.2f, metric='%s', remove_stopwords=%s, normalise=%s "
          "into the WordRecallThresholdFactChecker defaults."
          % (best_thr, best_metric, best_sw, best_norm))


if __name__ == "__main__":
    main()
