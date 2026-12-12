import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from factchecking_main import read_passages, read_fact_examples
from factcheck import WordRecallThresholdFactChecker

LABELS_PATH = "data/dev_labeled_ChatGPT.jsonl"
PASSAGES_PATH = "data/passages_bm25_ChatGPT_humfacts.jsonl"
PART2_CACHE = "experiments/part2_probs_cache.json"
PART2_CONFIG = "w=2,title=True,prune=0.10,max=20"
FOLDS = 5
THRESHOLDS = [i / 100 for i in range(101)]


def accuracy(scored, threshold):
    correct = sum(1 for s, g in scored if ("S" if s >= threshold else "NS") == g)
    return correct / len(scored) if scored else 0.0


def best_threshold(scored):
    peak = max(accuracy(scored, t) for t in THRESHOLDS)
    plateau = [t for t in THRESHOLDS if abs(accuracy(scored, t) - peak) < 1e-9]
    return (plateau[0] + plateau[-1]) / 2, peak


def cross_validate(scored, name):
    folds = [[] for _ in range(FOLDS)]
    for i, item in enumerate(scored):
        folds[i % FOLDS].append(item)

    print("\n%s" % name)
    print("  fold   tuned thr   train acc   HELD-OUT acc   n")
    print("  " + "-" * 52)

    held_out_total = 0
    held_out_correct = 0
    per_fold = []
    for k in range(FOLDS):
        test = folds[k]
        train = [x for j, f in enumerate(folds) if j != k for x in f]
        thr, train_acc = best_threshold(train)
        test_acc = accuracy(test, thr)
        per_fold.append(test_acc)
        held_out_correct += sum(
            1 for s, g in test if ("S" if s >= thr else "NS") == g)
        held_out_total += len(test)
        print("  %-6d %-11.2f %-11.4f %-14.4f %d" % (k + 1, thr, train_acc, test_acc, len(test)))

    mean = sum(per_fold) / len(per_fold)
    spread = max(per_fold) - min(per_fold)
    pooled = held_out_correct / held_out_total
    tuned_thr, tuned_acc = best_threshold(scored)

    print("  " + "-" * 52)
    print("  mean held-out accuracy      %.4f" % mean)
    print("  pooled held-out accuracy    %.4f  (%d/%d)" % (pooled, held_out_correct, held_out_total))
    print("  spread across folds         %.4f" % spread)
    print("  tuned-on-everything         %.4f at threshold %.2f" % (tuned_acc, tuned_thr))
    print("  optimism from tuning on the test set:  %+.4f" % (tuned_acc - pooled))
    return pooled, tuned_acc


def part1_scores():
    fact_to_passage = read_passages(PASSAGES_PATH)
    examples = read_fact_examples(LABELS_PATH, fact_to_passage)
    checker = WordRecallThresholdFactChecker()
    return [(checker.best_score(e.fact, e.passages),
             "NS" if e.label == "IR" else e.label) for e in examples]


def part2_scores():
    if not os.path.exists(PART2_CACHE):
        return None
    with open(PART2_CACHE, encoding="utf-8") as f:
        cache = json.load(f)
    if PART2_CONFIG not in cache:
        return None
    scored = []
    for entry in cache[PART2_CONFIG]["per_example"]:
        best = max([e for e, n, c in entry["probs"]] or [0.0])
        scored.append((best, entry["gold"]))
    return scored


def main():
    print("%d-fold cross-validation" % FOLDS)
    print("The threshold is tuned on the training folds only and then applied")
    print("to the held-out fold, which played no part in choosing it.")

    p1 = part1_scores()
    pooled1, tuned1 = cross_validate(p1, "PART 1  word overlap")

    p2 = part2_scores()
    if p2 is None:
        print("\nPART 2  no cache found; run experiments/tune_entailment.py first")
        return
    pooled2, tuned2 = cross_validate(p2, "PART 2  textual entailment")

    print("\n" + "=" * 58)
    print("%-26s %-14s %s" % ("", "tuned on all", "cross-validated"))
    print("-" * 58)
    print("%-26s %-14.4f %.4f" % ("Part 1  word overlap", tuned1, pooled1))
    print("%-26s %-14.4f %.4f" % ("Part 2  entailment", tuned2, pooled2))
    print("%-26s %-14s %s" % ("required to pass", "75% / 83%", "-"))
    print("=" * 58)


if __name__ == "__main__":
    main()
