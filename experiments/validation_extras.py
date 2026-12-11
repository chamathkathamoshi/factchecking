"""Extra validation checks for the coursework report (section 4).

Run from the project root:  python experiments/validation_extras.py
Uses the Part 1 scorer and the cached Part 2 entailment probabilities,
so the entailment model is not run again.

Prints:
  1. 95% Wilson intervals for accuracy
  2. an exact McNemar test comparing Part 1 and Part 2 on the same examples
  3. leave-one-biography-out validation of the threshold
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from factchecking_main import read_passages, read_fact_examples
from factcheck import WordRecallThresholdFactChecker

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cross_validate  # noqa: E402  (shared threshold-selection rule)

LABELS_PATH = "data/dev_labeled_ChatGPT.jsonl"
PASSAGES_PATH = "data/passages_bm25_ChatGPT_humfacts.jsonl"
CACHE_PATH = "experiments/part2_probs_cache.json"
CONFIG_KEY = "w=2,title=True,prune=0.10,max=20"
P1_THRESHOLD = 0.63
P2_THRESHOLD = 0.65
THRESHOLDS = [i / 100 for i in range(101)]


def wilson(correct, n, z=1.96):
    p = correct / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return centre - half, centre + half


def mcnemar_exact(only_a, only_b):
    n = only_a + only_b
    k = min(only_a, only_b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def best_threshold(scored):
    # Same rule as cross_validate.py: middle of the longest tied run, snapped
    # to the grid threshold that predicts exactly like that middle.
    return cross_validate.best_threshold(scored)[0]


def leave_one_group_out(scores, golds, groups):
    correct = 0
    for g in sorted(set(groups)):
        train = [(s, y) for s, y, k in zip(scores, golds, groups) if k != g]
        test = [(s, y) for s, y, k in zip(scores, golds, groups) if k == g]
        thr = best_threshold(train)
        correct += sum(("S" if s >= thr else "NS") == y for s, y in test)
    return correct


def load_topics():
    topics = []
    with open(LABELS_PATH, encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            for sent in record["annotations"] or []:
                for _ in sent["human-atomic-facts"] or []:
                    topics.append(record["topic"])
    return topics


def main():
    examples = read_fact_examples(LABELS_PATH, read_passages(PASSAGES_PATH))
    topics = load_topics()
    assert len(topics) == len(examples), "topic list must align with examples"
    golds = ["NS" if e.label == "IR" else e.label for e in examples]
    n = len(examples)

    checker = WordRecallThresholdFactChecker()
    s1 = [checker.best_score(e.fact, e.passages) for e in examples]
    with open(CACHE_PATH, encoding="utf-8") as f:
        per_example = json.load(f)[CONFIG_KEY]["per_example"]
    s2 = [max([p[0] for p in e["probs"]] or [0.0]) for e in per_example]

    pred1 = ["S" if s >= P1_THRESHOLD else "NS" for s in s1]
    pred2 = ["S" if s >= P2_THRESHOLD else "NS" for s in s2]

    print("1. 95%% Wilson intervals (n = %d)" % n)
    for name, pred in (("Part 1 (tuned)", pred1), ("Part 2 (tuned)", pred2)):
        k = sum(p == g for p, g in zip(pred, golds))
        lo, hi = wilson(k, n)
        print("   %-16s %d/%d = %.4f   [%.4f, %.4f]" % (name, k, n, k / n, lo, hi))
    for name, k in (("Part 1 (5-fold CV)", 182), ("Part 2 (5-fold CV)", 189)):
        lo, hi = wilson(k, n)
        print("   %-18s %d/%d = %.4f   [%.4f, %.4f]" % (name, k, n, k / n, lo, hi))

    both = sum(a == g and b == g for a, b, g in zip(pred1, pred2, golds))
    only1 = sum(a == g and b != g for a, b, g in zip(pred1, pred2, golds))
    only2 = sum(a != g and b == g for a, b, g in zip(pred1, pred2, golds))
    neither = n - both - only1 - only2
    print("\n2. McNemar test, Part 1 vs Part 2")
    print("   both right %d | only Part 1 right %d | only Part 2 right %d | both wrong %d"
          % (both, only1, only2, neither))
    print("   exact two-sided p = %.4f" % mcnemar_exact(only1, only2))

    print("\n3. Leave-one-biography-out (%d biographies)" % len(set(topics)))
    for name, scores in (("Part 1", s1), ("Part 2", s2)):
        k = leave_one_group_out(scores, golds, topics)
        print("   %-8s %d/%d = %.4f" % (name, k, n, k / n))


if __name__ == "__main__":
    main()
