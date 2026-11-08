import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from factchecking_main import read_passages, read_fact_examples
from factcheck import EntailmentFactChecker

LABELS_PATH = "data/dev_labeled_ChatGPT.jsonl"
PASSAGES_PATH = "data/passages_bm25_ChatGPT_humfacts.jsonl"
CACHE_PATH = "experiments/part2_probs_cache.json"
CONFIG_KEY = "w=2,title=True,prune=0.10,max=20"
THRESHOLD = 0.65


def main():
    which = sys.argv[1].lower() if len(sys.argv) > 1 else "all"

    fact_to_passage = read_passages(PASSAGES_PATH)
    examples = read_fact_examples(LABELS_PATH, fact_to_passage)

    with open(CACHE_PATH, encoding="utf-8") as f:
        cache = json.load(f)
    per_example = cache[CONFIG_KEY]["per_example"]

    checker = EntailmentFactChecker(None, threshold=THRESHOLD, prune_overlap=0.10,
                                    max_premises=20, window=2, title_prefix=True)

    false_pos, false_neg = [], []
    for example, entry in zip(examples, per_example):
        gold = "NS" if example.label == "IR" else example.label
        premises = checker.candidate_premises(example.fact, example.passages)
        triples = entry["probs"]

        best_index, best_entail = -1, 0.0
        for i, (entail, _neutral, _contra) in enumerate(triples):
            if entail > best_entail:
                best_index, best_entail = i, entail

        prediction = "S" if best_entail >= THRESHOLD else "NS"
        if prediction == gold:
            continue

        record = {
            "fact": example.fact,
            "gold": gold,
            "raw_label": example.label,
            "pred": prediction,
            "score": best_entail,
            "premise": premises[best_index] if 0 <= best_index < len(premises) else "(none)",
            "triple": triples[best_index] if 0 <= best_index < len(triples) else None,
            "n_premises": len(triples),
        }
        (false_pos if prediction == "S" else false_neg).append(record)

    def show(title, records, explanation):
        print("=" * 78)
        print("%s  (%d)" % (title, len(records)))
        print(explanation)
        print("=" * 78)
        for i, r in enumerate(records, 1):
            print("\n[%d] %s" % (i, r["fact"]))
            print("    gold=%s (raw %s)   predicted=%s   entailment=%.3f   premises seen=%d"
                  % (r["gold"], r["raw_label"], r["pred"], r["score"], r["n_premises"]))
            if r["triple"]:
                e, n, c = r["triple"]
                print("    model on its best premise: entail %.3f / neutral %.3f / contradict %.3f"
                      % (e, n, c))
            premise = r["premise"]
            if len(premise) > 300:
                premise = premise[:300] + " ..."
            print("    best premise: %s" % premise)
        print()

    if which in ("all", "fp"):
        show("FALSE POSITIVES  -- we said Supported, truth is Not Supported",
             false_pos,
             "These are claims the system believed that it should have rejected.")
    if which in ("all", "fn"):
        show("FALSE NEGATIVES  -- we said Not Supported, truth is Supported",
             false_neg,
             "These are true claims the system failed to find evidence for.")

    print("totals: %d false positives, %d false negatives, %d errors of %d examples"
          % (len(false_pos), len(false_neg),
             len(false_pos) + len(false_neg), len(examples)))


if __name__ == "__main__":
    main()
