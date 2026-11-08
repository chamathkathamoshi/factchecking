import collections
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from factchecking_main import read_passages, read_fact_examples
from factcheck import tokenize, WordRecallThresholdFactChecker

LABELS_PATH = "data/dev_labeled_ChatGPT.jsonl"
PASSAGES_PATH = "data/passages_bm25_ChatGPT_humfacts.jsonl"


def main():
    fact_to_passage = read_passages(PASSAGES_PATH)
    examples = read_fact_examples(LABELS_PATH, fact_to_passage)
    print("Loaded %d examples\n" % len(examples))

    print("LEVEL 1  The same word appearing twice in one fact")
    repeated = []
    for example in examples:
        tokens = tokenize(example.fact)
        if len(tokens) != len(set(tokens)):
            dupes = [w for w, c in collections.Counter(tokens).items() if c > 1]
            repeated.append((example.fact, dupes))
    for fact, dupes in repeated:
        print("   %-58s repeats %s" % (fact[:56], dupes))
    print("   %d of %d facts affected." % (len(repeated), len(examples)))

    print("LEVEL 2  The same passage served twice for one fact")
    dupe_passages = 0
    for example in examples:
        texts = [p["text"] for p in example.passages]
        if len(texts) != len(set(texts)):
            dupe_passages += 1
    print("   %d of %d facts affected." % (dupe_passages, len(examples)))


    print("LEVEL 3  The same fact text appearing twice in the dataset")
    counts = collections.Counter(e.fact for e in examples)
    duplicated = [t for t, c in counts.items() if c > 1]
    print("   %d distinct fact texts for %d examples." % (len(counts), len(examples)))

    checker = WordRecallThresholdFactChecker()
    unavoidable = 0
    for text in duplicated:
        copies = [e for e in examples if e.fact == text]
        golds = ["NS" if e.label == "IR" else e.label for e in copies]
        prediction = checker.predict(copies[0].fact, copies[0].passages)
        same_passages = len({id(e.passages) for e in copies}) == 1
        print("\n   \"%s\" appears %d times" % (text, len(copies)))
        print("     raw labels      : %s" % [e.label for e in copies])
        print("     after IR -> NS  : %s" % golds)
        print("     same passages   : %s" % same_passages)
        print("     our prediction  : %s (score %.3f)"
              % (prediction, checker.best_score(copies[0].fact, copies[0].passages)))
        if same_passages and len(set(golds)) > 1:
            unavoidable += len(copies) - golds.count(prediction)
            print("     -> contradictory: identical input, different correct answers.")

    if unavoidable:
        ceiling = (len(examples) - unavoidable) / len(examples)
        print("\n   Guaranteed-wrong examples: %d" % unavoidable)
        print("   Highest accuracy ANY model can reach here: %d/%d = %.4f"
              % (len(examples) - unavoidable, len(examples), ceiling))
        print("   Our 0.8235 is therefore %.1f%% of the achievable maximum."
              % (100 * 0.8235294117647058 / ceiling))


if __name__ == "__main__":
    main()
