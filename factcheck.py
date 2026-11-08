# factcheck.py

import torch
from typing import List
import numpy as np
import spacy
import gc
import gc
import re
import math
from collections import Counter
from nltk.stem import PorterStemmer


STOP_WORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she",
    "her", "hers", "herself", "it", "its", "itself", "they", "them", "their",
    "theirs", "themselves", "what", "which", "who", "whom", "this", "that",
    "these", "those", "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an",
    "the", "and", "but", "if", "or", "because", "as", "until", "while", "of",
    "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to", "from",
    "up", "down", "in", "out", "on", "off", "over", "under", "again",
    "further", "then", "once", "here", "there", "when", "where", "why", "how",
    "all", "any", "both", "each", "few", "more", "most", "other", "some",
    "such", "only", "own", "same", "so", "than", "too", "very", "s", "t",
    "can", "will", "just", "should", "now", "d", "ll", "m", "o", "re", "ve",
    "y",
}


_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STEMMER = PorterStemmer()

_LEMMATIZER = None
_LEMMATIZER_TRIED = False


def _get_lemmatizer():
    global _LEMMATIZER, _LEMMATIZER_TRIED
    if not _LEMMATIZER_TRIED:
        _LEMMATIZER_TRIED = True
        try:
            from nltk.stem import WordNetLemmatizer
            candidate = WordNetLemmatizer()
            candidate.lemmatize("tests")
            _LEMMATIZER = candidate
        except Exception:
            _LEMMATIZER = None
    return _LEMMATIZER


def tokenize(text: str, remove_stopwords: bool = True, stem: bool = True,
             lemmatize: bool = False) -> List[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOP_WORDS]
    if lemmatize:
        lemmatizer = _get_lemmatizer()
        if lemmatizer is not None:
            return [lemmatizer.lemmatize(lemmatizer.lemmatize(t, "v"), "n")
                    for t in tokens]
    if stem:
        tokens = [_STEMMER.stem(t) for t in tokens]
    return tokens


def split_sentences(text: str) -> List[str]:
    text = text.replace("<s>", " ").replace("</s>", " ")
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def cosine(vec_a: dict, vec_b: dict) -> float:
    shared = set(vec_a) & set(vec_b)
    dot = sum(vec_a[w] * vec_b[w] for w in shared)
    norm_a = math.sqrt(sum(w * w for w in vec_a.values()))
    norm_b = math.sqrt(sum(w * w for w in vec_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class FactExample(object):
    """
    :param fact: A string representing the fact to make a prediction on
    :param passages: List[dict], where each dict has keys "title" and "text". "title" denotes the title of the
    Wikipedia page it was taken from; you generally don't need to use this. "text" is a chunk of text, which may or
    may not align with sensible paragraph or sentence boundaries
    :param label: S, NS, or IR for Supported, Not Supported, or Irrelevant. Note that we will ignore the Irrelevant
    label for prediction, so your model should just predict S or NS, but we leave it here so you can look at the
    raw data.
    """
    def __init__(self, fact: str, passages: List[dict], label: str):
        self.fact = fact
        self.passages = passages
        self.label = label

    def __repr__(self):
        return repr("fact=" + repr(self.fact) + "; label=" + repr(self.label) + "; passages=" + repr(self.passages))


class EntailmentModel(object):
    def __init__(self, model, tokenizer, cuda=False):
        self.model = model
        self.tokenizer = tokenizer
        self.cuda = cuda

    def check_entailment(self, premise: str, hypothesis: str):
        with torch.no_grad():
            # Tokenize the premise and hypothesis
            inputs = self.tokenizer(premise, hypothesis, return_tensors='pt', truncation=True, max_length=512, padding=True)
            if self.cuda:
                inputs = {key: value.to('cuda') for key, value in inputs.items()}
            # Get the model's prediction
            outputs = self.model(**inputs)
            logits = outputs.logits

        # Note that the labels are ["entailment", "neutral", "contradiction"]. There are a number of ways to map
        # these logits or probabilities to classification decisions; you'll have to decide how you want to do this.

        probabilities = torch.softmax(logits, dim=1)[0].tolist()

        result = {
            "entailment": probabilities[0],
            "neutral": probabilities[1],
            "contradiction": probabilities[2],
        }

        # To prevent out-of-memory (OOM) issues during autograding, we explicitly delete
        # objects inputs, outputs, logits, and any results that are no longer needed after the computation.
        del inputs, outputs, logits
        gc.collect()

        return result

    def check_entailment_batch(self, premises: List[str], hypothesis: str):
        with torch.no_grad():
            inputs = self.tokenizer(premises, [hypothesis] * len(premises), return_tensors='pt',
                                    truncation=True, max_length=512, padding=True)
            if self.cuda:
                inputs = {key: value.to('cuda') for key, value in inputs.items()}
            outputs = self.model(**inputs)
            logits = outputs.logits

        probabilities = torch.softmax(logits, dim=1).tolist()

        results = [{"entailment": row[0], "neutral": row[1], "contradiction": row[2]}
                   for row in probabilities]

        del inputs, outputs, logits
        gc.collect()

        return results


class FactChecker(object):
    """
    Fact checker base type
    """

    def predict(self, fact: str, passages: List[dict]) -> str:
        """
        Makes a prediction on the given sentence
        :param fact: same as FactExample
        :param passages: same as FactExample
        :return: "S" (supported) or "NS" (not supported)
        """
        raise Exception("Don't call me, call my subclasses")


class RandomGuessFactChecker(FactChecker):
    def predict(self, fact: str, passages: List[dict]) -> str:
        prediction = np.random.choice(["S", "NS"])
        return prediction


class AlwaysEntailedFactChecker(FactChecker):
    def predict(self, fact: str, passages: List[dict]) -> str:
        return "S"


class WordRecallThresholdFactChecker(FactChecker):
    def __init__(self, threshold: float = 0.63, metric: str = "recall",
                 remove_stopwords: bool = True, stem: bool = True,
                 lemmatize: bool = False):
        self.threshold = threshold
        self.metric = metric
        self.remove_stopwords = remove_stopwords
        self.stem = stem
        self.lemmatize = lemmatize

    def _tokens(self, text: str) -> List[str]:
        return tokenize(text, self.remove_stopwords, self.stem, self.lemmatize)

    def _idf(self, passages: List[dict]) -> dict:
        sentences = [self._tokens(s) for p in passages for s in split_sentences(p["text"])]
        n = len(sentences)
        if n == 0:
            return {}
        doc_freq = Counter()
        for sent in sentences:
            for word in set(sent):
                doc_freq[word] += 1
        return {w: math.log((n + 1) / (c + 1)) + 1.0 for w, c in doc_freq.items()}

    def score(self, fact: str, passage_text: str, idf: dict = None) -> float:
        metric = self.metric[:-5] if self.metric.endswith("_sent") else self.metric

        fact_words = set(self._tokens(fact))
        passage_words = set(self._tokens(passage_text))
        if not fact_words:
            return 0.0
        shared = fact_words & passage_words

        if metric == "recall":
            return len(shared) / len(fact_words)

        if metric == "jaccard":
            return len(shared) / len(fact_words | passage_words)

        if metric == "idf_recall":
            if not idf:
                return len(shared) / len(fact_words)
            total = sum(idf.get(w, 1.0) for w in fact_words)
            found = sum(idf.get(w, 1.0) for w in shared)
            return found / total if total > 0 else 0.0

        if metric == "tfidf_cosine":
            fact_vec = self._tfidf_vector(self._tokens(fact), idf)
            text_vec = self._tfidf_vector(self._tokens(passage_text), idf)
            return cosine(fact_vec, text_vec)

        raise ValueError("Unknown metric: " + self.metric)

    def _tfidf_vector(self, tokens: List[str], idf: dict) -> dict:
        weights = {}
        for word, count in Counter(tokens).items():
            weights[word] = (1.0 + math.log(count)) * (idf or {}).get(word, 1.0)
        return weights

    def best_score(self, fact: str, passages: List[dict]) -> float:
        if not passages:
            return 0.0

        base = self.metric[:-5] if self.metric.endswith("_sent") else self.metric
        idf = self._idf(passages) if base in ("idf_recall", "tfidf_cosine") else None

        if self.metric.endswith("_sent"):
            units = [s for p in passages for s in split_sentences(p["text"])]
        else:
            units = [p["text"] for p in passages]

        if not units:
            return 0.0
        return max(self.score(fact, unit, idf) for unit in units)

    def predict(self, fact: str, passages: List[dict]) -> str:
        return "S" if self.best_score(fact, passages) >= self.threshold else "NS"


class EntailmentFactChecker(FactChecker):
    def __init__(self, ent_model, threshold: float = 0.65,
                 prune_overlap: float = 0.10, max_premises: int = 20,
                 window: int = 2, title_prefix: bool = True,
                 score_mode: str = "entailment", batch_size: int = 8):
        self.ent_model = ent_model
        self.threshold = threshold
        self.prune_overlap = prune_overlap
        self.max_premises = max_premises
        self.window = window
        self.title_prefix = title_prefix
        self.score_mode = score_mode
        self.batch_size = batch_size
        self.overlap = WordRecallThresholdFactChecker()

    def candidate_premises(self, fact: str, passages: List[dict]) -> List[str]:
        scored = []
        for passage in passages:
            sentences = split_sentences(passage["text"])
            title = passage.get("title", "")
            for i in range(len(sentences)):
                chunk = " ".join(sentences[i:i + self.window])
                premise = (title + ". " + chunk) if (self.title_prefix and title) else chunk
                scored.append((self.overlap.score(fact, chunk), premise))
                if i + self.window >= len(sentences):
                    break

        scored.sort(key=lambda pair: pair[0], reverse=True)
        kept = [p for score, p in scored if score >= self.prune_overlap]

        if not kept and scored:
            kept = [scored[0][1]]

        return kept[:self.max_premises]

    def unit_score(self, probabilities: dict) -> float:
        if self.score_mode == "entailment":
            return probabilities["entailment"]
        if self.score_mode == "entail_minus_contra":
            return max(0.0, probabilities["entailment"] - probabilities["contradiction"])
        raise ValueError("Unknown score_mode: " + self.score_mode)

    def best_entailment(self, fact: str, passages: List[dict]) -> float:
        premises = self.candidate_premises(fact, passages)
        best = 0.0
        for start in range(0, len(premises), self.batch_size):
            batch = premises[start:start + self.batch_size]
            for probabilities in self.ent_model.check_entailment_batch(batch, fact):
                best = max(best, self.unit_score(probabilities))
            if best > 0.99:
                break
        return best

    def predict(self, fact: str, passages: List[dict]) -> str:
        return "S" if self.best_entailment(fact, passages) >= self.threshold else "NS"


# OPTIONAL
class DependencyRecallThresholdFactChecker(FactChecker):
    def __init__(self):
        self.nlp = spacy.load('en_core_web_sm')

    def predict(self, fact: str, passages: List[dict]) -> str:
        raise Exception("Implement me")

    def get_dependencies(self, sent: str):
        """
        Returns a set of relevant dependencies from sent
        :param sent: The sentence to extract dependencies from
        :param nlp: The spaCy model to run
        :return: A set of dependency relations as tuples (head, label, child) where the head and child are lemmatized
        if they are verbs. This is filtered from the entire set of dependencies to reflect ones that are most
        semantically meaningful for this kind of fact-checking
        """
        # Runs the spaCy tagger
        processed_sent = self.nlp(sent)
        relations = set()
        for token in processed_sent:
            ignore_dep = ['punct', 'ROOT', 'root', 'det', 'case', 'aux', 'auxpass', 'dep', 'cop', 'mark']
            if token.is_punct or token.dep_ in ignore_dep:
                continue
            # Simplify the relation to its basic form (root verb form for verbs)
            head = token.head.lemma_ if token.head.pos_ == 'VERB' else token.head.text
            dependent = token.lemma_ if token.pos_ == 'VERB' else token.text
            relation = (head, token.dep_, dependent)
            relations.add(relation)
        return relations
