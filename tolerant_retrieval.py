"""Tolerant retrieval: k-gram index, wildcard queries, edit-distance and Soundex correction."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from time import perf_counter

# Misspelled query word -> intended word. Used by the tolerant-retrieval experiment.
EXPERIMENT_QUERIES = [
    ("retrievel", "retrieval"),
    ("algorihm", "algorithm"),
    ("indx", "index"),
    ("stemmng", "stemming"),
    ("lemmatisation", "lemmatization"),
    ("tokenisation", "tokenization"),
    ("levenshtien", "levenshtein"),
    ("distanse", "distance"),
    ("compresion", "compression"),
    ("wildcrad", "wildcard"),
    ("positinal", "positional"),
    ("qeury", "query"),
    ("precison", "precision"),
    ("crawlr", "crawler"),
    ("dictionery", "dictionary"),
    ("soundx", "soundex"),
    ("fonetic", "phonetic"),
    ("reinforcment", "reinforcement"),
    ("gradiant", "gradient"),
    ("polcy", "policy"),
    ("rewrd", "reward"),
    ("nueral", "neural"),
    ("markoff", "markov"),
    ("eksploration", "exploration"),
    ("retreival", "retrieval"),
    ("ranknig", "ranking"),
    ("agnet", "agent"),
    ("bandet", "bandit"),
    ("convergance", "convergence"),
    ("enviroment", "environment"),
    ("snipet", "snippet"),
    ("kwery", "query"),
]

WILDCARD_EXAMPLES = ["lemmat*", "comput*", "*ization", "re*al", "st*m"]

SOUNDEX_CODES = {
    **dict.fromkeys("bfpv", "1"),
    **dict.fromkeys("cgjkqsxz", "2"),
    **dict.fromkeys("dt", "3"),
    "l": "4",
    **dict.fromkeys("mn", "5"),
    "r": "6",
}


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance: insertions, deletions and substitutions each cost 1."""
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        new = [i]
        for j, cb in enumerate(b, 1):
            new.append(min(new[-1] + 1, row[j] + 1, row[j - 1] + (ca != cb)))
        row = new
    return row[-1]


def soundex(word: str) -> str:
    """American Soundex code, e.g. robert and rupert -> R163."""
    word = "".join(ch for ch in word.lower() if ch.isalpha())
    if not word:
        return ""
    code, previous = word[0].upper(), SOUNDEX_CODES.get(word[0], "")
    for ch in word[1:]:
        digit = SOUNDEX_CODES.get(ch, "")
        if digit and digit != previous:
            code += digit
        if ch not in "hw":  # h and w do not separate letters with the same code
            previous = digit
    return (code + "000")[:4]


def kgrams(term: str, k: int = 2) -> set[str]:
    padded = f"${term}$"
    return {padded[i:i + k] for i in range(len(padded) - k + 1)}


def max_distance(word: str) -> int:
    """Edit-distance budget grows with word length to avoid over-correcting short words."""
    return 1 if len(word) <= 4 else 2 if len(word) <= 8 else 3


class TolerantIndex:
    """Vocabulary of surface word forms with k-gram and Soundex indexes."""

    def __init__(self, term_counts: Counter, k: int = 2):
        self.k = k
        self.counts = term_counts
        self.vocabulary = set(term_counts)
        self.kgram_index: dict[str, set[str]] = defaultdict(set)
        self.kgram_sizes: dict[str, int] = {}
        self.soundex_index: dict[str, set[str]] = defaultdict(set)
        for term in self.vocabulary:
            grams = kgrams(term, k)
            self.kgram_sizes[term] = len(grams)
            for gram in grams:
                self.kgram_index[gram].add(term)
            if term.isalpha():
                self.soundex_index[soundex(term)].add(term)

    # Wildcard queries -------------------------------------------------------
    def wildcard(self, pattern: str) -> list[str]:
        """Terms matching a pattern such as comput*, *tion or re*al, most frequent first."""
        pattern = pattern.lower()
        grams = set()
        for piece in f"${pattern}$".split("*"):
            grams |= {piece[i:i + self.k] for i in range(len(piece) - self.k + 1)}
        candidates = (
            set.intersection(*(self.kgram_index.get(gram, set()) for gram in grams))
            if grams else set(self.vocabulary)
        )
        regex = re.compile("^" + ".*".join(map(re.escape, pattern.split("*"))) + "$")
        return sorted((t for t in candidates if regex.match(t)), key=lambda t: (-self.counts[t], t))

    # Spelling correction ----------------------------------------------------
    def kgram_candidates(self, word: str, min_jaccard: float = 0.2) -> list[str]:
        grams = kgrams(word, self.k)
        overlap = Counter()
        for gram in grams:
            for term in self.kgram_index.get(gram, ()):
                overlap[term] += 1
        return [
            term for term, shared in overlap.items()
            if shared / (len(grams) + self.kgram_sizes[term] - shared) >= min_jaccard
        ]

    def _closest(self, word: str, candidates) -> tuple[str, int] | None:
        """Closest candidate within the distance budget; ties go to the more frequent term."""
        limit = max_distance(word)
        best = None
        for term in candidates:
            if abs(len(term) - len(word)) > limit:
                continue
            distance = edit_distance(word, term)
            if distance <= limit:
                key = (distance, -self.counts[term], term)
                if best is None or key < best:
                    best = key
        return (best[2], best[0]) if best else None

    def correct_brute_force(self, word: str):
        return self._closest(word, self.vocabulary)

    def correct_kgram(self, word: str):
        return self._closest(word, self.kgram_candidates(word))

    def correct_soundex(self, word: str):
        candidates = self.soundex_index.get(soundex(word), set()) if word.isalpha() else set()
        if not candidates:
            return None
        term = min(candidates, key=lambda t: (edit_distance(word, t), -self.counts[t], t))
        return term, edit_distance(word, term)

    def correct_token(self, word: str, stop_words: set[str]) -> dict:
        """Resolve one query token, choosing the first technique that applies."""
        row = {"Query token": word, "Soundex": soundex(word) if word.isalpha() else ""}
        if "*" in word:
            matches = self.wildcard(word)
            return {**row, "Technique": "Wildcard (k-gram index)", "Terms": matches, "Edit distance": ""}
        if word in self.vocabulary:
            return {**row, "Technique": "Exact match", "Terms": [word], "Edit distance": 0}
        if word in stop_words or len(word) <= 2 or not word.isalpha():
            return {**row, "Technique": "Not corrected (stop word, short or numeric)", "Terms": [word],
                    "Edit distance": ""}
        corrected = self.correct_kgram(word)
        if corrected:
            return {**row, "Technique": "Spelling (k-gram candidates + edit distance)",
                    "Terms": [corrected[0]], "Edit distance": corrected[1]}
        corrected = self.correct_soundex(word)
        if corrected:
            return {**row, "Technique": "Phonetic (Soundex)", "Terms": [corrected[0]],
                    "Edit distance": corrected[1]}
        return {**row, "Technique": "No correction found", "Terms": [], "Edit distance": ""}


def run_correction_experiment(index: TolerantIndex, queries=EXPERIMENT_QUERIES):
    """Compare brute-force edit distance, k-gram + edit distance and Soundex on known misspellings."""
    methods = {
        "Brute-force edit distance": (index.correct_brute_force, lambda w: len(index.vocabulary)),
        "K-gram + edit distance": (index.correct_kgram, lambda w: len(index.kgram_candidates(w))),
        "Soundex": (index.correct_soundex,
                    lambda w: len(index.soundex_index.get(soundex(w), ()))),
    }
    rows, totals = [], {name: {"correct": 0, "seconds": 0.0, "compared": 0} for name in methods}
    tested = [(wrong, right) for wrong, right in queries if right in index.vocabulary]
    for wrong, right in tested:
        row = {"Misspelled": wrong, "Intended": right}
        for name, (correct, compared) in methods.items():
            start = perf_counter()
            result = correct(wrong)
            totals[name]["seconds"] += perf_counter() - start
            totals[name]["compared"] += compared(wrong)
            term = result[0] if result else "(none)"
            totals[name]["correct"] += term == right
            row[name] = term + (" ✓" if term == right else " ✗")
        rows.append(row)
    summary = [
        {
            "Method": name,
            "Correct": f'{values["correct"]}/{len(tested)}',
            "Accuracy": values["correct"] / len(tested) if tested else 0.0,
            "Mean terms compared": values["compared"] / len(tested) if tested else 0.0,
            "Mean time per word (ms)": 1000 * values["seconds"] / len(tested) if tested else 0.0,
        }
        for name, values in totals.items()
    ]
    return rows, summary
