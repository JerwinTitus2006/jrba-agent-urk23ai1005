"""Offline BM25 search over the KTS policy documents."""

import math
import re
import sys
from collections import Counter
from pathlib import Path

# AI-assisted (master prompt, Task 1); personal review and verification reported by user.
STOPWORDS = set("a an the is are was to of and or in on for my i me you your we our it this that do does what how can with be if at by from".split())


def tokenize(text):
    return [word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in STOPWORDS]


def load_chunks(docs_dir="docs"):
    chunks = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        number = 0
        for block in re.split(r"\n\s*\n", path.read_text(encoding="utf-8")):
            block = block.strip()
            if not block or block.startswith("#"):
                continue
            number += 1
            chunks.append({"id": f"{path.name}#{number}", "source": path.name, "text": block})
    return chunks


class PolicySearch:
    def __init__(self, docs_dir="docs"):
        self.chunks = load_chunks(docs_dir)
        self.words = [Counter(tokenize(chunk["text"])) for chunk in self.chunks]
        self.lengths = [sum(counts.values()) for counts in self.words]
        self.avgdl = sum(self.lengths) / len(self.lengths) if self.lengths else 0

    def search(self, query, k=3):
        if not self.avgdl or k <= 0:
            return []
        terms = set(tokenize(query))
        n = len(self.chunks)
        dfs = {word: sum(word in counts for counts in self.words) for word in terms}
        results = []
        for chunk, counts, length in zip(self.chunks, self.words, self.lengths):
            score = 0.0
            for word in sorted(terms):
                tf = counts[word]
                if tf:
                    idf = math.log(1 + (n - dfs[word] + 0.5) / (dfs[word] + 0.5))
                    score += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * length / self.avgdl))
            if score > 0:
                results.append((score, chunk))
        results.sort(key=lambda item: (-item[0], item[1]["id"]))
        return [{**chunk, "score": round(score, 3)} for score, chunk in results[:k]]


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print('Usage: python rag.py "<question>"', file=sys.stderr)
        return 1
    for result in PolicySearch().search(args[0]):
        print(f"{result['score']:.3f} {result['id']} {result['text'][:70]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
