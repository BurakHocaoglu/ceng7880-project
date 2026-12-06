"""Forward task embeddings: text (description + sample prompts) -> R^d.

Encoder: SIF sentence embedding (Arora, Liang & Ma, 2017) over pretrained
spaCy en_core_web_md word vectors (300-d, GloVe-style). Each task is one
"document" made of a short description plus sample questions:

    v(task) = mean over tokens w of  a / (a + p(w)) * vec(w)

with p(w) the word frequency over all MMLU questions, then the first common
principal component (shared by all tasks: generic "exam question" direction)
is removed. Vectors are L2-normalised, so Euclidean distance between them is
sqrt(2 - 2 cos): a monotone function of cosine distance, which keeps us in
the Euclidean setting where the paper's Theorems 1-2 apply.

Why not a sentence-transformer? HuggingFace is not reachable from this
sandbox. The encoder is a plug-in: anything mapping text -> vector works with
`TaskEncoder(embed_fn=...)`, e.g. SentenceTransformer("all-MiniLM-L6-v2").encode.

Dimension reduction: the paper's caveat (see demo.py, part 6) is that "close"
shrinks like r/sqrt(dim). We fit a PCA on the *reference* task set once and
treat it as part of the fixed encoder, so adding clones to a suite later does
not move any existing task (the weighting function, not the encoder, must
handle the clones).
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np

_TOKEN = re.compile(r"[A-Za-z]+(?:'[a-z]+)?|\d+")


def pretty(subject: str) -> str:
    return subject.replace("_", " ")


def describe(subject: str, variant: int = 0) -> str:
    """Short task description. variant > 0 gives a paraphrase (used for clones)."""
    s = pretty(subject)
    templates = [
        "Multiple choice exam questions on {s}.",
        "A test of knowledge in {s}, asked as four-option questions.",
        "Evaluate how well a model answers {s} questions.",
        "Questions covering the field of {s}, with one correct answer.",
        "Benchmark subset: {s}. Pick the correct option.",
    ]
    return templates[variant % len(templates)].format(s=s)


class TaskEncoder:
    def __init__(self, corpus: list[str], a: float = 1e-3, embed_fn=None):
        """corpus: all texts used to estimate word frequencies (SIF weights)."""
        self.embed_fn = embed_fn
        self.a = a
        if embed_fn is None:
            import spacy
            self.vocab = spacy.load("en_core_web_md", exclude=["tagger", "parser", "ner",
                                                               "lemmatizer", "attribute_ruler",
                                                               "senter"]).vocab
            cnt = Counter(t for doc in corpus for t in _TOKEN.findall(doc.lower()))
            tot = sum(cnt.values())
            self.p = {w: c / tot for w, c in cnt.items()}
        self.pc = None
        self.pca = None

    def _raw(self, text: str) -> np.ndarray:
        if self.embed_fn is not None:
            return np.asarray(self.embed_fn([text])[0], float)
        acc, n = np.zeros(300), 0
        for w in _TOKEN.findall(text.lower()):
            lex = self.vocab[w]
            if lex.has_vector:
                acc += self.a / (self.a + self.p.get(w, 0.0)) * lex.vector
                n += 1
        return acc / max(n, 1)

    def raw(self, texts: list[str]) -> np.ndarray:
        V = np.array([self._raw(t) for t in texts])
        if self.pc is not None:
            V = V - np.outer(V @ self.pc, self.pc)          # remove common component
        return V / np.linalg.norm(V, axis=1, keepdims=True)

    def fit(self, texts: list[str], dim: int | None = 8):
        """Fit the common component and the PCA on the reference task set."""
        V = np.array([self._raw(t) for t in texts])
        if self.embed_fn is None:
            _, _, vt = np.linalg.svd(V, full_matrices=False)
            self.pc = vt[0]
        U = self.raw(texts)
        self.mean = U.mean(0)
        if dim is not None:
            _, s, vt = np.linalg.svd(U - self.mean, full_matrices=False)
            self.pca = vt[:dim]
            self.explained = (s[:dim] ** 2).sum() / (s ** 2).sum()
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        U = self.raw(texts)
        return U if self.pca is None else (U - self.mean) @ self.pca.T


def task_text(subject: str, questions: list[str], n_questions: int = 40,
              rng: np.random.Generator | None = None, variant: int = 0) -> str:
    """Description + a sample of the task's prompts."""
    rng = rng or np.random.default_rng(0)
    idx = rng.choice(len(questions), size=min(n_questions, len(questions)), replace=False)
    return describe(subject, variant) + "\n" + "\n".join(questions[i] for i in idx)
