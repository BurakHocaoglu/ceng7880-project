"""Download and cache the HELM MMLU leaderboard (per-subject scores) and the
MMLU test questions for each subject.

Source: Stanford CRFM HELM, MMLU release v1.13.0 (public GCS bucket
crfm-helm-public). 57 subjects x 79 models, metric = exact match (accuracy),
5-shot multiple choice. Questions come from HELM's stored instances.json for
one model run (the questions are the same for every model).

Cached files (data/):
  mmlu_scores.csv     rows = subjects, columns = models, values = accuracy
  mmlu_n_eval.csv     number of test questions per subject
  mmlu_questions.json {subject: [question text, ...]}

Run once:  python mmlu_data.py
"""
from __future__ import annotations

import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
BUCKET = "https://storage.googleapis.com/crfm-helm-public/mmlu/benchmark_output"
RELEASE = f"{BUCKET}/releases/v1.13.0"
QUESTION_RUN = (f"{BUCKET}/runs/v1.0.0/mmlu:subject={{s}},method=multiple_choice_joint,"
                "model=01-ai_yi-34b,eval_split=test,groups=mmlu_{s}/instances.json")


def _get(url):
    with urllib.request.urlopen(url, timeout=60) as f:
        return json.load(f)


def download():
    os.makedirs(DATA, exist_ok=True)
    top = _get(f"{RELEASE}/groups/json/mmlu_mmlu.json")
    subjects = [s.split("subject=")[1].split(",")[0]
                for s in top["rows"][0][1]["run_spec_names"]]

    def subject_table(s):
        t = _get(f"{RELEASE}/groups/json/mmlu_mmlu_subject:{s}.json")
        hdr = [h["value"] for h in t["header"]]
        em, ne = hdr.index("EM"), hdr.index("# eval")
        return s, {row[0]["value"]: (row[em].get("value"), row[ne].get("value"))
                   for row in t["rows"]}

    def questions(s):
        inst = _get(QUESTION_RUN.format(s=s))
        return s, [i["input"]["text"].strip() for i in inst]

    with ThreadPoolExecutor(16) as ex:
        tables = dict(ex.map(subject_table, subjects))
        qs = dict(ex.map(questions, subjects))

    models = sorted(set.intersection(*(set(t) for t in tables.values())))
    scores = pd.DataFrame({m: [tables[s][m][0] for s in subjects] for m in models},
                          index=subjects, dtype=float)
    scores = scores.dropna(axis=1)
    n_eval = pd.Series({s: int(np.nanmax([v[1] for v in tables[s].values() if v[1]]))
                        for s in subjects}, name="n_eval")
    scores.to_csv(os.path.join(DATA, "mmlu_scores.csv"))
    n_eval.to_csv(os.path.join(DATA, "mmlu_n_eval.csv"))
    json.dump(qs, open(os.path.join(DATA, "mmlu_questions.json"), "w"))
    print(f"saved {scores.shape[0]} subjects x {scores.shape[1]} models, "
          f"{sum(map(len, qs.values()))} questions -> {DATA}")


def load():
    """Return (scores DataFrame [subjects x models], n_eval Series, questions dict)."""
    p = os.path.join(DATA, "mmlu_scores.csv")
    if not os.path.exists(p):
        download()
    scores = pd.read_csv(p, index_col=0)
    n_eval = pd.read_csv(os.path.join(DATA, "mmlu_n_eval.csv"), index_col=0)["n_eval"]
    qs = json.load(open(os.path.join(DATA, "mmlu_questions.json")))
    return scores, n_eval, qs


if __name__ == "__main__":
    download()
