"""Datasets, stratified subsampling, and sentence segmentation.

The paper evaluates on stratified subsets (Table 3), not the full corpora, with
seeds 42/123/456. That matters more than it looks: a model trained on 1.5k
examples is a different object from the same architecture trained on the full
set, so published full-data baselines cannot be reused as reference points. We
therefore train *every* baseline ourselves on the same subsets.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# tag -> (hf path, config, text field(s), label field, n_train, n_test, n_labels)
SPECS: Dict[str, dict] = {
    "ag_news":   dict(path="ag_news", text=("text",), label="label",
                      n_train=1500, n_test=375, n_labels=4, multilabel=False),
    "dbpedia":   dict(path="dbpedia_14", text=("title", "content"), label="label",
                      n_train=1500, n_test=375, n_labels=14, multilabel=False),
    "amazon":    dict(path="amazon_polarity", text=("title", "content"), label="label",
                      n_train=1500, n_test=375, n_labels=2, multilabel=False),
    "newsgroups": dict(path="SetFit/20_newsgroups", text=("text",), label="label",
                       n_train=3000, n_test=750, n_labels=20, multilabel=False),
    "imdb":      dict(path="imdb", text=("text",), label="label",
                      n_train=1500, n_test=250, n_labels=2, multilabel=False),
    "yahoo":     dict(path="yahoo_answers_topics", label="topic",
                      text=("question_title", "question_content", "best_answer"),
                      n_train=1500, n_test=375, n_labels=10, multilabel=False),
    # GLUE test splits ship unlabeled (label = -1), so validation is the
    # de-facto test set; using "test" silently yields an empty evaluation.
    "sst2":      dict(path="glue", name="sst2", text=("sentence",), label="label",
                      n_train=1500, n_test=375, n_labels=2, multilabel=False,
                      test_split="validation"),
    "mrpc":      dict(path="glue", name="mrpc", text=("sentence1", "sentence2"),
                      label="label", n_train=2400, n_test=600, n_labels=2,
                      multilabel=False, test_split="validation"),
    "mnli":      dict(path="glue", name="mnli", text=("premise", "hypothesis"),
                      label="label", n_train=3000, n_test=750, n_labels=3,
                      multilabel=False, test_split="validation_matched"),
    "snli":      dict(path="stanfordnlp/snli", text=("premise", "hypothesis"),
                      label="label", n_train=3000, n_test=750, n_labels=3,
                      multilabel=False),
}

_SENT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def split_sentences(text: str, min_chars: int = 3) -> List[str]:
    """Segment a document into sentences.

    Uses NLTK's Punkt when available and falls back to a punctuation/newline
    regex otherwise, so the pipeline never silently depends on an optional
    download. Newlines are treated as breaks because several of these corpora
    (Newsgroups, Yahoo) are newline-structured rather than punctuated.
    """
    text = (text or "").strip()
    if not text:
        return []
    try:
        import nltk
        sents = nltk.sent_tokenize(text)
    except Exception:
        sents = _SENT_RE.split(text)
    out = [s.strip() for s in sents if len(s.strip()) >= min_chars]
    return out or [text]


@dataclass
class Example:
    sentences: List[str]
    label: object
    text: str = ""

    @property
    def n_sentences(self) -> int:
        return len(self.sentences)


def _join_fields(row: dict, fields: Sequence[str]) -> str:
    parts = [str(row.get(f, "") or "").strip() for f in fields]
    return " ".join(p for p in parts if p)


def stratified_indices(labels: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Class-proportional sample of size ~n, deterministic given the seed."""
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(labels, return_counts=True)
    n = min(n, len(labels))
    quota = np.maximum(1, np.round(counts / counts.sum() * n).astype(int))
    picked: List[int] = []
    for c, q in zip(classes, quota):
        idx = np.flatnonzero(labels == c)
        take = min(q, len(idx))
        picked.extend(rng.choice(idx, size=take, replace=False).tolist())
    picked = np.array(sorted(picked))
    if len(picked) > n:                       # rounding can overshoot
        picked = rng.choice(picked, size=n, replace=False)
        picked.sort()
    return picked


def load_dataset_split(tag: str, seed: int = 42,
                       max_sentences: int = 64,
                       n_test: Optional[int] = None,
                       ) -> Tuple[List[Example], List[Example], dict]:
    """Load one benchmark and return stratified train/test example lists.

    ``n_test`` overrides the evaluation size in SPECS. The defaults there are a
    few hundred documents, which is enough for an accuracy number but leaves
    single-digit counts of any rare per-document event; a study of such an event
    needs a larger evaluation set without touching the training set, so the
    override is deliberately test-only. The train subsample is unaffected, so a
    run with a larger ``n_test`` is directly comparable to one without.

    Enlarging is capped by the upstream split. Asking for more than it holds
    raises rather than silently returning fewer, since a quietly truncated
    evaluation set is exactly the failure that makes a rare-event rate
    unreadable.
    """
    from datasets import load_dataset

    spec = SPECS[tag]
    kw = {"path": spec["path"]}
    if spec.get("name"):
        kw["name"] = spec["name"]
    ds = load_dataset(**kw)

    train_split = spec.get("train_split", "train")
    test_split = spec.get("test_split", "test" if "test" in ds else "validation")

    def build(split: str, n: int) -> List[Example]:
        d = ds[split]
        labels = np.asarray(d[spec["label"]])
        keep = labels >= 0                      # SNLI/MNLI use -1 for unlabeled
        if not keep.all():
            d = d.select(np.flatnonzero(keep).tolist())
            labels = np.asarray(d[spec["label"]])
        idx = stratified_indices(labels, n, seed)
        sub = d.select(idx.tolist())
        out: List[Example] = []
        n_empty = 0
        for row in sub:
            text = _join_fields(row, spec["text"])
            sents = split_sentences(text)[:max_sentences]
            if not sents:
                # Some corpora (20 Newsgroups) ship documents whose body is
                # empty after header stripping. They carry no signal, and an
                # empty sentence list crashes any tokenizer downstream, so they
                # are dropped rather than silently passed on as [""].
                n_empty += 1
                continue
            out.append(Example(sentences=sents, label=row[spec["label"]], text=text))
        if n_empty:
            print(f"# {tag}/{split}: dropped {n_empty} empty documents")
        return out

    want_test = spec["n_test"] if n_test is None else int(n_test)
    have = len(ds[test_split])
    if want_test > have:
        raise ValueError(
            f"{tag}: asked for n_test={want_test} but the {test_split!r} split "
            f"holds {have} rows. Truncating would leave the evaluation size "
            f"unstated, so this is an error.")
    train = build(train_split, spec["n_train"])
    test = build(test_split, want_test)
    meta = {"tag": tag, "n_labels": spec["n_labels"],
            "multilabel": spec["multilabel"], "seed": seed,
            "n_train": len(train), "n_test": len(test),
            "avg_sentences": float(np.mean([e.n_sentences for e in train]))}
    return train, test, meta


def add_distractors(examples: List["Example"], n_distractors: int,
                    seed: int = 0, mode: str = "irrelevant",
                    source: Optional[List["Example"]] = None
                    ) -> Tuple[List["Example"], List[List[int]]]:
    """Pad each document with sentences that do not carry its label.

    Every selection method measured in this repository failed, and these
    corpora are a plausible reason: reading half an IMDb review costs nothing,
    random selection matches PageRank, and a label-free oracle sits +0.63 above
    teacher evidence. A selector cannot show an advantage where selection does
    not decide the answer, so this makes it decide.

    ``mode`` controls what the padding is, and the distinction matters more
    than it looks. A first version drew padding from documents of the *other*
    label; that does not hide the evidence, it cancels it — a ten-sentence
    review padded with ten opposite-sentiment sentences has no majority signal
    left, and reading the whole document scored 50.0% on a binary task. Nothing
    can be measured in a regime where the label is no longer recoverable.

    ``irrelevant``  padding from ``source`` — a different corpus, so the
                    sentences are off-topic rather than contradictory. Reading
                    everything still yields the right answer; only a budgeted
                    selector is embarrassed. This is the regime of interest.
    ``same_label``  padding from documents sharing the label. The **control**:
                    the document gets equally long but no harder to read, which
                    separates "selection got harder" from "the input got
                    longer".
    ``opposite``    the original, kept only so the failed design stays
                    reproducible.

    The returned index lists mark which sentences are original, so "did the
    selector find them" is checkable without going through accuracy.
    """
    rng = np.random.default_rng(seed)
    if mode == "irrelevant":
        if not source:
            raise ValueError("mode='irrelevant' needs a source corpus")
        pool_all = [s for e in source for s in e.sentences]
    elif mode in ("same_label", "opposite"):
        by: Dict[object, List[str]] = {}
        for e in examples:
            by.setdefault(_label_key(e.label), []).extend(e.sentences)
        if mode == "opposite" and len(by) < 2:
            raise ValueError("mode='opposite' needs at least two labels")
    else:
        raise ValueError(f"unknown distractor mode: {mode}")

    out, originals = [], []
    for e in examples:
        if mode == "irrelevant":
            src = pool_all
        elif mode == "same_label":
            src = by[_label_key(e.label)]
        else:
            k = _label_key(e.label)
            src = [s for kk in by if kk != k for s in by[kk]]
        take = rng.choice(len(src), size=min(n_distractors, len(src)),
                          replace=False)
        merged = list(e.sentences) + [src[i] for i in take]
        order = rng.permutation(len(merged))
        sents = [merged[i] for i in order]
        keep = sorted(int(np.flatnonzero(order == i)[0])
                      for i in range(len(e.sentences)))
        out.append(Example(sentences=sents, label=e.label, text=" ".join(sents)))
        originals.append(keep)
    return out, originals


def _label_key(label):
    """Hashable key for single- or multi-label targets."""
    if isinstance(label, (list, tuple, np.ndarray)):
        return tuple(int(x) for x in np.asarray(label).ravel())
    return int(label)


def stratified_head(examples: List["Example"], n: int, seed: int = 0
                    ) -> List["Example"]:
    """Take ``n`` examples with the label mix of the whole split.

    ``load_dataset_split`` returns documents grouped by label, so a plain
    prefix is a single class on a binary corpus. Every ``--limit`` smoke in
    this repository was therefore trained and evaluated on one class, which is
    why they sat at the majority-class rate and looked like a scale problem.
    """
    if n <= 0 or n >= len(examples):
        return list(examples)
    rng = np.random.default_rng(seed)
    by: Dict[object, List[int]] = {}
    for i, e in enumerate(examples):
        by.setdefault(_label_key(e.label), []).append(i)
    keys = sorted(by, key=lambda k: -len(by[k]))
    picked: List[int] = []
    per = max(1, n // max(len(keys), 1))
    for k in keys:
        idx = by[k]
        picked += list(rng.permutation(idx)[:per])
    if len(picked) < n:                       # top up from the largest classes
        rest = [i for i in range(len(examples)) if i not in set(picked)]
        picked += list(rng.permutation(rest)[: n - len(picked)])
    return [examples[i] for i in sorted(picked[:n])]
