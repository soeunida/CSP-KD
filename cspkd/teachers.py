"""Teacher fine-tuning and caching of everything the student needs.

Teachers are frozen after fine-tuning, so their logits and sentence embeddings
depend only on (dataset, seed, teacher). We compute them once and cache them,
which makes the four training arms comparable by construction: every arm sees
identical teacher supervision and identical pruning decisions, and the only
thing that varies is the objective.

Teachers are fine-tuned **on the same stratified subset the student trains on**.
Reusing published full-data checkpoints would make the teacher a different
object from what the setup describes, and the resulting deltas would not be
comparable to anything.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .data import Example
from .utils import LOGGER


class TextDS(Dataset):
    def __init__(self, texts: Sequence[str], labels: Sequence, tok, max_len: int):
        self.texts, self.labels, self.tok, self.max_len = list(texts), list(labels), tok, max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, i: int):
        enc = self.tok(self.texts[i], truncation=True, max_length=self.max_len)
        enc["labels"] = self.labels[i]
        return enc


def collate(tok):
    def f(batch):
        labels = [b.pop("labels") for b in batch]
        out = tok.pad(batch, padding=True, return_tensors="pt")
        y = torch.tensor(labels)
        out["labels"] = y.float() if y.dim() > 1 else y.long()
        return out
    return f


def finetune(model_id: str, train: List[Example], n_labels: int, device: str,
             multilabel: bool = False, epochs: int = 3, lr: float = 2e-5,
             bs: int = 16, max_len: int = 256, seed: int = 42):
    """Fine-tune one encoder on the sampled training subset."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, num_labels=n_labels,
        problem_type="multi_label_classification" if multilabel else None,
    ).to(device)

    dl = DataLoader(TextDS([e.text for e in train], [e.label for e in train],
                           tok, max_len),
                    batch_size=bs, shuffle=True, collate_fn=collate(tok))
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LinearLR(
        opt, start_factor=1.0, end_factor=0.1, total_iters=max(1, epochs * len(dl)))
    model.train()
    for ep in range(epochs):
        tot = 0.0
        for batch in dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            opt.zero_grad(set_to_none=True)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += float(out.loss.detach())
        LOGGER.info("  [%s] epoch %d/%d loss=%.4f", model_id, ep + 1, epochs,
                    tot / max(1, len(dl)))
    model.eval()
    return model, tok


@torch.no_grad()
def predict_logits(model, tok, texts: Sequence[str], device: str,
                   bs: int = 32, max_len: int = 256) -> np.ndarray:
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(list(texts[i:i + bs]), padding=True, truncation=True,
                  max_length=max_len, return_tensors="pt").to(device)
        out.append(model(**enc).logits.float().cpu().numpy())
    return np.concatenate(out, axis=0)


@torch.no_grad()
def sentence_embeddings(model, tok, sentences: Sequence[str], device: str,
                        bs: int = 64, max_len: int = 128) -> np.ndarray:
    """Mean-pooled final-layer token states (paper Eq. 1).

    The classification head is bypassed; we read the encoder body so the
    embedding is a sentence representation rather than a class score.
    """
    body = getattr(model, "base_model", model)
    out = []
    for i in range(0, len(sentences), bs):
        enc = tok(list(sentences[i:i + bs]), padding=True, truncation=True,
                  max_length=max_len, return_tensors="pt").to(device)
        h = body(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        out.append(((h * m).sum(1) / m.sum(1).clamp_min(1e-6)).float().cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, 768), np.float32)


@dataclass
class TeacherCache:
    """Frozen teacher outputs for one split."""

    logits: np.ndarray                 # (n_examples, M, C)
    sent_emb: List[np.ndarray]         # per example: (M, N_i, d)
    model_ids: List[str]
    is_encoder: np.ndarray             # (M,) 1 for encoder teachers
    # Per-sentence classifier logits, per example: (M, N_i, C). Used to score
    # how much label evidence each sentence carries on its own; costs one extra
    # head application on sentences that are already being encoded.
    sent_logits: Optional[List[np.ndarray]] = None

    def save(self, path: str) -> None:
        np.savez_compressed(
            path, logits=self.logits, model_ids=np.array(self.model_ids),
            is_encoder=self.is_encoder,
            **{f"emb_{i}": e for i, e in enumerate(self.sent_emb)})

    @staticmethod
    def load(path: str) -> "TeacherCache":
        z = np.load(path, allow_pickle=False)
        n = int(z["logits"].shape[0])
        return TeacherCache(
            logits=z["logits"], sent_emb=[z[f"emb_{i}"] for i in range(n)],
            model_ids=[str(s) for s in z["model_ids"]], is_encoder=z["is_encoder"])


def cache_key(dataset: str, seed: int, teacher_ids: Sequence[str], split: str,
              epochs: int, max_len: int) -> str:
    h = hashlib.sha1("|".join([dataset, str(seed), ",".join(teacher_ids),
                               split, str(epochs), str(max_len)]).encode()).hexdigest()[:12]
    return f"teachers_{dataset}_s{seed}_{split}_{h}.npz"


def build_teacher_cache(teacher_ids: Sequence[str], train: List[Example],
                        target: List[Example], n_labels: int, device: str,
                        multilabel: bool = False, epochs: int = 3,
                        max_len: int = 256, seed: int = 42,
                        models: Optional[list] = None,
                        with_sentence_logits: bool = False) -> Tuple[TeacherCache, list]:
    """Fine-tune (or reuse) every teacher and cache its outputs on ``target``."""
    logits, embs_per_teacher, is_enc = [], [], []
    slogits_per_teacher = []
    handles = models if models is not None else []
    for mi, mid in enumerate(teacher_ids):
        if models is not None:
            model, tok = handles[mi]
        else:
            LOGGER.info("fine-tuning teacher %s", mid)
            model, tok = finetune(mid, train, n_labels, device, multilabel,
                                  epochs=epochs, max_len=max_len, seed=seed)
            handles.append((model, tok))
        logits.append(predict_logits(model, tok, [e.text for e in target], device,
                                     max_len=max_len))
        embs_per_teacher.append(
            [sentence_embeddings(model, tok, e.sentences, device) for e in target])
        if with_sentence_logits:
            from .salience import sentence_logits as _sl
            slogits_per_teacher.append(
                [_sl(model, tok, e.sentences, device) for e in target])
        is_enc.append(1.0)
    L = np.stack(logits, axis=1)                       # (n, M, C)
    per_example = [np.stack([embs_per_teacher[m][i] for m in range(len(teacher_ids))])
                   for i in range(len(target))]        # (M, N_i, d)
    sl = None
    if with_sentence_logits:
        sl = [np.stack([slogits_per_teacher[m][i] for m in range(len(teacher_ids))])
              for i in range(len(target))]        # (M, N_i, C)
    cache = TeacherCache(L, per_example, list(teacher_ids), np.array(is_enc), sl)
    return cache, handles
