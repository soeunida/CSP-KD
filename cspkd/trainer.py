"""Student training: the four arms the reproduction compares.

    baseline  hard label only,           full inputs
    kd        hard + alpha*KD,           full inputs
    prune     hard label only,           pruned inputs
    csp_kd    hard + alpha*KD + gamma*PD, pruned inputs   (the paper's method)

Arms share the same teacher cache, the same pruning decisions, the same seed and
the same schedule, so the only thing that varies is the objective and which
input the student sees.

Evaluation follows deployment, not convenience: arms trained on pruned inputs are
also *evaluated* on pruned inputs. Scoring a pruned-input model on full inputs
would report an accuracy the deployed system never achieves while still claiming
its speedup.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .data import Example
from .losses import AdaptiveWeights, LossConfig, total_loss
from .utils import LOGGER

ARMS = ("baseline", "kd", "prune", "csp_kd")


class ArmDataset(Dataset):
    """Carries both views of each example plus its cached teacher supervision."""

    def __init__(self, texts_full: Sequence[str], texts_pruned: Sequence[str],
                 labels: Sequence, teacher_probs: Optional[np.ndarray],
                 entropy: Optional[np.ndarray]):
        self.tf, self.tp = list(texts_full), list(texts_pruned)
        self.y = list(labels)
        self.q = teacher_probs
        self.h = entropy

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int) -> dict:
        item = {"idx": i, "text_full": self.tf[i], "text_pruned": self.tp[i],
                "label": self.y[i]}
        return item


def make_collate(tok, max_len: int, multilabel: bool):
    def f(batch):
        idx = torch.tensor([b["idx"] for b in batch])
        y = torch.tensor([b["label"] for b in batch])
        y = y.float() if multilabel else y.long()
        enc_f = tok([b["text_full"] for b in batch], padding=True, truncation=True,
                    max_length=max_len, return_tensors="pt")
        enc_p = tok([b["text_pruned"] for b in batch], padding=True, truncation=True,
                    max_length=max_len, return_tensors="pt")
        return {"idx": idx, "labels": y, "full": enc_f, "pruned": enc_p}
    return f


@dataclass
class TrainSpec:
    arm: str
    epochs: int = 3
    lr: float = 3e-5
    bs: int = 16
    max_len: int = 256
    seed: int = 42
    warmup_frac: float = 0.1
    stage1_frac: float = 0.5   # fraction of epochs spent on full inputs (csp_kd)


def _logits(model, enc, device):
    return model(**{k: v.to(device) for k, v in enc.items()}).logits


@torch.no_grad()
def evaluate(model, tok, texts: Sequence[str], labels: Sequence, device: str,
             multilabel: bool, max_len: int = 256, bs: int = 32) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score
    model.eval()
    preds, probs = [], []
    for i in range(0, len(texts), bs):
        enc = tok(list(texts[i:i + bs]), padding=True, truncation=True,
                  max_length=max_len, return_tensors="pt").to(device)
        z = model(**enc).logits.float()
        if multilabel:
            p = torch.sigmoid(z)
            preds.append((p > 0.5).int().cpu().numpy())
        else:
            p = F.softmax(z, -1)
            preds.append(z.argmax(-1).cpu().numpy())
        probs.append(p.cpu().numpy())
    P = np.concatenate(preds); Y = np.asarray(labels)
    avg = "samples" if multilabel else "macro"
    return {
        "accuracy": float(accuracy_score(Y, P)),
        "macro_f1": float(f1_score(Y, P, average=avg, zero_division=0)),
        "probs": np.concatenate(probs),
    }


@torch.no_grad()
def prune_drift(model, tok, texts_full, texts_pruned, device, multilabel,
                max_len: int = 256, bs: int = 32) -> float:
    """PruneDiff measured at evaluation time: divergence full -> pruned."""
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(texts_full), bs):
        ef = tok(list(texts_full[i:i + bs]), padding=True, truncation=True,
                 max_length=max_len, return_tensors="pt").to(device)
        ep = tok(list(texts_pruned[i:i + bs]), padding=True, truncation=True,
                 max_length=max_len, return_tensors="pt").to(device)
        zf, zp = model(**ef).logits.float(), model(**ep).logits.float()
        if multilabel:
            qf = torch.sigmoid(zf).clamp(1e-8, 1 - 1e-8)
            qp = torch.sigmoid(zp).clamp(1e-8, 1 - 1e-8)
            d = (qp * (qp / qf).log() + (1 - qp) * ((1 - qp) / (1 - qf)).log()).mean(-1)
        else:
            lf, lp = F.log_softmax(zf, -1), F.log_softmax(zp, -1)
            d = (lp.exp() * (lp - lf)).sum(-1)
        tot += float(d.sum()); n += d.numel()
    return tot / max(n, 1)


def train_arm(student_id: str, spec: TrainSpec, train: List[Example],
              texts_pruned_train: List[str], teacher_probs: Optional[np.ndarray],
              teacher_entropy: Optional[np.ndarray], n_labels: int,
              device: str, multilabel: bool, loss_cfg: LossConfig):
    """Train one arm and return (model, tokenizer, history)."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(spec.seed)
    np.random.seed(spec.seed)
    tok = AutoTokenizer.from_pretrained(student_id)
    model = AutoModelForSequenceClassification.from_pretrained(
        student_id, num_labels=n_labels,
        problem_type="multi_label_classification" if multilabel else None,
    ).to(device)

    use_kd = spec.arm in ("kd", "csp_kd")
    use_prune = spec.arm in ("prune", "csp_kd")
    use_pd = spec.arm == "csp_kd"

    ds = ArmDataset([e.text for e in train], texts_pruned_train,
                    [e.label for e in train], teacher_probs, teacher_entropy)
    dl = DataLoader(ds, batch_size=spec.bs, shuffle=True,
                    collate_fn=make_collate(tok, spec.max_len, multilabel))

    opt = torch.optim.AdamW(model.parameters(), lr=spec.lr)
    total_steps = max(1, spec.epochs * len(dl))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=spec.lr, total_steps=total_steps,
        pct_start=spec.warmup_frac, anneal_strategy="linear")

    aw = AdaptiveWeights(loss_cfg)
    tq = torch.from_numpy(teacher_probs).float() if teacher_probs is not None else None
    th = torch.from_numpy(teacher_entropy).float() if teacher_entropy is not None else None
    hist: List[dict] = []
    stage1_epochs = int(round(spec.stage1_frac * spec.epochs)) if use_pd else 0

    for ep in range(spec.epochs):
        # Stage 1 trains on full inputs; Stage 2 activates pruning (paper Sec. 3.1)
        in_stage2 = (not use_pd) or (ep >= stage1_epochs)
        model.train()
        agg = {"loss": 0.0, "hard": 0.0, "kd": 0.0, "pd": 0.0, "n": 0}
        for batch in dl:
            i = batch["idx"]
            feed_pruned = use_prune and in_stage2
            z_in = _logits(model, batch["pruned" if feed_pruned else "full"], device)
            probs = tq[i].to(device) if (use_kd and tq is not None) else None
            anchor = probs if (use_pd and in_stage2) else None
            men = float(th[i].mean()) if th is not None else 0.0

            out = total_loss(z_in, None, batch["labels"].to(device), probs,
                             loss_cfg, aw, men, anchor_probs=anchor)
            opt.zero_grad(set_to_none=True)
            out.total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            agg["loss"] += float(out.total.detach()); agg["hard"] += out.hard
            agg["kd"] += out.kd; agg["pd"] += out.prunediff; agg["n"] += 1
        n = max(agg["n"], 1)
        hist.append({"epoch": ep + 1, "stage": 2 if in_stage2 else 1,
                     "loss": agg["loss"] / n, "hard": agg["hard"] / n,
                     "kd": agg["kd"] / n, "prunediff": agg["pd"] / n})
        LOGGER.info("  [%s] ep %d/%d stage%d loss=%.4f hard=%.4f kd=%.4f pd=%.4f",
                    spec.arm, ep + 1, spec.epochs, hist[-1]["stage"],
                    hist[-1]["loss"], hist[-1]["hard"], hist[-1]["kd"],
                    hist[-1]["prunediff"])
    return model, tok, hist
