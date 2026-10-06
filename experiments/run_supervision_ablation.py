"""E2 — Does entropy-weighted teacher fusion beat the obvious alternatives?

The draft's supervision claim (Sec. 4.2) is entangled with pruning everywhere it
is evaluated. It should not be: fusion is a claim about *soft targets*, testable
with pruning switched off entirely. That separation matters here because the
prunability audit showed pruning barely fires on most of these datasets, so a
"KD+Prune" gain measured on AG News is almost purely a KD gain.

Arms (all identical except how teacher probabilities are combined):
  hard        no KD at all — the floor
  single_*    one teacher, chosen by validation accuracy (best / worst)
  uniform     plain average of teacher probabilities
  entropy     the paper's inverse-entropy weights
  oracle      per-example weight on whichever teacher is correct — NOT deployable

`oracle` is the point of the design. It upper-bounds what *any* reweighting of
this teacher set can buy. If entropy, uniform and oracle land within noise of
each other, the weighting scheme cannot be the source of a gain, and no better
weighting scheme would help either.

Teachers are fine-tuned once per (dataset, seed) and their logits cached, so
every arm sees identical supervision and the only difference is the objective.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cspkd.data import load_dataset_split  # noqa: E402
from cspkd.teachers import TextDS, collate, finetune, predict_logits  # noqa: E402
from cspkd.utils import LOGGER, save_json, set_seed, setup_logging  # noqa: E402

ARMS = ["hard", "single_best", "single_worst", "uniform", "entropy", "oracle"]


# --------------------------------------------------------------------------
# Teacher logit cache (fine-tuning M teachers is the expensive part)
# --------------------------------------------------------------------------
def teacher_logits(dataset, seed, teacher_ids, train, test, meta, device,
                   epochs, max_len, cache_dir: Path, teacher_train=None, tsize="paper"):
    """Teacher logits on (train, test). `teacher_train` may be a larger set.

    The capacity story of distillation needs the teacher to know something the
    student cannot learn from its own labels. With both fitted to the same 1.5k
    examples that is false by construction, which is the leading explanation for
    the flat fusion result — so the teacher's data budget is a first-class knob
    here, not a detail.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = f"{dataset}_s{seed}_{'-'.join(t.split('/')[-1] for t in teacher_ids)}_e{epochs}_t{tsize}.npz"
    path = cache_dir / key
    if path.exists():
        z = np.load(path)
        LOGGER.info("teacher cache hit: %s", path.name)
        return z["train"], z["test"]

    tr, te = [], []
    for mid in teacher_ids:
        LOGGER.info("fine-tuning teacher %s", mid)
        model, tok = finetune(mid, teacher_train or train, meta["n_labels"], device,
                              multilabel=meta["multilabel"], epochs=epochs,
                              max_len=max_len, seed=seed)
        tr.append(predict_logits(model, tok, [e.text for e in train], device, max_len=max_len))
        te.append(predict_logits(model, tok, [e.text for e in test], device, max_len=max_len))
        del model
        torch.cuda.empty_cache()
    tr = np.stack(tr, 1)  # (n, M, C)
    te = np.stack(te, 1)
    np.savez_compressed(path, train=tr, test=te)
    return tr, te


# --------------------------------------------------------------------------
# Fusion
# --------------------------------------------------------------------------
def fuse(logits: np.ndarray, arm: str, tau: float, labels=None, keep: int | None = None,
         eps: float = 1e-8) -> np.ndarray:
    """(n, M, C) logits -> (n, C) target probabilities at temperature `tau`."""
    p = torch.softmax(torch.from_numpy(logits).float() / tau, dim=-1)  # (n,M,C)

    if arm.startswith("single"):
        return p[:, keep, :].numpy()
    if arm == "uniform":
        return p.mean(1).numpy()
    if arm == "entropy":
        # w_m = (1/(H_m+eps)) / sum_j (1/(H_j+eps))   -- paper Eq. (2)
        H = -(p * p.clamp_min(1e-12).log()).sum(-1)  # (n,M)
        inv = 1.0 / (H + eps)
        w = inv / inv.sum(1, keepdim=True)
        return (w.unsqueeze(-1) * p).sum(1).numpy()
    if arm == "oracle":
        # Per example, put all weight on teachers that predict the gold label;
        # if none is correct, fall back to a uniform average.
        y = torch.from_numpy(np.asarray(labels)).long()
        correct = (p.argmax(-1) == y.unsqueeze(1)).float()  # (n,M)
        w = correct / correct.sum(1, keepdim=True).clamp_min(1e-6)
        none_right = correct.sum(1) == 0
        w[none_right] = 1.0 / p.shape[1]
        return (w.unsqueeze(-1) * p).sum(1).numpy()
    raise ValueError(arm)


def teacher_disagreement(logits: np.ndarray, tau: float = 1.0) -> float:
    """Mean pairwise KL across teachers — the draft's TD, Eq. (5)."""
    p = torch.softmax(torch.from_numpy(logits).float() / tau, dim=-1)
    n, M, _ = p.shape
    if M < 2:
        return 0.0
    tot, cnt = 0.0, 0
    lp = p.clamp_min(1e-12).log()
    for i in range(M):
        for j in range(i + 1, M):
            tot += float((p[:, i] * (lp[:, i] - lp[:, j])).sum(-1).mean())
            cnt += 1
    return tot / cnt


# --------------------------------------------------------------------------
# Student training (self-contained: independent of the core trainer refactor)
# --------------------------------------------------------------------------
def train_student(student_id, train, test, meta, target_probs, device, args):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from sklearn.metrics import accuracy_score, f1_score

    set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(student_id)
    model = AutoModelForSequenceClassification.from_pretrained(
        student_id, num_labels=meta["n_labels"]).to(device)

    ds = TextDS([e.text for e in train], list(range(len(train))), tok, args.max_len)
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, collate_fn=collate(tok))
    y_train = torch.tensor([e.label for e in train]).long()
    tgt = None if target_probs is None else torch.from_numpy(target_probs).float()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.LinearLR(
        opt, 1.0, 0.1, total_iters=max(1, args.epochs * len(dl)))
    tau = args.tau

    model.train()
    for ep in range(args.epochs):
        tot = 0.0
        for batch in dl:
            idx = batch.pop("labels").long()
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            loss = F.cross_entropy(logits, y_train[idx].to(device))
            if tgt is not None:
                # tau^2 * KL(p_ens^tau || p_s^tau)   -- paper Eq. (11)
                logq = F.log_softmax(logits / tau, dim=-1)
                loss = loss + args.alpha * (tau ** 2) * F.kl_div(
                    logq, tgt[idx].to(device), reduction="batchmean")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += float(loss.detach())
        LOGGER.info("  epoch %d/%d loss=%.4f", ep + 1, args.epochs, tot / max(1, len(dl)))

    model.eval()
    lg = predict_logits(model, tok, [e.text for e in test], device, max_len=args.max_len)
    y = np.asarray([e.label for e in test])
    pred = lg.argmax(-1)
    del model
    torch.cuda.empty_cache()
    return dict(accuracy=float(accuracy_score(y, pred) * 100),
                macro_f1=float(f1_score(y, pred, average="macro", zero_division=0) * 100))



# --- run identity -----------------------------------------------------------
# Args that change what is computed. `out_dir` is where the answer goes, not
# part of the question, so it is excluded.
IDENTITY_ARGS = ("dataset", "teachers", "student", "arms", "seed", "tau", "alpha",
                 "epochs", "teacher_epochs", "lr", "bs", "max_len",
                 "teacher_train_size", "teacher_cap")


def config_tag(args, n=8):
    """Short stable hash of the run-defining arguments."""
    import hashlib
    payload = json.dumps({k: getattr(args, k, None) for k in IDENTITY_ARGS},
                         sort_keys=True, default=str)
    return hashlib.sha1(payload.encode()).hexdigest()[:n]


def legacy_matches(path, args):
    """True if `path` holds a finished result produced by THIS configuration.

    Pre-hash result files do not record every argument, so only the fields they
    do record are compared; a mismatch on any of them means the file belongs to
    a different run and must not be treated as this one's output.
    """
    try:
        if not (path.exists() and path.stat().st_size > 0):
            return False
        d = json.loads(path.read_text())
    except Exception:
        return False
    checks = {"dataset": args.dataset, "student": args.student, "seed": args.seed,
              "tau": args.tau, "alpha": args.alpha, "epochs": args.epochs}
    for k, v in checks.items():
        if k in d and d[k] != v:
            return False
    want = [t.strip() for t in args.teachers.split(",") if t.strip()]
    if "teachers" in d and list(d["teachers"]) != want:
        return False
    return True


def build_parser():
    """Single source of truth for the CLI, so migrate_result_names.py
    recovers the same defaults instead of re-deriving them."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--teachers", default="bert-base-uncased,distilbert-base-uncased,roberta-base")
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--teacher-epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--teacher-train-size", default="paper", choices=["paper", "full"],
                    help="data the TEACHERS see; the student always sees the paper subset")
    ap.add_argument("--teacher-cap", type=int, default=20000)
    ap.add_argument("--out-dir", default="results/parallel/e2_supervision")
    return ap


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    teacher_ids = [t.strip() for t in args.teachers.split(",") if t.strip()]
    base = (f"{args.dataset}__{'-'.join(t.split('/')[-1] for t in teacher_ids)}"
            f"__{args.student.split('/')[-1]}__t{args.teacher_train_size}__s{args.seed}")
    # The output name has to separate every knob the run is conditioned on. It
    # used to carry only dataset/teachers/student/teacher-train-size/seed, so the
    # tau sweep collapsed onto one filename: whichever variant finished first
    # wrote it and the rest hit the skip guard below and exited rc=0. 14 tau jobs
    # were queued and 3 survived, and those 3 sit under a name that reads as the
    # default. Hashing the run-defining args keeps names short and, unlike an
    # explicit list, cannot silently miss a knob added later.
    stem = f"{base}__{config_tag(args)}"
    out = root / args.out_dir / f"{stem}.json"
    if out.exists() and out.stat().st_size > 0:
        print(f"SKIP (done) {out.name}")
        return 0
    # Backward compatibility: a result written under the pre-hash name counts as
    # done only if its stored config actually matches this job. That keeps the
    # 164 valid default-tau results from being recomputed, without letting a
    # differently-configured legacy file masquerade as this one.
    legacy = root / args.out_dir / f"{base}.json"
    if legacy_matches(legacy, args):
        print(f"SKIP (done, legacy name) {legacy.name}")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    setup_logging(logfile=out.with_suffix(".log"))
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    train, test, meta = load_dataset_split(args.dataset, seed=args.seed)
    if meta["multilabel"]:
        print("multilabel not supported by this ablation; skipping")
        return 0

    teacher_train = None
    if args.teacher_train_size == "full":
        from cspkd.data import SPECS
        spec = SPECS[args.dataset]
        saved = spec["n_train"]
        spec["n_train"] = args.teacher_cap
        try:
            teacher_train, _, _ = load_dataset_split(args.dataset, seed=args.seed)
        finally:
            spec["n_train"] = saved
        LOGGER.info("teachers see %d examples; student sees %d",
                    len(teacher_train), len(train))

    tr_logits, te_logits = teacher_logits(
        args.dataset, args.seed, teacher_ids, train, test, meta, device,
        args.teacher_epochs, args.max_len, root / "cache/teacher_logits",
        teacher_train=teacher_train, tsize=args.teacher_train_size)

    # Individual teacher accuracy, used to pick single_best / single_worst.
    y_test = np.asarray([e.label for e in test])
    t_acc = [float((te_logits[:, m].argmax(-1) == y_test).mean() * 100)
             for m in range(len(teacher_ids))]
    best, worst = int(np.argmax(t_acc)), int(np.argmin(t_acc))
    y_train = [e.label for e in train]

    rows = {}
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        LOGGER.info("=== arm %s ===", arm)
        if arm == "hard":
            probs = None
        else:
            keep = best if arm == "single_best" else worst if arm == "single_worst" else None
            probs = fuse(tr_logits, arm, args.tau, labels=y_train, keep=keep)
        rows[arm] = train_student(args.student, train, test, meta, probs, device, args)
        LOGGER.info("  %s: acc=%.2f f1=%.2f", arm, rows[arm]["accuracy"], rows[arm]["macro_f1"])

    result = dict(
        dataset=args.dataset, teachers=teacher_ids, student=args.student,
        seed=args.seed, tau=args.tau, alpha=args.alpha, epochs=args.epochs,
        teacher_train_size=args.teacher_train_size,
        n_teacher_train=len(teacher_train) if teacher_train else len(train),
        n_train=len(train), n_test=len(test),
        teacher_accuracy=dict(zip(teacher_ids, t_acc)),
        best_teacher=teacher_ids[best], worst_teacher=teacher_ids[worst],
        teacher_disagreement=teacher_disagreement(te_logits),
        arms=rows,
        runtime_s=round(time.time() - t0, 1),
    )
    save_json(result, out)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
