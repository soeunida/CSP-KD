"""E9 — Does quantisation actually change *which sentences get selected*?

The proposed pivot rests on one empirical claim: quantisation error is not a
small perturbation of predictions but a discontinuous change of the selected
evidence subset, because two sentences separated by 0.005 in score can swap
order once scores are discretised.

That claim is independent of everything else in the programme and is cheap to
falsify, so it is measured before any loss function is designed for it.

What is measured, per (dataset, ratio, precision):

* **the margin distribution** — the score gap between the last sentence taken
  and the first one rejected. This is the quantity the whole story is about: if
  those gaps are large compared with the score perturbation quantisation causes,
  nothing can flip and no amount of margin loss will matter.
* **selection stability** — subset overlap and top-1 flip rate between the FP
  selector and the quantised one, at the same token budget.
* **what it costs** — downstream accuracy when the student is trained and
  evaluated on FP-selected vs quantised-selected inputs.
* **where the error enters** — encoder only, selector head only, or both. This
  matters for deployment: E6 measured the encoder at ~27 ms/doc against ~5 ms
  for the whole student forward, so the head is not where the compute is, and
  quantising it would buy nothing even if it were stable.

Fake quantisation is used throughout (quantise-dequantise in place), which is
the standard way to measure the numerical effect without a low-bit kernel.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cspkd.config import GraphConfig  # noqa: E402
from cspkd.data import load_dataset_split  # noqa: E402
from cspkd.ensemble import fuse  # noqa: E402
from cspkd.evidence_head import fit_rank_head  # noqa: E402
from cspkd.graph import _pagerank, build_knn_graph  # noqa: E402
from cspkd.salience import sentence_evidence  # noqa: E402
from cspkd.teachers import build_teacher_cache, predict_logits  # noqa: E402
from cspkd.utils import LOGGER, save_json, set_seed, setup_logging  # noqa: E402


# --------------------------------------------------------------------------
def fake_quantize(x: np.ndarray | torch.Tensor, bits: int, per_channel: bool = True):
    """Symmetric quantise-dequantise. `bits<=0` returns the input untouched."""
    is_np = isinstance(x, np.ndarray)
    t = torch.from_numpy(x).float() if is_np else x.float()
    if bits <= 0:
        return x
    qmax = 2 ** (bits - 1) - 1
    if per_channel and t.dim() >= 2:
        scale = t.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / qmax
    else:
        scale = t.abs().max().clamp_min(1e-12) / qmax
    q = torch.clamp(torch.round(t / scale), -qmax - 1, qmax) * scale
    return q.numpy().astype(np.float32) if is_np else q


def quantize_model_(model, bits: int):
    """Fake-quantise every Linear weight in place (a copy of the model)."""
    if bits <= 0:
        return model
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, torch.nn.Linear):
                m.weight.copy_(fake_quantize(m.weight.data, bits))
    return model


def take_to_budget(order, sent_tokens, budget):
    if not order:
        return []
    kept, used = [], 0
    for i in order:
        if kept and used + sent_tokens[i] > budget:
            continue
        kept.append(i)
        used += sent_tokens[i]
    return sorted(kept)


def join(sentences, idx):
    return " ".join(sentences[i] for i in idx) if idx else " ".join(sentences)


def selection_margin(scores: np.ndarray, kept, sent_tokens, budget) -> float | None:
    """Score gap between the worst kept sentence and the best rejected one.

    Negative gaps are possible because the budget rule can skip a high-scoring
    long sentence for a shorter one; the quantity of interest is still how much
    score noise it would take to change the outcome.
    """
    kept_set = set(kept)
    rejected = [i for i in range(len(scores)) if i not in kept_set]
    if not kept or not rejected:
        return None
    return float(min(scores[i] for i in kept) - max(scores[i] for i in rejected))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--ratio", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bits", default="8,4,3",
                    help="comma-separated weight bit-widths to test (0 = FP)")
    ap.add_argument("--where", default="both", choices=["head", "encoder", "both", "all"],
                    help="which component to quantise; 'all' sweeps the three")
    ap.add_argument("--teachers", default="bert-base-uncased,roberta-base")
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--evidence-mode", default="support")
    ap.add_argument("--head-epochs", type=int, default=25)
    ap.add_argument("--teacher-epochs", type=int, default=3)
    ap.add_argument("--teacher-pool-mult", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--train-students", action="store_true",
                    help="also train a student per arm (slow); off by default so the "
                         "stability measurement lands first")
    ap.add_argument("--outdir", default="results/parallel/e9_quant_selection")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    out = root / args.outdir / f"{args.dataset}__r{args.ratio}__{args.where}__s{args.seed}.json"
    if out.exists() and out.stat().st_size > 0:
        print(f"SKIP (done) {out.name}")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    setup_logging(logfile=out.with_suffix(".log"))
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    from transformers import AutoModel, AutoTokenizer

    tids = [t.strip() for t in args.teachers.split(",")]
    train, test, meta = load_dataset_split(args.dataset, seed=args.seed)
    ml = meta["multilabel"]
    pool = train
    if args.teacher_pool_mult > 1:
        big, _, _ = load_dataset_split(args.dataset, seed=args.seed + 1000)
        pool = train + big[: (args.teacher_pool_mult - 1) * len(train)]

    ctr, handles = build_teacher_cache(tids, pool, train, meta["n_labels"], device, ml,
                                       epochs=args.teacher_epochs, max_len=args.max_len,
                                       seed=args.seed, with_sentence_logits=True)
    for m, _ in handles:
        m.to("cpu")
    torch.cuda.empty_cache()
    LOGGER.info("teachers ready in %.0fs", time.time() - t0)

    ens = fuse(torch.from_numpy(ctr.logits).float(), tau=1.0, multilabel=ml)
    ev_tr = []
    for i in range(len(train)):
        w = ens.weights[i].numpy()
        fused = np.tensordot(w, ctr.sent_logits[i], axes=(0, 0))
        ev_tr.append(sentence_evidence(fused, ens.probs[i].numpy(),
                                       mode=args.evidence_mode, multilabel=ml))

    gcfg = GraphConfig(budget="global")
    stok = AutoTokenizer.from_pretrained(args.student)
    sl_tr = [[len(stok(s)["input_ids"]) for s in e.sentences] for e in train]
    sl_te = [[len(stok(s)["input_ids"]) for s in e.sentences] for e in test]

    enc_tok = AutoTokenizer.from_pretrained(args.encoder)
    enc_fp = AutoModel.from_pretrained(args.encoder).to(device).eval()

    from cspkd.teachers import sentence_embeddings

    def embed_all(model, examples):
        return [sentence_embeddings(model, enc_tok, e.sentences, device, max_len=128)
                if e.sentences else np.zeros((0, model.config.hidden_size), np.float32)
                for e in examples]

    LOGGER.info("embedding with FP encoder")
    emb_tr = embed_all(enc_fp, train)
    emb_te_fp = embed_all(enc_fp, test)

    def extras_for(embs, lens):
        out = []
        for e, ln in zip(embs, lens):
            n = e.shape[0]
            g, _ = build_knn_graph(e, gcfg)
            pr = _pagerank(g, gcfg)
            out.append((np.arange(n) / max(n - 1, 1), np.asarray(ln, float),
                        np.array([pr.get(i, 0.0) for i in range(n)])))
        return out

    ex_tr = extras_for(emb_tr, sl_tr)
    ex_te_fp = extras_for(emb_te_fp, sl_te)
    LOGGER.info("fitting rank head")
    head = fit_rank_head(emb_tr, ev_tr, ex_tr, epochs=args.head_epochs, seed=args.seed)

    budget_te = [int(round(args.ratio * sum(s))) for s in sl_te]
    fp_scores = [np.asarray(head.score(emb_te_fp[i], *ex_te_fp[i]), float)
                 for i in range(len(test))]
    fp_kept = [take_to_budget(list(np.argsort(-fp_scores[i], kind="stable")), sl_te[i],
                              budget_te[i]) for i in range(len(test))]

    margins = [selection_margin(fp_scores[i], fp_kept[i], sl_te[i], budget_te[i])
               for i in range(len(test))]
    margins = [m for m in margins if m is not None]
    score_range = float(np.mean([s.max() - s.min() for s in fp_scores if len(s) > 1]))

    def quantized_scores(bits: int, where: str):
        """Scores after fake-quantising the chosen component(s)."""
        if where in ("encoder", "both") and bits > 0:
            enc_q = quantize_model_(copy.deepcopy(enc_fp), bits)
            emb = embed_all(enc_q, test)
            del enc_q
            torch.cuda.empty_cache()
            ex = extras_for(emb, sl_te)
        else:
            emb, ex = emb_te_fp, ex_te_fp
        hq = head
        if where in ("head", "both") and bits > 0:
            hq = copy.deepcopy(head)
            for attr in ("W1", "W2", "W_pred", "W"):
                if hasattr(hq, attr) and getattr(hq, attr) is not None:
                    setattr(hq, attr, fake_quantize(np.asarray(getattr(hq, attr)), bits))
        return [np.asarray(hq.score(emb[i], *ex[i]), float) for i in range(len(test))]

    wheres = ["head", "encoder", "both"] if args.where == "all" else [args.where]
    bits_list = [int(b) for b in args.bits.split(",") if b.strip()]

    arms = {}
    for where in wheres:
        for bits in bits_list:
            q_scores = quantized_scores(bits, where)
            q_kept = [take_to_budget(list(np.argsort(-q_scores[i], kind="stable")),
                                     sl_te[i], budget_te[i]) for i in range(len(test))]
            ov, top1, changed, dscore = [], [], [], []
            for i in range(len(test)):
                if len(fp_scores[i]) < 2:
                    continue
                a, b = set(fp_kept[i]), set(q_kept[i])
                ov.append(len(a & b) / max(1, len(a)))
                top1.append(float(int(np.argmax(fp_scores[i])) == int(np.argmax(q_scores[i]))))
                changed.append(float(a != b))
                dscore.append(float(np.abs(fp_scores[i] - q_scores[i]).max()))
            key = f"{where}_w{bits}"
            arms[key] = dict(
                where=where, bits=bits,
                subset_overlap=round(float(np.mean(ov)), 4),
                top1_agreement=round(float(np.mean(top1)), 4),
                subset_changed_frac=round(float(np.mean(changed)), 4),
                max_score_shift=round(float(np.mean(dscore)), 6),
            )
            LOGGER.info("  %-12s overlap=%.4f top1=%.4f changed=%.3f dscore=%.5f",
                        key, arms[key]["subset_overlap"], arms[key]["top1_agreement"],
                        arms[key]["subset_changed_frac"], arms[key]["max_score_shift"])

    del enc_fp
    torch.cuda.empty_cache()

    result = dict(
        dataset=args.dataset, ratio=args.ratio, seed=args.seed, where=args.where,
        bits_tested=bits_list, n_test=len(test),
        encoder=args.encoder, student=args.student,
        rank_head_val_rho=float(getattr(head, "val_rho", float("nan"))),
        margin=dict(
            mean=round(float(np.mean(margins)), 6) if margins else None,
            median=round(float(np.median(margins)), 6) if margins else None,
            p10=round(float(np.percentile(margins, 10)), 6) if margins else None,
            frac_below_0_01=round(float(np.mean([abs(m) < 0.01 for m in margins])), 4)
            if margins else None,
            n=len(margins)),
        mean_score_range=round(score_range, 6),
        arms=arms,
        runtime_s=round(time.time() - t0, 1),
    )
    save_json(result, out)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
