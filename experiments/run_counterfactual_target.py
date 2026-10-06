"""CQEB gate — does a *counterfactual* target select better than the evidence score?

Where this sits
---------------
The parallel session's E7 established that the current evidence score is a weak
proxy for what the teacher actually depends on: rank correlation with
leave-one-sentence-out importance is only rho = 0.263. That is a diagnosis, not
a fix, and it leaves the operative question open — if the target is replaced
with the counterfactual quantity itself, does selection get better?

Contributions 2-4 of the proposed CQEB framing all stand on the answer. If a
counterfactual target selects no better than the score it replaces, then
adversarial quantization boundaries and token-bit co-allocation are being built
on the same weak foundation.

Targets compared, all at the same per-document token budget:

  ``score``      the existing evidence score (sentence read in isolation).
  ``loo``        counterfactual: how far the teacher's gold-class probability
                 falls when the sentence is *deleted from the full document*.
                 This is the quantity E7 measured the score against.
  ``loo_kl``     same intervention, scored by divergence of the whole predictive
                 distribution rather than one class -- deletion can reshape a
                 prediction without moving the gold probability much.
  ``subset``     greedy subset utility (already available): builds the set that
                 best preserves the teacher's full-document prediction.

plus ``lead``, ``csp`` and ``none`` as the standing controls, because those are
what actually bound any claim on these corpora.

Cost note: LOO needs one teacher pass per sentence per document. Requests are
batched across documents, which is what makes it affordable -- scoring one
document at a time leaves the accelerator idle.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cspkd import (                                              # noqa: E402
    GraphConfig, fuse, prune_document, save_json, sentence_evidence,
    set_seed, setup_logging,
)
from cspkd.data import load_dataset_split                        # noqa: E402
from cspkd.graph import _pagerank, build_knn_graph               # noqa: E402
from cspkd.losses import LossConfig                              # noqa: E402
from cspkd.teachers import build_teacher_cache                   # noqa: E402
from cspkd.trainer import TrainSpec, evaluate, train_arm         # noqa: E402

LOGGER = setup_logging()
# A gold-class LOO variant (drop in the *true* class probability when a sentence
# is deleted) was measured first and scored 98.00 against 92.40 for the evidence
# score. That number is invalid: it reads the test label to decide which
# sentences to keep, which is unavailable at serving and leaks the answer into
# the input. It is removed rather than reported with a caveat — an arm that
# cannot exist at deployment does not belong in a selection comparison.
TARGETS = ["none", "csp", "lead", "score", "loo_kl"]


def take_to_budget(order, sent_tokens, budget):
    kept, used = [], 0
    for i in order:
        if kept and used + sent_tokens[i] > budget:
            continue
        kept.append(i); used += sent_tokens[i]
        if used >= budget:
            break
    return sorted(kept) or [order[0]]


@torch.no_grad()
def teacher_probs_for_texts(models, texts: List[str], device, ml, max_len,
                            bs: int = 128) -> torch.Tensor:
    """Entropy-free mean over teachers; batched across all requests."""
    acc = None
    for model, tok in models:
        out = []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], padding=True, truncation=True,
                      max_length=max_len, return_tensors="pt").to(device)
            z = model(**enc).logits.float()
            out.append((torch.sigmoid(z) if ml else F.softmax(z, -1)).cpu())
        p = torch.cat(out, 0)
        acc = p if acc is None else acc + p
    return acc / len(models)


def counterfactual_scores(examples, models, full_probs, labels, device, ml,
                          max_len, mode: str, max_sent: int = 24,
                          bs: int = 128) -> List[np.ndarray]:
    """Leave-one-sentence-out importance, batched across documents.

    ``mode="gold"``  drop in the gold-class probability when the sentence goes.
    ``mode="kl"``    JS divergence of the whole distribution — a deletion can
                     reshape the prediction without moving the gold class much,
                     and selection cares about the shape.
    """
    reqs, span = [], []
    for di, ex in enumerate(examples):
        n = min(ex.n_sentences, max_sent)
        span.append((len(reqs), n))
        for j in range(n):
            reqs.append(" ".join(ex.sentences[k] for k in range(n) if k != j)
                        or ex.sentences[0])
    t0 = time.time()
    P = teacher_probs_for_texts(models, reqs, device, ml, max_len, bs)
    LOGGER.info("  LOO(%s): %d interventions in %.0fs", mode, len(reqs),
                time.time() - t0)

    out = []
    for di, (off, n) in enumerate(span):
        if n == 0:
            out.append(np.zeros(0, np.float32)); continue
        pd = torch.from_numpy(np.asarray(full_probs[di])).float()
        sub = P[off:off + n]
        if mode == "gold" and not ml:
            y = int(labels[di])
            s = (pd[y] - sub[:, y]).numpy()          # drop when deleted
        else:
            q = pd.unsqueeze(0).expand_as(sub)
            m = 0.5 * (sub + q)
            kl = lambda a, b: (a * ((a + 1e-8).log() - (b + 1e-8).log())).sum(-1)
            s = (0.5 * kl(sub, m) + 0.5 * kl(q, m)).numpy()
        s = s.astype(np.float32)
        lo, hi = float(s.min()), float(s.max())
        out.append(np.ones_like(s) if hi - lo < 1e-9 else (s - lo) / (hi - lo))
        # pad back to the document's true sentence count
        if n < examples[di].n_sentences:
            out[-1] = np.concatenate(
                [out[-1], np.zeros(examples[di].n_sentences - n, np.float32)])
    return out


def run_one(tag: str, seed: int, args) -> dict:
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, test, meta = load_dataset_split(tag, seed=seed)
    ml = meta["multilabel"]
    tids = [t.strip() for t in args.teachers.split(",")]
    gcfg = GraphConfig()

    if args.teacher_pool_mult > 1:
        big, _, _ = load_dataset_split(tag, seed=seed + 1000)
        pool = train + big[: (args.teacher_pool_mult - 1) * len(train)]
    else:
        pool = train
    ctr, handles = build_teacher_cache(tids, pool, train, meta["n_labels"], device,
                                       ml, epochs=args.teacher_epochs,
                                       max_len=args.max_len, seed=seed,
                                       with_sentence_logits=True)
    cte, _ = build_teacher_cache(tids, pool, test, meta["n_labels"], device, ml,
                                epochs=args.teacher_epochs, max_len=args.max_len,
                                seed=seed, models=handles,
                                with_sentence_logits=True)
    LOGGER.info("teachers ready")

    def ens_of(cache):
        return fuse(torch.from_numpy(cache.logits).float(), tau=1.0, multilabel=ml)
    ens_tr, ens_te = ens_of(ctr), ens_of(cte)

    def score_of(cache, ens, examples):
        out = []
        for i in range(len(examples)):
            w = ens.weights[i].numpy()
            fused = np.tensordot(w, cache.sent_logits[i], axes=(0, 0))
            out.append(sentence_evidence(fused, ens.probs[i].numpy(), multilabel=ml))
        return out
    sc_tr, sc_te = score_of(ctr, ens_tr, train), score_of(cte, ens_te, test)

    kl_tr = counterfactual_scores(train, handles, ens_tr.probs.numpy(),
                                  [e.label for e in train], device, ml,
                                  args.max_len, "kl", args.max_sent)
    kl_te = counterfactual_scores(test, handles, ens_te.probs.numpy(),
                                  [e.label for e in test], device, ml,
                                  args.max_len, "kl", args.max_sent)
    for m, _ in handles:
        m.to("cpu")
    torch.cuda.empty_cache()

    # how well does the existing score track the counterfactual it claims to proxy?
    from scipy.stats import spearmanr
    rhos = [spearmanr(sc_te[i], kl_te[i]).statistic
            for i in range(len(test)) if len(sc_te[i]) > 2]
    rho = float(np.nanmean([r for r in rhos if np.isfinite(r)]))
    LOGGER.info("score vs LOO rank correlation = %+.3f", rho)

    from transformers import AutoModel, AutoTokenizer
    etok = AutoTokenizer.from_pretrained(args.encoder)
    stok = AutoTokenizer.from_pretrained(args.student)
    enc = AutoModel.from_pretrained(args.encoder).to(device).eval()

    @torch.no_grad()
    def emb_of(examples):
        out = []
        for e in examples:
            b = etok(e.sentences, padding=True, truncation=True, max_length=128,
                     return_tensors="pt").to(device)
            h = enc(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1).clamp_min(1e-6)).float().cpu().numpy())
        return out
    emb_tr, emb_te = emb_of(train), emb_of(test)
    enc.to("cpu"); del enc; torch.cuda.empty_cache()

    sl = lambda exs: [[len(stok(s)["input_ids"]) for s in e.sentences] for e in exs]
    sl_tr, sl_te = sl(train), sl(test)
    csp_tr = [prune_document(emb_tr[i], args.ratio, gcfg).kept_idx
              for i in range(len(train))]
    csp_te = [prune_document(emb_te[i], args.ratio, gcfg).kept_idx
              for i in range(len(test))]
    bud_tr = [sum(sl_tr[i][j] for j in csp_tr[i]) for i in range(len(train))]
    bud_te = [sum(sl_te[i][j] for j in csp_te[i]) for i in range(len(test))]

    def order_by(scores, i):
        return sorted(range(len(scores[i])), key=lambda j: (-scores[i][j], j))
    join = lambda ex, k: " ".join(ex.sentences[j] for j in k)
    tok_full = float(np.mean([len(stok(e.text)["input_ids"]) for e in test]))

    rows: Dict[str, dict] = {}
    for target in [t.strip() for t in args.targets.split(",")]:
        if target == "none":
            tr_txt, te_txt = [e.text for e in train], [e.text for e in test]
        elif target == "csp":
            tr_txt = [join(e, k) for e, k in zip(train, csp_tr)]
            te_txt = [join(e, k) for e, k in zip(test, csp_te)]
        else:
            if target == "lead":
                otr = [list(range(train[i].n_sentences)) for i in range(len(train))]
                ote = [list(range(test[i].n_sentences)) for i in range(len(test))]
            else:
                S_tr = {"score": sc_tr, "loo_kl": kl_tr}[target]
                S_te = {"score": sc_te, "loo_kl": kl_te}[target]
                otr = [order_by(S_tr, i) for i in range(len(train))]
                ote = [order_by(S_te, i) for i in range(len(test))]
            k_tr = [take_to_budget(otr[i], sl_tr[i], bud_tr[i]) for i in range(len(train))]
            k_te = [take_to_budget(ote[i], sl_te[i], bud_te[i]) for i in range(len(test))]
            tr_txt = [join(e, k) for e, k in zip(train, k_tr)]
            te_txt = [join(e, k) for e, k in zip(test, k_te)]

        spec = TrainSpec(arm="csp_kd", epochs=args.epochs, lr=args.lr, bs=args.bs,
                         max_len=args.max_len, seed=seed)
        lcfg = LossConfig(multilabel=ml, prunediff_anchor="teacher_full")
        model, tk, _ = train_arm(args.student, spec, train, tr_txt,
                                 ens_tr.probs.numpy(), ens_tr.entropy.numpy(),
                                 meta["n_labels"], device, ml, lcfg)
        m = evaluate(model, tk, te_txt, [e.label for e in test], device, ml,
                     args.max_len)
        m.pop("probs", None)
        tp = float(np.mean([len(stok(t)["input_ids"]) for t in te_txt]))
        rows[target] = {**m, "tokens_test": tp,
                        "token_retention_pct": 100.0 * tp / max(tok_full, 1e-9)}
        LOGGER.info("  %-8s acc=%.2f f1=%.2f tok_ret=%.1f%%", target,
                    100 * m["accuracy"], 100 * m["macro_f1"],
                    rows[target]["token_retention_pct"])
        model.to("cpu"); del model; torch.cuda.empty_cache()

    return {"dataset": tag, "seed": seed, "ratio": args.ratio,
            "score_vs_loo_rho": rho, "tokens_full": tok_full,
            "teachers": tids, "targets": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratio", type=float, default=0.5)
    ap.add_argument("--targets", default=",".join(TARGETS))
    ap.add_argument("--teachers", default="bert-base-uncased,roberta-base")
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--max-sent", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--teacher-epochs", type=int, default=3)
    ap.add_argument("--teacher-pool-mult", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--outdir", default="results/cqeb")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, args.outdir,
                       f"{args.dataset}__r{args.ratio}__s{args.seed}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_json({"config": vars(args), **run_one(args.dataset, args.seed, args)}, out)
    print(f"# wrote {out}")


if __name__ == "__main__":
    main()
