"""Why is the distilled set selector worse than not pruning at all?

Measured symptom (Amazon, 2 seeds): the oracle keeps 1.9 sentences per document
and scores 93.3; the head trained to imitate it keeps 2.75 and scores 86.9 —
worse than reading the whole document (91.2). It uses *more* text and does
*worse*, so the failure is not "it dropped something important".

Three hypotheses, two of which this script tests directly without retraining
anything beyond what the pipeline already builds.

**H1 — it never learned to stop.** The oracle halts when no remaining sentence
improves teacher agreement. The training signal contains only the sentences it
*chose*; "stop here" is never an example. So the head fills the token budget,
adding sentences the oracle deliberately refused. Test: cap the head at the
oracle's own sentence count per document (`ncap`). If H1 dominates, accuracy
jumps without changing the head at all.

**H2 — compounding error (exposure bias).** Step-wise agreement with the oracle
is only 0.26-0.45, and the head is trained on states the *oracle* produced but
runs on states *it* produced. One wrong early pick lands it somewhere training
never visited. Test: force the first k picks to the oracle's, let the head
continue (`tf1`, `tf2`). If H2 dominates, accuracy recovers as k grows.

**H3 — the information is not in the embeddings.** The oracle sees the teacher
actually read the candidate text; the head sees a pooled lightweight embedding.
If neither ncap nor teacher forcing recovers the gap, H3 is what is left, and
this direction closes.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cspkd import (                                              # noqa: E402
    GraphConfig, fuse, prune_document, save_json, set_seed, setup_logging,
)
from cspkd.data import load_dataset_split                        # noqa: E402
from cspkd.graph import _pagerank, build_knn_graph               # noqa: E402
from cspkd.losses import LossConfig                              # noqa: E402
from cspkd.setsel import (                                       # noqa: E402
    fit_marginal_head, fit_marginal_head_stop, greedy_select_stop,
)
from cspkd.setsel_batch import greedy_oracle_batched             # noqa: E402
from cspkd.teachers import build_teacher_cache                   # noqa: E402
from cspkd.trainer import TrainSpec, evaluate, train_arm         # noqa: E402
from experiments.run_set_selection import SubsetScorer           # noqa: E402

LOGGER = setup_logging()


def greedy_variant(head, emb, tokens, budget, pos, length, cen,
                   max_sentences: Optional[int] = None,
                   prefix: Sequence[int] = ()) -> List[int]:
    """Greedy selection with an optional sentence cap and a forced prefix.

    ``max_sentences`` stops after that many picks regardless of remaining budget
    (the H1 probe). ``prefix`` seeds the state with the oracle's first picks
    before the head takes over (the H2 probe).
    """
    n = emb.shape[0]
    chosen, used = [], 0
    for i in prefix:
        if i < n and (not chosen or used + tokens[i] <= budget):
            chosen.append(int(i)); used += tokens[i]
    avail = [i for i in range(n) if i not in set(chosen)]
    while avail:
        if max_sentences is not None and len(chosen) >= max_sentences:
            break
        cands = [i for i in avail if not chosen or used + tokens[i] <= budget]
        if not cands:
            break
        s = head.score(emb, cands, chosen, pos, length, cen,
                       max(0.0, 1.0 - used / max(budget, 1)))
        pick = cands[int(np.argmax(s))]
        chosen.append(pick); used += tokens[pick]; avail.remove(pick)
        if used >= budget:
            break
    return sorted(chosen) or [0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="amazon")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratio", type=float, default=0.5)
    ap.add_argument("--teachers", default="bert-base-uncased,roberta-base")
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--max-sent", type=int, default=20)
    ap.add_argument("--head-epochs", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--teacher-epochs", type=int, default=3)
    ap.add_argument("--teacher-pool-mult", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--outdir", default="results/diag")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, test, meta = load_dataset_split(args.dataset, seed=args.seed)
    ml = meta["multilabel"]
    tids = [t.strip() for t in args.teachers.split(",")]
    gcfg = GraphConfig()

    if args.teacher_pool_mult > 1:
        big, _, _ = load_dataset_split(args.dataset, seed=args.seed + 1000)
        pool = train + big[: (args.teacher_pool_mult - 1) * len(train)]
    else:
        pool = train
    ctr, handles = build_teacher_cache(tids, pool, train, meta["n_labels"], device,
                                       ml, epochs=args.teacher_epochs,
                                       max_len=args.max_len, seed=args.seed)
    cte, _ = build_teacher_cache(tids, pool, test, meta["n_labels"], device, ml,
                                epochs=args.teacher_epochs, max_len=args.max_len,
                                seed=args.seed, models=handles)
    ens_tr = fuse(torch.from_numpy(ctr.logits).float(), tau=1.0, multilabel=ml)
    ens_te = fuse(torch.from_numpy(cte.logits).float(), tau=1.0, multilabel=ml)
    LOGGER.info("teachers ready")

    from transformers import AutoModel, AutoTokenizer
    etok = AutoTokenizer.from_pretrained(args.encoder)
    stok = AutoTokenizer.from_pretrained(args.student)
    enc = AutoModel.from_pretrained(args.encoder).to(device).eval()

    @torch.no_grad()
    def emb_of(exs):
        out = []
        for e in exs:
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
    csp_tr = [prune_document(emb_tr[i], args.ratio, gcfg).kept_idx for i in range(len(train))]
    csp_te = [prune_document(emb_te[i], args.ratio, gcfg).kept_idx for i in range(len(test))]
    bud_tr = [sum(sl_tr[i][j] for j in csp_tr[i]) for i in range(len(train))]
    bud_te = [sum(sl_te[i][j] for j in csp_te[i]) for i in range(len(test))]

    def extras(embs, lens):
        out = []
        for e, ln in zip(embs, lens):
            n = e.shape[0]
            g, _ = build_knn_graph(e, gcfg)
            pr = _pagerank(g, gcfg)
            out.append((np.arange(n) / max(n - 1, 1), np.asarray(ln, float),
                        np.array([pr.get(i, 0.0) for i in range(n)])))
        return out
    ex_tr, ex_te = extras(emb_tr, sl_tr), extras(emb_te, sl_te)

    def oracle(examples, probs, budgets, lens, embs):
        sc = SubsetScorer(handles, examples, probs, device, ml, args.max_len,
                          max_sent=args.max_sent)
        docs = [dict(sentences=e.sentences[:args.max_sent],
                     tokens=lens[i][:args.max_sent], budget=budgets[i],
                     emb=embs[i][:args.max_sent]) for i, e in enumerate(examples)]
        t0 = time.time()
        out = greedy_oracle_batched(docs, sc)
        LOGGER.info("  oracle: %d docs, %d evals, %.0fs", len(docs), sc.n_evals,
                    time.time() - t0)
        return out
    set_tr = oracle(train, ens_tr.probs.numpy(), bud_tr, sl_tr, emb_tr)
    set_te = oracle(test, ens_te.probs.numpy(), bud_te, sl_te, emb_te)
    for m, _ in handles:
        m.to("cpu")
    torch.cuda.empty_cache()

    docs = [dict(emb=emb_tr[i], pos=ex_tr[i][0], length=ex_tr[i][1],
                 centrality=ex_tr[i][2], tokens=sl_tr[i], budget=bud_tr[i],
                 chosen=set_tr[i]) for i in range(len(train))]
    head = fit_marginal_head(docs, epochs=args.head_epochs, seed=args.seed)
    head_stop = fit_marginal_head_stop(docs, epochs=args.head_epochs,
                                       seed=args.seed)
    LOGGER.info("marginal head step acc=%.3f | with STOP %.3f",
                head.val_acc, head_stop.val_acc)

    join = lambda ex, k: " ".join(ex.sentences[j] for j in k)
    tok_full = float(np.mean([len(stok(e.text)["input_ids"]) for e in test]))

    def sel(split, embs, lens, buds, exs, oracle_sets, mode, k=0):
        out = []
        for i in range(len(split)):
            ncap = len(oracle_sets[i]) if mode == "ncap" else None
            pre = oracle_sets[i][:k] if mode == "tf" else ()
            out.append(greedy_variant(head, embs[i], lens[i], buds[i],
                                      *exs[i], max_sentences=ncap, prefix=pre))
        return out

    variants = {
        "none": None,
        "set_teacher": ("oracle", 0),
        "set_learned": ("free", 0),
        "set_learned_ncap": ("ncap", 0),
        "set_learned_tf1": ("tf", 1),
        "set_learned_tf2": ("tf", 2),
        "set_learned_stop": ("stop", 0),
    }
    rows: Dict[str, dict] = {}
    for name, spec in variants.items():
        if name == "none":
            tr_txt, te_txt = [e.text for e in train], [e.text for e in test]
        elif spec[0] == "oracle":
            tr_txt = [join(e, k) for e, k in zip(train, set_tr)]
            te_txt = [join(e, k) for e, k in zip(test, set_te)]
        else:
            mode, k = spec
            if mode == "stop":
                # H1 remedy: stopping is an action the selector can choose,
                # instead of a budget it is forced to spend
                stop_sel = lambda embs, lens, buds, exs, m: [
                    greedy_select_stop(head_stop, embs[i], lens[i], buds[i],
                                       *exs[i]) for i in range(m)]
                k_tr = stop_sel(emb_tr, sl_tr, bud_tr, ex_tr, len(train))
                k_te = stop_sel(emb_te, sl_te, bud_te, ex_te, len(test))
            else:
                m2 = "free" if mode == "free" else mode
                k_tr = sel(train, emb_tr, sl_tr, bud_tr, ex_tr, set_tr, m2, k)
                k_te = sel(test, emb_te, sl_te, bud_te, ex_te, set_te, m2, k)
            tr_txt = [join(e, k) for e, k in zip(train, k_tr)]
            te_txt = [join(e, k) for e, k in zip(test, k_te)]

        spec_t = TrainSpec(arm="csp_kd", epochs=args.epochs, lr=args.lr,
                           bs=args.bs, max_len=args.max_len, seed=args.seed)
        lcfg = LossConfig(multilabel=ml, prunediff_anchor="teacher_full")
        model, tk, _ = train_arm(args.student, spec_t, train, tr_txt,
                                 ens_tr.probs.numpy(), ens_tr.entropy.numpy(),
                                 meta["n_labels"], device, ml, lcfg)
        m = evaluate(model, tk, te_txt, [e.label for e in test], device, ml,
                     args.max_len)
        m.pop("probs", None)
        tp = float(np.mean([len(stok(t)["input_ids"]) for t in te_txt]))
        ns = float(np.mean([len(t.split(". ")) for t in te_txt]))
        rows[name] = {**m, "tokens_test": tp,
                      "token_retention_pct": 100.0 * tp / max(tok_full, 1e-9)}
        LOGGER.info("  %-18s acc=%.2f tok_ret=%.1f%%", name,
                    100 * m["accuracy"], rows[name]["token_retention_pct"])
        model.to("cpu"); del model; torch.cuda.empty_cache()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, args.outdir,
                       f"{args.dataset}__r{args.ratio}__s{args.seed}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_json({"config": vars(args), "marginal_head_acc": head.val_acc,
               "marginal_head_stop_acc": head_stop.val_acc,
               "oracle_sentences": float(np.mean([len(s) for s in set_te])),
               "variants": rows}, out)
    print(f"# wrote {out}")


if __name__ == "__main__":
    main()
