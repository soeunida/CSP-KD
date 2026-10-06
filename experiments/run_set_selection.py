"""Set-level oracle vs. sentence-independent scoring, at a matched token budget.

The previous experiment distilled a *per-sentence* evidence score and measured a
2-4 point gap to its own oracle. But that oracle is itself sentence-independent:
it asks "how well does sentence i alone reproduce the teacher's prediction?".
Two failure modes are invisible to that question — near-duplicates both score
highly and waste a slot, and a pair that is only decisive together never ranks
high enough to be picked at all.

So this runner replaces the target. The oracle now builds a *subset*: greedily
add the sentence that most improves the teacher's agreement with its own
full-document prediction, under the same token budget. Redundancy is penalised
automatically (a duplicate buys nothing) and complementary pairs are reachable
via a depth-2 lookahead, which is only paid when greedy has stalled.

Arms (all held to the token budget CSP itself chose):

  ``none``              unpruned.
  ``csp``               PageRank inside Louvain communities (the draft).
  ``lead``              first-n sentences; the summarisation control.
  ``evidence_teacher``  sentence-independent oracle  — previous ceiling.
  ``evidence_learned``  its distilled, deployable form.
  ``set_teacher``       **set-level oracle** — the new ceiling.
  ``set_learned``       **marginal-gain student** — deployable, greedy at serving.

Two gaps are then readable directly:
  set_teacher − evidence_teacher   what sentence-independence throws away
  set_teacher − set_learned        what the distillation step still loses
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
from cspkd.evidence_head import evidence_order, fit_rank_head    # noqa: E402
from cspkd.graph import _pagerank, build_knn_graph               # noqa: E402
from cspkd.setsel import fit_marginal_head, greedy_select     # noqa: E402
from cspkd.setsel_batch import greedy_oracle_batched            # noqa: E402
from cspkd.teachers import build_teacher_cache                   # noqa: E402
from cspkd.trainer import TrainSpec, evaluate, train_arm         # noqa: E402
from cspkd.losses import LossConfig                              # noqa: E402

LOGGER = setup_logging()
METHODS = ["none", "csp", "lead", "evidence_teacher", "evidence_learned",
           "set_teacher", "set_learned"]


def lightweight_embeddings(examples, model_id, device, max_len=128):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    m = AutoModel.from_pretrained(model_id).to(device).eval()
    out = []
    with torch.no_grad():
        for e in examples:
            enc = tok(e.sentences, padding=True, truncation=True,
                      max_length=max_len, return_tensors="pt").to(device)
            h = m(**enc).last_hidden_state
            msk = enc["attention_mask"].unsqueeze(-1).float()
            out.append(((h * msk).sum(1) / msk.sum(1).clamp_min(1e-6))
                       .float().cpu().numpy())
    m.to("cpu"); del m; torch.cuda.empty_cache()
    return out


def take_to_budget(order, sent_tokens, budget):
    kept, used = [], 0
    for i in order:
        t = sent_tokens[i]
        if kept and used + t > budget:
            continue
        kept.append(i); used += t
        if used >= budget:
            break
    return sorted(kept) or [order[0]]


class SubsetScorer:
    """Teacher agreement between candidate subsets and their full documents.

    The score is the negative Jensen-Shannon divergence between the teacher
    ensemble reading only the subset and the same ensemble reading everything.
    Agreement with the teacher's *own* full-document distribution (rather than
    the gold label) keeps the oracle inside the distillation story: it selects
    the text that preserves what the teacher would have said.

    Requests from many documents are scored in one call, which is what makes the
    oracle affordable — scoring one document's candidates at a time left the GPU
    idle and ran at under 150 documents per minute.
    """

    def __init__(self, models, examples, full_probs, device, ml, max_len,
                 bs=128, max_sent=20):
        self.models, self.examples = models, examples
        self.p_full = torch.from_numpy(np.asarray(full_probs)).float()
        self.device, self.ml, self.max_len, self.bs = device, ml, max_len, bs
        self.max_sent = max_sent
        self.n_evals = 0

    @torch.no_grad()
    def __call__(self, req):
        texts, rows = [], []
        for di, S in req:
            sents = self.examples[di].sentences[:self.max_sent]
            texts.append(" ".join(sents[i] for i in sorted(S)) or sents[0])
            rows.append(di)
        self.n_evals += len(texts)
        acc = None
        for model, tok in self.models:
            out = []
            for i in range(0, len(texts), self.bs):
                enc = tok(texts[i:i + self.bs], padding=True, truncation=True,
                          max_length=self.max_len, return_tensors="pt").to(self.device)
                z = model(**enc).logits.float()
                out.append((torch.sigmoid(z) if self.ml else F.softmax(z, -1)).cpu())
            p = torch.cat(out, 0)
            acc = p if acc is None else acc + p
        p = acc / len(self.models)
        q = self.p_full[torch.tensor(rows, dtype=torch.long)]
        if self.ml:
            return (-(p - q).abs().mean(-1)).numpy()
        m = 0.5 * (p + q)
        kl = lambda a, b: (a * ((a + 1e-8).log() - (b + 1e-8).log())).sum(-1)
        return (-(0.5 * kl(p, m) + 0.5 * kl(q, m))).numpy()


def build_oracle_sets(examples, models, ens_probs, budgets, sent_toks, embs,
                      device, ml, max_len, max_sent):
    """Greedy set oracle for every document, all advancing together."""
    sc = SubsetScorer(models, examples, ens_probs, device, ml, max_len,
                      max_sent=max_sent)
    docs = [dict(sentences=e.sentences[:max_sent],
                 tokens=sent_toks[i][:max_sent], budget=budgets[i],
                 emb=embs[i][:max_sent]) for i, e in enumerate(examples)]
    t0 = time.time()
    out = greedy_oracle_batched(
        docs, sc,
        progress=lambda step, done: LOGGER.info(
            "  oracle step %d: %d/%d docs finished (%.0fs, %d subset evals)",
            step, done, len(docs), time.time() - t0, sc.n_evals)
        if step % 3 == 0 else None)
    LOGGER.info("  oracle done: %d docs, %d subset evals, %.0fs",
                len(docs), sc.n_evals, time.time() - t0)
    return out


def run_one(tag: str, seed: int, args) -> dict:
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, test, meta = load_dataset_split(tag, seed=seed)
    ml = meta["multilabel"]
    tids = [t.strip() for t in args.teachers.split(",")]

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
                                seed=seed, models=handles, with_sentence_logits=True)
    LOGGER.info("[%s s%d] teachers ready", tag, seed)

    gcfg = GraphConfig(budget=args.budget)
    lcfg = LossConfig(tau=args.tau, multilabel=ml, prunediff_anchor="teacher_full")

    def evidence_for(cache, examples):
        ens = fuse(torch.from_numpy(cache.logits).float(), tau=1.0, multilabel=ml)
        ev = []
        for i in range(len(examples)):
            w = ens.weights[i].numpy()
            fused = np.tensordot(w, cache.sent_logits[i], axes=(0, 0))
            ev.append(sentence_evidence(fused, ens.probs[i].numpy(),
                                        mode=args.evidence_mode, multilabel=ml))
        return ev, ens

    ev_tr, ens_tr = evidence_for(ctr, train)
    ev_te, ens_te = evidence_for(cte, test)

    emb_tr = lightweight_embeddings(train, args.encoder, device)
    emb_te = lightweight_embeddings(test, args.encoder, device)

    from transformers import AutoTokenizer
    stok = AutoTokenizer.from_pretrained(args.student)
    sl = lambda exs: [[len(stok(s)["input_ids"]) for s in e.sentences] for e in exs]
    sl_tr, sl_te = sl(train), sl(test)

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

    csp_tr = [prune_document(emb_tr[i], args.ratio, gcfg).kept_idx
              for i in range(len(train))]
    csp_te = [prune_document(emb_te[i], args.ratio, gcfg).kept_idx
              for i in range(len(test))]
    bud_tr = [sum(sl_tr[i][j] for j in k) for i, k in enumerate(csp_tr)]
    bud_te = [sum(sl_te[i][j] for j in k) for i, k in enumerate(csp_te)]

    # --- set-level oracle (teachers must stay resident for this) -----------
    LOGGER.info("building set oracle (train)")
    set_tr = build_oracle_sets(train, handles, ens_tr.probs.numpy(), bud_tr,
                               sl_tr, emb_tr, device, ml, args.max_len,
                               args.max_oracle_sentences)
    LOGGER.info("building set oracle (test)")
    set_te = build_oracle_sets(test, handles, ens_te.probs.numpy(), bud_te,
                               sl_te, emb_te, device, ml, args.max_len,
                               args.max_oracle_sentences)
    for m, _ in handles:
        m.to("cpu")
    torch.cuda.empty_cache()

    # --- distil both heads --------------------------------------------------
    rank_head = fit_rank_head(emb_tr, ev_tr, ex_tr, epochs=args.head_epochs, seed=seed)
    docs = [dict(emb=emb_tr[i], pos=ex_tr[i][0], length=ex_tr[i][1],
                 centrality=ex_tr[i][2], tokens=sl_tr[i], budget=bud_tr[i],
                 chosen=set_tr[i]) for i in range(len(train))]
    mg_head = fit_marginal_head(docs, epochs=args.head_epochs, seed=seed)
    LOGGER.info("heads: rank rho=%.3f | marginal-gain step acc=%.3f",
                rank_head.val_rho, mg_head.val_acc)

    join = lambda ex, k: " ".join(ex.sentences[j] for j in k)
    full_te = [e.text for e in test]
    tok_full = float(np.mean([len(stok(t)["input_ids"]) for t in full_te]))

    rows: Dict[str, dict] = {}
    for method in [m.strip() for m in args.methods.split(",") if m.strip()]:
        if method == "none":
            tr_txt, te_txt, kept = [e.text for e in train], full_te, \
                [list(range(e.n_sentences)) for e in test]
        elif method == "csp":
            tr_txt = [join(e, k) for e, k in zip(train, csp_tr)]
            te_txt = [join(e, k) for e, k in zip(test, csp_te)]
            kept = csp_te
        elif method == "set_teacher":
            k_tr = [take_to_budget(set_tr[i], sl_tr[i], bud_tr[i]) for i in range(len(train))]
            kept = [take_to_budget(set_te[i], sl_te[i], bud_te[i]) for i in range(len(test))]
            tr_txt = [join(e, k) for e, k in zip(train, k_tr)]
            te_txt = [join(e, k) for e, k in zip(test, kept)]
        elif method == "set_learned":
            k_tr = [greedy_select(mg_head, emb_tr[i], sl_tr[i], bud_tr[i], *ex_tr[i])
                    for i in range(len(train))]
            kept = [greedy_select(mg_head, emb_te[i], sl_te[i], bud_te[i], *ex_te[i])
                    for i in range(len(test))]
            tr_txt = [join(e, k) for e, k in zip(train, k_tr)]
            te_txt = [join(e, k) for e, k in zip(test, kept)]
        else:
            def order(i, which, evs, exs, embs, sents):
                if which == "lead":
                    return list(range(len(sents[i].sentences)))
                if which == "evidence_teacher":
                    return evidence_order(embs[i], scores=evs[i])
                p, l, c = exs[i]
                return evidence_order(
                    embs[i], scores=rank_head.score(embs[i], pos=p, length=l,
                                                    centrality=c))
            k_tr = [take_to_budget(order(i, method, ev_tr, ex_tr, emb_tr, train),
                                   sl_tr[i], bud_tr[i]) for i in range(len(train))]
            kept = [take_to_budget(order(i, method, ev_te, ex_te, emb_te, test),
                                   sl_te[i], bud_te[i]) for i in range(len(test))]
            tr_txt = [join(e, k) for e, k in zip(train, k_tr)]
            te_txt = [join(e, k) for e, k in zip(test, kept)]

        spec = TrainSpec(arm="csp_kd", epochs=args.epochs, lr=args.lr, bs=args.bs,
                         max_len=args.max_len, seed=seed)
        model, tk, _ = train_arm(args.student, spec, train, tr_txt,
                                 ens_tr.probs.numpy(), ens_tr.entropy.numpy(),
                                 meta["n_labels"], device, ml, lcfg)
        m = evaluate(model, tk, te_txt, [e.label for e in test], device, ml,
                     args.max_len)
        m.pop("probs", None)
        tp = float(np.mean([len(stok(t)["input_ids"]) for t in te_txt]))
        rows[method] = {**m, "tokens_test": tp,
                        "token_retention_pct": 100.0 * tp / max(tok_full, 1e-9),
                        "sentences_kept": float(np.mean([len(k) for k in kept]))}
        LOGGER.info("  %-18s acc=%.2f f1=%.2f tok_ret=%.1f%%", method,
                    100 * m["accuracy"], 100 * m["macro_f1"],
                    rows[method]["token_retention_pct"])
        model.to("cpu"); del model; torch.cuda.empty_cache()

    return {"dataset": tag, "seed": seed, "ratio": args.ratio,
            "rank_head_rho": rank_head.val_rho,
            "marginal_head_acc": mg_head.val_acc,
            "tokens_full": tok_full, "teachers": tids, "student": args.student,
            "methods": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratio", type=float, default=0.5)
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--teachers", default="bert-base-uncased,roberta-base")
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--budget", default="global")
    ap.add_argument("--evidence-mode", default="support")
    ap.add_argument("--max-oracle-sentences", type=int, default=20)
    ap.add_argument("--head-epochs", type=int, default=20)
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--teacher-epochs", type=int, default=3)
    ap.add_argument("--teacher-pool-mult", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--tag", default="")
    ap.add_argument("--outdir", default="results/setsel")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, args.outdir,
                       f"{args.dataset}__r{args.ratio}"
                       f"{('__' + args.tag) if args.tag else ''}__s{args.seed}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_json({"config": vars(args), **run_one(args.dataset, args.seed, args)}, out)
    print(f"# wrote {out}")


if __name__ == "__main__":
    main()
