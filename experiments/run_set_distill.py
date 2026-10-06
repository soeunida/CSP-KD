"""E8 — Is sentence *interaction* the bottleneck? (set-level distillation)

The hypothesis: independent per-sentence scoring cannot express redundancy or
complementarity, so distilling a teacher's chosen *set* into independent scores
loses exactly what made the set good.

That is testable before any of the machinery is justified, and this script tests
it in that order:

**Step 1 — measure the headroom.** Compare two oracles at the same token budget:

  ``oracle_topk``   top-k of the teacher's independent evidence scores
  ``oracle_greedy`` a subset grown by direct search against the teacher — at
                    each step the sentence whose addition most raises the
                    teacher's gold-class probability

Their difference is the entire headroom any set-level method can capture. If it
is ~0, sentence interaction is not the bottleneck and Steps 2-3 are pointless
regardless of how well they are implemented.

**Step 2 — can the headroom be reached without learning?** ``mmr`` applies a
one-line redundancy penalty over the same relevance scores. A learned set
scorer has to beat this to be worth its complexity.

**Step 3 — distil the greedy trajectories** into a marginal-gain scorer and
select greedily at serving time (``set_learned``).

Everything is compared at a matched token budget, and against ``lead`` and
``none``, because those are what actually bound the claim on these corpora.
"""
from __future__ import annotations

import argparse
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
from cspkd.graph import _pagerank, build_knn_graph, prune_document  # noqa: E402
from cspkd.salience import sentence_evidence  # noqa: E402
from cspkd.set_selector import (fit_set_scorer, greedy_oracle_set,  # noqa: E402
                                greedy_select, mmr_select)
from cspkd.teachers import build_teacher_cache, predict_logits  # noqa: E402
from cspkd.utils import LOGGER, save_json, set_seed, setup_logging  # noqa: E402

METHODS = ["none", "lead", "csp", "evidence_topk", "mmr", "oracle_topk",
           "oracle_greedy", "set_learned"]


def take_to_budget(order, sent_tokens, budget):
    if not order:
        return []
    kept, used = [], 0
    for i in order:
        t = sent_tokens[i]
        if kept and used + t > budget:
            continue
        kept.append(i)
        used += t
    return sorted(kept)


def join(sentences, idx):
    return " ".join(sentences[i] for i in idx) if idx else " ".join(sentences)


class TeacherUtility:
    """Teacher-ensemble probability of the *document-level predicted* class.

    Deliberately not the gold class. `sentence_evidence` scores sentences by
    ``p[:, argmax(doc_probs)]`` — the teacher's own prediction — so an oracle
    built on the gold label would hold strictly more information than the
    top-k oracle it is compared against, and the measured headroom would be
    that information advantage rather than the sentence interaction the
    experiment is supposed to isolate.

    Batched over all candidate subsets of one greedy step, because the naive
    version issues one forward per candidate and greedy needs O(N*k) of them.
    """

    def __init__(self, models, device, max_len, multilabel=False):
        self.models, self.device, self.max_len, self.ml = models, device, max_len, multilabel

    def batch(self, sentences, subsets, target) -> np.ndarray:
        """`target`: the class index the teacher predicts for the full document."""
        texts = [join(sentences, s) for s in subsets]
        tot = np.zeros(len(texts))
        for model, tok in self.models:
            lg = predict_logits(model, tok, texts, self.device, max_len=self.max_len)
            if self.ml:
                p = 1.0 / (1.0 + np.exp(-lg))
                tot += (p * target).sum(-1) / max(float(np.sum(target)), 1.0)
            else:
                p = torch.softmax(torch.from_numpy(lg).float(), -1).numpy()
                tot += p[:, int(target)]
        return tot / len(self.models)


def build_greedy_oracle(examples, sent_tokens, ratio, util: TeacherUtility, targets,
                        max_docs=None):
    """Greedy set oracle + trajectories, batching each step's candidate evaluations."""
    sets, trajs = [], []
    n_docs = len(examples) if max_docs is None else min(max_docs, len(examples))
    for d in range(n_docs):
        ex = examples[d]
        n = len(ex.sentences)
        toks = sent_tokens[d]
        budget = int(round(ratio * sum(toks)))
        if n < 2 or budget <= 0:
            sets.append(list(range(n))); trajs.append([]); continue
        chosen, used, traj = [], 0, []
        while True:
            cand = [i for i in range(n)
                    if i not in chosen and (not chosen or used + toks[i] <= budget)]
            if not cand:
                break
            gains = util.batch(ex.sentences, [sorted(chosen + [i]) for i in cand], targets[d])
            b = int(np.argmax(gains))
            traj.append([cand[b]] + [c for k, c in enumerate(cand) if k != b])
            chosen.append(cand[b]); used += toks[cand[b]]
            if used >= budget:
                break
        sets.append(sorted(chosen)); trajs.append(traj)
        if (d + 1) % 50 == 0:
            LOGGER.info("  greedy oracle %d/%d docs", d + 1, n_docs)
    for _ in range(len(examples) - n_docs):
        sets.append(None); trajs.append([])
    return sets, trajs


def train_eval(student_id, tr_texts, tr_labels, te_texts, te_labels, n_labels, device, args):
    from sklearn.metrics import accuracy_score, f1_score
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import torch.nn.functional as F

    from cspkd.teachers import TextDS, collate

    set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(student_id)
    model = AutoModelForSequenceClassification.from_pretrained(
        student_id, num_labels=n_labels).to(device)
    dl = DataLoader(TextDS(tr_texts, tr_labels, tok, args.max_len),
                    batch_size=args.bs, shuffle=True, collate_fn=collate(tok))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.1,
                                              total_iters=max(1, args.epochs * len(dl)))
    model.train()
    for _ in range(args.epochs):
        for batch in dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = F.cross_entropy(model(**batch).logits, batch["labels"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
    model.eval()
    pred = predict_logits(model, tok, te_texts, device, max_len=args.max_len).argmax(-1)
    y = np.asarray(te_labels)
    del model
    torch.cuda.empty_cache()
    return dict(accuracy=float(accuracy_score(y, pred) * 100),
                macro_f1=float(f1_score(y, pred, average="macro", zero_division=0) * 100))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--ratio", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--teachers", default="bert-base-uncased,roberta-base")
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--evidence-mode", default="support")
    ap.add_argument("--mmr-lambda", type=float, default=0.5)
    ap.add_argument("--head-epochs", type=int, default=25)
    ap.add_argument("--set-epochs", type=int, default=15)
    ap.add_argument("--oracle-docs", type=int, default=600,
                    help="documents to run the greedy oracle on (train side)")
    ap.add_argument("--teacher-epochs", type=int, default=3)
    ap.add_argument("--teacher-pool-mult", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--outdir", default="results/parallel/e8_set_distill")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    out = root / args.outdir / f"{args.dataset}__r{args.ratio}__s{args.seed}.json"
    if out.exists() and out.stat().st_size > 0:
        print(f"SKIP (done) {out.name}")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    setup_logging(logfile=out.with_suffix(".log"))
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    from transformers import AutoTokenizer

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
    cte, _ = build_teacher_cache(tids, pool, test, meta["n_labels"], device, ml,
                                 epochs=args.teacher_epochs, max_len=args.max_len,
                                 seed=args.seed, models=handles, with_sentence_logits=True)
    LOGGER.info("teachers ready in %.0fs", time.time() - t0)

    gcfg = GraphConfig(budget="global")

    def evidence_for(cache, examples):
        """Per-sentence evidence, plus the document-level class the teacher predicts."""
        ens = fuse(torch.from_numpy(cache.logits).float(), tau=1.0, multilabel=ml)
        out, tgt = [], []
        for i, ex in enumerate(examples):
            w = ens.weights[i].numpy()
            fused = np.tensordot(w, cache.sent_logits[i], axes=(0, 0))
            dp = ens.probs[i].numpy()
            out.append(sentence_evidence(fused, dp, mode=args.evidence_mode, multilabel=ml))
            tgt.append((dp > 0.5).astype(float) if ml else int(np.argmax(dp)))
        return out, tgt

    LOGGER.info('scoring teacher evidence')
    (ev_tr, tgt_tr), (ev_te, tgt_te) = evidence_for(ctr, train), evidence_for(cte, test)

    from experiments.run_evidence_selector import lightweight_embeddings

    LOGGER.info('embedding %d train + %d test docs', len(train), len(test))
    emb_tr = lightweight_embeddings(train, args.encoder, device)
    emb_te = lightweight_embeddings(test, args.encoder, device)
    stok = AutoTokenizer.from_pretrained(args.student)
    sl_tr = [[len(stok(s)["input_ids"]) for s in e.sentences] for e in train]
    sl_te = [[len(stok(s)["input_ids"]) for s in e.sentences] for e in test]

    def extras_for(embs, lens):
        out = []
        for e, ln in zip(embs, lens):
            n = e.shape[0]
            g, _ = build_knn_graph(e, gcfg)
            pr = _pagerank(g, gcfg)
            out.append((np.arange(n) / max(n - 1, 1), np.asarray(ln, float),
                        np.array([pr.get(i, 0.0) for i in range(n)])))
        return out

    LOGGER.info('structural features')
    ex_tr, ex_te = extras_for(emb_tr, sl_tr), extras_for(emb_te, sl_te)
    budget_tr = [int(round(args.ratio * sum(s))) for s in sl_tr]
    budget_te = [int(round(args.ratio * sum(s))) for s in sl_te]

    # learned per-sentence relevance (the existing independent scorer)
    LOGGER.info('fitting rank head (%d epochs, CPU)', args.head_epochs)
    head = fit_rank_head(emb_tr, ev_tr, ex_tr, epochs=args.head_epochs, seed=args.seed)
    rel_tr = [np.asarray(head.score(emb_tr[i], *ex_tr[i]), float) for i in range(len(train))]
    rel_te = [np.asarray(head.score(emb_te[i], *ex_te[i]), float) for i in range(len(test))]

    # --- Step 1: the two oracles -------------------------------------------
    # The greedy oracle is ~90% of this script's cost (O(N*k) teacher forwards per
    # document). Skip it when no arm needs it, so questions that do not involve the
    # oracles -- notably whether MMR beats the trained selectors -- can be swept
    # across datasets and seeds at a fraction of the price.
    want = {m.strip() for m in args.methods.split(",")}
    need_oracle = bool(want & {"oracle_greedy", "set_learned"})
    scorer = None
    gset_tr = gset_te = [None] * max(len(train), len(test))
    if need_oracle:
        util = TeacherUtility(handles, device, args.max_len, ml)
        LOGGER.info("greedy oracle on %d train docs", min(args.oracle_docs, len(train)))
        gset_tr, gtraj_tr = build_greedy_oracle(train, sl_tr, args.ratio, util, tgt_tr,
                                                args.oracle_docs)
        LOGGER.info("greedy oracle on %d test docs", len(test))
        gset_te, _ = build_greedy_oracle(test, sl_te, args.ratio, util, tgt_te)
    for m, _ in handles:
        m.to("cpu")
    torch.cuda.empty_cache()

    # --- Step 3: distil the trajectories -----------------------------------
    if need_oracle:
        keep = [i for i, t in enumerate(gtraj_tr) if t]
        scorer = fit_set_scorer([emb_tr[i] for i in keep], [ex_tr[i] for i in keep],
                                [gtraj_tr[i] for i in keep], epochs=args.set_epochs,
                                seed=args.seed)
        LOGGER.info("set scorer fitted (held-out step accuracy=%.3f)", scorer.val_acc)

    def select(method, side):
        exs, emb, ex, sl, bud, rel, ev, gset = (
            (train, emb_tr, ex_tr, sl_tr, budget_tr, rel_tr, ev_tr, gset_tr) if side == "train"
            else (test, emb_te, ex_te, sl_te, budget_te, rel_te, ev_te, gset_te))
        keep_idx = []
        for i, e in enumerate(exs):
            n = len(e.sentences)
            if method == "none":
                keep_idx.append(list(range(n)))
            elif method == "lead":
                keep_idx.append(take_to_budget(list(range(n)), sl[i], bud[i]))
            elif method == "csp":
                keep_idx.append(prune_document(emb[i], args.ratio, gcfg).kept_idx)
            elif method == "evidence_topk":
                keep_idx.append(take_to_budget(list(np.argsort(-rel[i], kind="stable")), sl[i], bud[i]))
            elif method == "oracle_topk":
                keep_idx.append(take_to_budget(
                    list(np.argsort(-np.asarray(ev[i], float), kind="stable")), sl[i], bud[i]))
            elif method == "mmr":
                keep_idx.append(mmr_select(emb[i], rel[i], sl[i], bud[i], args.mmr_lambda))
            elif method == "set_learned":
                keep_idx.append(greedy_select(scorer, emb[i], ex[i], sl[i], bud[i]))
            elif method == "oracle_greedy":
                keep_idx.append(gset[i] if gset[i] is not None else
                                take_to_budget(list(np.argsort(-np.asarray(ev[i], float),
                                                               kind="stable")), sl[i], bud[i]))
            else:
                raise ValueError(method)
        return [join(e.sentences, k) for e, k in zip(exs, keep_idx)], keep_idx

    tok_full = float(np.mean([len(stok(e.text, truncation=True,
                                       max_length=args.max_len)["input_ids"]) for e in test]))
    rows = {}
    for method in [m.strip() for m in args.methods.split(",") if m.strip()]:
        tr_txt, _ = select(method, "train")
        te_txt, kept_te = select(method, "test")
        tp = float(np.mean([len(stok(t, truncation=True,
                                     max_length=args.max_len)["input_ids"]) for t in te_txt]))
        sc = train_eval(args.student, tr_txt, [e.label for e in train],
                        te_txt, [e.label for e in test], meta["n_labels"], device, args)
        # how much does this selection agree with the set oracle?
        ov = [len(set(kept_te[i]) & set(gset_te[i])) / max(1, len(gset_te[i]))
              for i in range(len(test)) if gset_te[i]] if need_oracle else []
        rows[method] = dict(**sc, tokens_test=round(tp, 2),
                            token_retention_pct=round(100 * tp / max(tok_full, 1e-9), 2),
                            sentences_kept=round(float(np.mean([len(k) for k in kept_te])), 2),
                            overlap_with_set_oracle=round(float(np.mean(ov)), 4) if ov else None)
        LOGGER.info("  %-15s acc=%.2f tok=%.1f%% ovl_oracle=%s", method, sc["accuracy"],
                    rows[method]["token_retention_pct"], rows[method]["overlap_with_set_oracle"])

    g = lambda m: rows[m]["accuracy"] if m in rows else None  # noqa: E731
    result = dict(
        dataset=args.dataset, ratio=args.ratio, seed=args.seed, teachers=tids,
        student=args.student, n_train=len(train), n_test=len(test),
        tokens_full_test=round(tok_full, 2),
        set_scorer_val_step_acc=float(scorer.val_acc) if scorer is not None else None,
        oracles_run=need_oracle,
        oracle_target="teacher_predicted_class",
        rank_head_val_rho=float(getattr(head, "val_rho", float("nan"))),
        methods=rows,
        # the number that decides whether this direction is worth pursuing
        headroom_set_over_topk=(None if None in (g("oracle_greedy"), g("oracle_topk"))
                                else round(g("oracle_greedy") - g("oracle_topk"), 3)),
        learned_vs_mmr=(None if None in (g("set_learned"), g("mmr"))
                        else round(g("set_learned") - g("mmr"), 3)),
        learned_vs_independent=(None if None in (g("set_learned"), g("evidence_topk"))
                                else round(g("set_learned") - g("evidence_topk"), 3)),
        runtime_s=round(time.time() - t0, 1),
    )
    save_json(result, out)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
