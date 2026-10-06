"""Does evidence-aware selection beat centrality at a matched token budget?

The reproduction measured that pruning by PageRank centrality *costs* accuracy
(-1.69 on Amazon, -4.01 on Newsgroups against the unpruned baseline). Centrality
ranks a sentence by how typical it is of the document's semantic structure,
which is a summarisation criterion; classification needs the sentence that
carries the label, and that one can sit at the periphery of the graph.

Methods compared, all at the **same per-document token budget** (the budget CSP
itself chose, so the only difference is *which* sentences survive; matching on
sentence count would silently hand CSP more text, since central sentences are
systematically longer):

  ``csp``               paper rule: PageRank inside Louvain communities.
  ``lead``              keep the first sentences. The standard summarisation
                        control, and hard to beat on news.
  ``random``            random order, the paper's own comparison point.
  ``evidence_teacher``  rank by how well each sentence alone reproduces the
                        teacher's document prediction. Not deployable — the
                        teachers are gone at serving — so it is the ceiling.
  ``evidence_learned``  the deployable form: that teacher judgement distilled
                        offline into a linear head over the lightweight
                        sentence embeddings the graph already uses. Scoring a
                        sentence at serving is one dot product.
  ``csp_evidence``      CSP's coverage structure with evidence allowed to move
                        budget between and within communities.

The gap between ``evidence_teacher`` and ``evidence_learned`` is what the
distillation step costs; reporting only the learned one would hide it, and
reporting only the teacher one would claim a method that cannot be deployed.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cspkd import (                                              # noqa: E402
    GraphConfig, fuse, fuse_embeddings, prune_document, save_json,
    sentence_evidence, set_seed, setup_logging,
)
from cspkd.data import add_distractors, load_dataset_split       # noqa: E402
from cspkd.evidence_head import (                                 # noqa: E402
    evidence_order, fit_boundary_head, fit_evidence_head, fit_rank_head,
    transform_target,
)
from cspkd.graph import _pagerank, build_knn_graph               # noqa: E402
from cspkd.teachers import build_teacher_cache, sentence_embeddings  # noqa: E402
from cspkd.trainer import TrainSpec, evaluate, train_arm         # noqa: E402
from cspkd.losses import LossConfig                              # noqa: E402

LOGGER = setup_logging()
METHODS = ["none", "csp", "lead", "random", "evidence_teacher",
           "evidence_learned", "csp_evidence"]


def lightweight_embeddings(examples, model_id, device, max_len=128):
    """Sentence embeddings from an off-the-shelf encoder (the serving path)."""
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


def take_to_budget(order: List[int], sent_tokens: List[int], budget: int) -> List[int]:
    """Fill up to ``budget`` subword tokens in priority order, document order out."""
    kept, used = [], 0
    for i in order:
        t = sent_tokens[i]
        if kept and used + t > budget:
            continue
        kept.append(i); used += t
        if used >= budget:
            break
    return sorted(kept) or [order[0]]


def head_scores(head, emb, extra):
    """Score sentences with whichever head was fitted."""
    if extra is None:
        return head.score(emb)
    pos, ln, cen = extra
    return head.score(emb, pos=pos, length=ln, centrality=cen)


def method_order(method, emb, sentences, rng, gcfg, ev_teacher, head, extra=None,
                 ft=None):
    n = len(sentences)
    if method == "lead":
        return list(range(n))
    if method == "random":
        return rng.permutation(n).tolist()
    if method == "evidence_teacher":
        return evidence_order(emb, scores=ev_teacher)
    if method == "evidence_learned":
        if ft is not None:
            return evidence_order(emb, scores=ft)
        return evidence_order(emb, scores=head_scores(head, emb, extra))
    g, _ = build_knn_graph(emb, gcfg)
    pr = _pagerank(g, gcfg)
    return sorted(range(n), key=lambda i: (-pr.get(i, 0.0), i))


def run_one(tag: str, seed: int, args) -> dict:
    set_seed(seed + 10000 * getattr(args, "run_index", 0))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, test, meta = load_dataset_split(tag, seed=seed)
    # Every selection method measured here has failed, and these corpora are a
    # plausible reason: reading half an IMDb review costs nothing, random
    # selection matches PageRank, and a label-free oracle sits +0.63 above
    # teacher evidence. Padding each document with sentences from documents of
    # a *different* label makes selection decide the answer, so a selector that
    # cannot show an advantage here is not being masked by an easy corpus.
    n_dis = getattr(args, "distractors", 0)
    if n_dis:
        mode = getattr(args, "distractor_mode", "irrelevant")
        src = None
        if mode == "irrelevant":
            src, _, _ = load_dataset_split(args.distractor_source, seed=seed)
        train, _ = add_distractors(train, n_dis, seed=seed, mode=mode, source=src)
        test, _ = add_distractors(test, n_dis, seed=seed + 1, mode=mode,
                                  source=src)
        LOGGER.info("distractors: +%d sentences/document (%s%s)", n_dis, mode,
                    f" from {args.distractor_source}" if mode == "irrelevant" else "")
    dis_cfg = (n_dis, getattr(args, "distractor_mode", "irrelevant"),
               locals().get("src"))
    ml = meta["multilabel"]
    tids = [t.strip() for t in args.teachers.split(",")]

    if args.teacher_pool_mult > 1:
        big, _, _ = load_dataset_split(tag, seed=seed + 1000)
        big = big[: (args.teacher_pool_mult - 1) * len(train)]
        if dis_cfg[0]:
            # the extra teacher pool has to look like the data the teacher will
            # be asked about. Padding `train` but not `big` trains the teacher
            # on a mix of padded and clean documents, and imdb collapsed to
            # chance under exactly that mismatch while the same configuration
            # with pool_mult=1 reached 80.8.
            big, _ = add_distractors(big, dis_cfg[0], seed=seed + 2,
                                     mode=dis_cfg[1], source=dis_cfg[2])
        pool = train + big
    else:
        pool = train

    t0 = time.time()
    ctr, handles = build_teacher_cache(tids, pool, train, meta["n_labels"], device,
                                       ml, epochs=args.teacher_epochs,
                                       max_len=args.max_len, seed=seed,
                                       with_sentence_logits=True)
    cte, _ = build_teacher_cache(tids, pool, test, meta["n_labels"], device, ml,
                                epochs=args.teacher_epochs, max_len=args.max_len,
                                seed=seed, models=handles,
                                with_sentence_logits=True)
    for m, _ in handles:
        m.to("cpu")
    torch.cuda.empty_cache()
    LOGGER.info("[%s s%d] teachers ready in %.0fs", tag, seed, time.time() - t0)

    gcfg = GraphConfig(budget=args.budget)
    lcfg = LossConfig(tau=args.tau, multilabel=ml,
                      prunediff_anchor="teacher_full")

    def evidence_for(cache, examples):
        ens = fuse(torch.from_numpy(cache.logits).float(), tau=1.0, multilabel=ml)
        out = []
        for i, ex in enumerate(examples):
            sl = cache.sent_logits[i]                        # (M, N, C)
            w = ens.weights[i].numpy()
            fused = np.tensordot(w, sl, axes=(0, 0))         # (N, C)
            out.append(sentence_evidence(fused, ens.probs[i].numpy(),
                                         mode=args.evidence_mode, multilabel=ml))
        return out, ens

    ev_tr, ens_tr = evidence_for(ctr, train)
    ev_te, ens_te = evidence_for(cte, test)

    emb_tr = lightweight_embeddings(train, args.encoder, device)
    emb_te = lightweight_embeddings(test, args.encoder, device)

    from transformers import AutoTokenizer
    stok = AutoTokenizer.from_pretrained(args.student)
    def sent_lens(exs):
        return [[len(stok(s)["input_ids"]) for s in e.sentences] for e in exs]
    sl_tr, sl_te = sent_lens(train), sent_lens(test)

    def extras_for(embs, lens):
        """Structural features the scorer gets for free at serving time."""
        out = []
        for e, ln in zip(embs, lens):
            n = e.shape[0]
            pos = np.arange(n) / max(n - 1, 1)
            g, _ = build_knn_graph(e, gcfg)
            pr = _pagerank(g, gcfg)
            out.append((pos, np.asarray(ln, float),
                        np.array([pr.get(i, 0.0) for i in range(n)])))
        return out

    # CSP defines the token budget every other method must match
    csp_tr = [prune_document(emb_tr[i], args.ratio, gcfg).kept_idx
              for i in range(len(train))]
    csp_te = [prune_document(emb_te[i], args.ratio, gcfg).kept_idx
              for i in range(len(test))]
    bud_tr = [sum(sl_tr[i][j] for j in k) for i, k in enumerate(csp_tr)]
    bud_te = [sum(sl_te[i][j] for j in k) for i, k in enumerate(csp_te)]

    # V2 found the fit-vs-downstream inversion: reshaping the *target* is the
    # intervention that points at, and it composes with any head
    if args.evidence_target != "score":
        ev_tr = transform_target(ev_tr, sl_tr, bud_tr, args.evidence_target,
                                 args.target_shrink)
        LOGGER.info("distillation target reshaped to '%s'", args.evidence_target)

    # W1: the representation ceiling. Fitting the head on the *test*
    # documents' own evidence is not deployable — it is an upper bound on what
    # any head over these features could achieve. Three attempts to close the
    # deployment gap by changing the training procedure have failed; if even
    # this bound falls short of evidence_teacher, the bottleneck is the frozen
    # embedding, and no training procedure will close it.
    if args.head_oracle:
        fit_emb, fit_ev, fit_sl, fit_bud = emb_te, ev_te, sl_te, bud_te
        LOGGER.info("W1: head fitted on TEST evidence (representation ceiling, "
                    "not a deployable arm)")
    else:
        fit_emb, fit_ev, fit_sl, fit_bud = emb_tr, ev_tr, sl_tr, bud_tr

    # only the fine-tuning branch produces these; the frozen-head families
    # must still find them defined
    ft_tr = ft_te = None

    if args.evidence_head == "finetune":
        # Every attempt so far changed the loss, the target or the head width,
        # all of them on top of a frozen encoder. W1b's decomposition put the
        # representation cost (+8.78) well above the target cost (-4.35), and
        # this repository already contains a selector that fine-tunes the
        # encoder — it has just never been compared against the frozen-head
        # family it was meant to replace.
        from experiments.run_faqd_gates import train_scorer as _ft
        sc_model = _ft(args.encoder, [list(e.sentences) for e in train], fit_ev,
                       AutoTokenizer.from_pretrained(args.encoder), device,
                       args.ft_epochs, args.ft_lr, args.ft_bs, args.ft_sent_len,
                       args.ft_max_sent, seed)

        class _FTHead:
            """Adapter so the fine-tuned scorer plugs into the same call site."""
            val_rho = float("nan")

            def score(self, emb, pos=None, length=None, centrality=None):
                raise RuntimeError("fine-tuned scorer is called by index")

        head = _FTHead()
        ex_tr = ex_te = None
        head_quality = float("nan")
        LOGGER.info("encoder fine-tuned on the evidence target "
                    "(%d epochs, lr=%g)", args.ft_epochs, args.ft_lr)

        @torch.no_grad()
        def _ft_scores(examples):
            out = []
            for e in examples:
                enc = AutoTokenizer.from_pretrained(args.encoder)(
                    list(e.sentences)[: args.ft_max_sent], padding=True,
                    truncation=True, max_length=args.ft_sent_len,
                    return_tensors="pt").to(device)
                v = sc_model(enc["input_ids"], enc["attention_mask"])
                v = v.float().cpu().numpy().astype(np.float64)
                if e.n_sentences > len(v):
                    v = np.concatenate([v, np.full(e.n_sentences - len(v),
                                                   v.min() - 1.0)])
                out.append(v)
            return out
        ft_tr, ft_te = _ft_scores(train), _ft_scores(test)
    elif args.evidence_head == "boundary":
        # train on the pairs that straddle the budget, since those are the only
        # ones that can change which sentences the classifier reads
        ex_fit = extras_for(fit_emb, fit_sl)
        ex_tr = extras_for(emb_tr, sl_tr)
        head = fit_boundary_head(fit_emb, fit_ev, fit_sl, fit_bud, ex_fit,
                                 epochs=args.head_epochs, seed=seed,
                                 global_weight=args.global_pair_weight)
        ex_te = extras_for(emb_te, sl_te)
        head_quality = head.val_rho
        LOGGER.info("boundary head fitted (rank corr=%.3f, held-out set "
                    "Jaccard vs teacher selection=%.3f)", head.val_rho,
                    getattr(head, "val_set_jaccard", float("nan")))
    elif args.evidence_head == "rank":
        ex_fit = extras_for(fit_emb, fit_sl)
        ex_tr = extras_for(emb_tr, sl_tr)
        head = fit_rank_head(fit_emb, fit_ev, ex_fit, epochs=args.head_epochs,
                             seed=seed, hidden=args.head_hidden)
        ex_te = extras_for(emb_te, sl_te)
        head_quality = head.val_rho
        LOGGER.info("rank evidence head fitted (held-out rank corr=%.3f)",
                    head.val_rho)
    else:
        head = fit_evidence_head(fit_emb, fit_ev, ridge=args.ridge)
        ex_tr = ex_te = None
        head_quality = head.r2
        LOGGER.info("ridge evidence head fitted (in-sample R2=%.3f)", head.r2)

    join = lambda ex, k: " ".join(ex.sentences[j] for j in k)
    full_tr = [e.text for e in train]; full_te = [e.text for e in test]
    tok_full = float(np.mean([len(stok(t)["input_ids"]) for t in full_te]))

    rng = np.random.default_rng(seed)
    rows: Dict[str, dict] = {}
    for method in [m.strip() for m in args.methods.split(",") if m.strip()]:
        if method == "none":
            tr_txt, te_txt, kept_te = full_tr, full_te, \
                [list(range(e.n_sentences)) for e in test]
        elif method == "csp":
            tr_txt = [join(e, k) for e, k in zip(train, csp_tr)]
            te_txt = [join(e, k) for e, k in zip(test, csp_te)]
            kept_te = csp_te
        elif method == "csp_evidence":
            g2 = GraphConfig(budget=args.budget,
                             evidence_weight=args.evidence_weight)
            k_tr = [prune_document(
                emb_tr[i], args.ratio, g2,
                evidence=head_scores(head, emb_tr[i],
                                     ex_tr[i] if ex_tr else None)).kept_idx
                for i in range(len(train))]
            kept_te = [prune_document(
                emb_te[i], args.ratio, g2,
                evidence=head_scores(head, emb_te[i],
                                     ex_te[i] if ex_te else None)).kept_idx
                for i in range(len(test))]
            # still hold it to CSP's budget so the comparison stays about choice
            k_tr = [take_to_budget(k, sl_tr[i], bud_tr[i]) for i, k in enumerate(k_tr)]
            kept_te = [take_to_budget(k, sl_te[i], bud_te[i])
                       for i, k in enumerate(kept_te)]
            tr_txt = [join(e, k) for e, k in zip(train, k_tr)]
            te_txt = [join(e, k) for e, k in zip(test, kept_te)]
        else:
            k_tr = [take_to_budget(
                method_order(method, emb_tr[i], train[i].sentences, rng, gcfg,
                             ev_tr[i], head, ex_tr[i] if ex_tr else None,
                             ft_tr[i] if ft_tr is not None else None),
                sl_tr[i], bud_tr[i]) for i in range(len(train))]
            kept_te = [take_to_budget(
                method_order(method, emb_te[i], test[i].sentences, rng, gcfg,
                             ev_te[i], head, ex_te[i] if ex_te else None,
                             ft_te[i] if ft_te is not None else None),
                sl_te[i], bud_te[i]) for i in range(len(test))]
            tr_txt = [join(e, k) for e, k in zip(train, k_tr)]
            te_txt = [join(e, k) for e, k in zip(test, kept_te)]

        spec = TrainSpec(arm="csp_kd", epochs=args.epochs, lr=args.lr, bs=args.bs,
                         max_len=args.max_len, seed=seed)
        model, tok, _ = train_arm(
            args.student, spec, train, tr_txt, ens_tr.probs.numpy(),
            ens_tr.entropy.numpy(), meta["n_labels"], device, ml, lcfg)
        m = evaluate(model, tok, te_txt, [e.label for e in test], device, ml,
                     args.max_len)
        m.pop("probs", None)
        tok_p = float(np.mean([len(stok(t)["input_ids"]) for t in te_txt]))
        rows[method] = {**m, "tokens_test": tok_p,
                        "token_retention_pct": 100.0 * tok_p / max(tok_full, 1e-9),
                        "sentences_kept": float(np.mean([len(k) for k in kept_te]))}
        LOGGER.info("  %-18s acc=%.2f f1=%.2f tok_ret=%.1f%%", method,
                    100 * m["accuracy"], 100 * m["macro_f1"],
                    rows[method]["token_retention_pct"])
        model.to("cpu"); del model; torch.cuda.empty_cache()

    return {"dataset": tag, "seed": seed, "ratio": args.ratio,
            "evidence_weight": args.evidence_weight,
            "evidence_mode": args.evidence_mode,
            "evidence_head": args.evidence_head, "head_quality": head_quality,
            "tokens_full": tok_full, "teachers": tids,
            "teacher_disagreement": float(ens_te.disagreement.mean()),
            "methods": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratio", type=float, default=0.7)
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--teachers", default="bert-base-uncased,roberta-base")
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--budget", default="global")
    ap.add_argument("--evidence-weight", type=float, default=0.5)
    ap.add_argument("--evidence-mode", default="support")
    ap.add_argument("--ridge", type=float, default=1.0)
    ap.add_argument("--evidence-head", default="ridge",
                    choices=["ridge", "rank", "boundary", "finetune"])
    ap.add_argument("--ft-epochs", type=int, default=3)
    ap.add_argument("--ft-lr", type=float, default=2e-5)
    ap.add_argument("--ft-bs", type=int, default=4)
    ap.add_argument("--ft-sent-len", type=int, default=64)
    ap.add_argument("--ft-max-sent", type=int, default=24)
    ap.add_argument("--head-epochs", type=int, default=25)
    ap.add_argument("--distractors", type=int, default=0,
                    help="pad each document with N sentences from documents of "
                         "a different label — makes selection decide the answer")
    ap.add_argument("--distractor-mode", default="irrelevant",
                    choices=["irrelevant", "same_label", "opposite"],
                    help="irrelevant: off-topic padding from another corpus, "
                         "so the label stays recoverable and only a budgeted "
                         "selector is embarrassed. same_label: the control — "
                         "equally long, no harder. opposite: the first design, "
                         "which cancelled the label rather than hiding it")
    ap.add_argument("--distractor-source", default="newsgroups",
                    help="corpus the irrelevant padding is drawn from")
    ap.add_argument("--head-oracle", action="store_true",
                    help="W1: fit the head on test evidence — an upper bound "
                         "on any head over these features, not deployable")
    ap.add_argument("--head-hidden", type=int, default=64,
                    help="W2: the real capacity axis. ridge lambda moved the "
                         "head fit by 0.004 across three orders of magnitude, "
                         "so it was never a capacity knob at all")
    ap.add_argument("--evidence-target", default="score",
                    choices=["score", "rank", "shrunk", "binary"],
                    help="reshape the distillation target before fitting")
    ap.add_argument("--target-shrink", type=float, default=0.5,
                    help="shrunk target: pull toward the document mean")
    ap.add_argument("--global-pair-weight", type=float, default=0.1,
                    help="boundary head: weight on pairs that do not straddle "
                         "the budget (1.0 reduces it to plain pairwise)")
    ap.add_argument("--run-index", type=int, default=0,
                    help="repeat index: varies training nondeterminism only, "
                         "so a cell's own reproduction noise can be measured")
    ap.add_argument("--tag", default="")
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--teacher-epochs", type=int, default=3)
    ap.add_argument("--teacher-pool-mult", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--outdir", default="results/evidence")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, args.outdir,
                       f"{args.dataset}__r{args.ratio}__w{args.evidence_weight}"
                       f"__{args.evidence_head}"
                       f"{'' if args.evidence_target == 'score' else '_' + args.evidence_target}"
                       f"{'_oracle' if args.head_oracle else ''}"
                       f"{('_dis%d%s' % (args.distractors, {'irrelevant': '', 'same_label': 'c', 'opposite': 'o'}[args.distractor_mode])) if args.distractors else ''}"
                       f"{('__' + args.tag) if args.tag else ''}"
                       f"__s{args.seed}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    res = run_one(args.dataset, args.seed, args)
    save_json({"config": vars(args), **res}, out)
    print(f"# wrote {out}")


if __name__ == "__main__":
    main()
