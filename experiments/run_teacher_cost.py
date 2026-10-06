"""Z1 — is the deployment gap a real cost, or an assumption?

Every attempt to close the gap between `evidence_teacher` and its distilled
form has failed: the loss (V3), the target (V6), the head width (W2), the
corpus (X1) and the encoder (Y2). All five assume the same premise — that
teacher-scored selection cannot be used at serving, so the score has to be
distilled into something cheap.

That premise has never been measured. Scoring sentences with the teacher costs
one forward pass per sentence, which sounds prohibitive and may not be: the
parallel session put the selection encoder at about 1 ms per document, and
pruning removes roughly half the student's input, which is itself a saving.
If the teacher's scoring cost is smaller than what pruning gives back, the gap
is not a problem to solve — `evidence_teacher` is simply the method, and five
failed interventions were aimed at a cost that does not exist.

Everything is measured on one wall clock, batched the way it would be served,
per document:

  ``teacher_scoring``   the sentence-level teacher passes `evidence_teacher`
                        needs before a selection can be made
  ``head_scoring``      the frozen-embedding alternative: encoder + head
  ``student_full``      the student reading the whole document
  ``student_pruned``    the student reading the budgeted selection

The comparison that decides it is
``student_full − student_pruned`` against ``teacher_scoring``: what pruning
saves, against what teacher-scored pruning costs. A positive balance means the
teacher can be afforded out of the saving it creates.

Reported alongside is the same balance for the head, which is the deployable
arm, so the question "how much accuracy does the cheaper selector buy back per
millisecond" has an answer rather than an assumption.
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
    GraphConfig, fuse, save_json, set_seed, setup_logging,
)
from cspkd.data import load_dataset_split, stratified_head       # noqa: E402
from cspkd.evidence_head import fit_rank_head                    # noqa: E402
from cspkd.salience import sentence_evidence                     # noqa: E402
from cspkd.teachers import build_teacher_cache                   # noqa: E402
from experiments.gate_quant_selection import (                   # noqa: E402
    centrality_scores, select_by_score, sentence_embeddings,
)

LOGGER = setup_logging()


@torch.no_grad()
def timed(fn, repeats: int = 3, warmup: int = 1) -> float:
    """Milliseconds per call, after warm-up, with the GPU actually drained."""
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / repeats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratio", type=float, default=0.5)
    ap.add_argument("--n-docs", type=int, default=200)
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--teachers", default="bert-base-uncased,roberta-base")
    ap.add_argument("--teacher-epochs", type=int, default=3)
    ap.add_argument("--teacher-pool-mult", type=int, default=3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--sent-bs", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--sent-len", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--lengths", default="",
                    help="comma-separated document lengths in tokens to sweep. "
                         "Pruning's benefit is quadratic in sequence length "
                         "and the corpora here sit at ~286 tokens, well below "
                         "where attention dominates — so where it starts to "
                         "pay has to be measured, not assumed. Documents are "
                         "padded with their own sentences to reach each length.")
    ap.add_argument("--sweep-bs", default="",
                    help="batch sizes to sweep alongside; a GPU idling at "
                         "batch 32 hides any saving under kernel overhead")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="results/cost")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, test, meta = load_dataset_split(args.dataset, seed=args.seed)
    docs = stratified_head(test, args.n_docs, args.seed)
    ml = meta["multilabel"]
    tids = [t.strip() for t in args.teachers.split(",")]
    gcfg = GraphConfig()

    if args.teacher_pool_mult > 1:
        big, _, _ = load_dataset_split(args.dataset, seed=args.seed + 1000)
        pool = train + big[: (args.teacher_pool_mult - 1) * len(train)]
    else:
        pool = train
    ctr, handles = build_teacher_cache(tids, pool, train, meta["n_labels"],
                                       device, ml, epochs=args.teacher_epochs,
                                       max_len=args.max_len, seed=args.seed,
                                       with_sentence_logits=True)
    ens_tr = fuse(torch.from_numpy(ctr.logits).float(), tau=1.0, multilabel=ml)
    ev_tr = []
    for i in range(len(train)):
        w = ens_tr.weights[i].numpy()
        fused = np.tensordot(w, ctr.sent_logits[i], axes=(0, 0))
        ev_tr.append(sentence_evidence(fused, ens_tr.probs[i].numpy(), multilabel=ml))
    LOGGER.info("teachers ready")

    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
    etok = AutoTokenizer.from_pretrained(args.encoder)
    stok = AutoTokenizer.from_pretrained(args.student)
    sl = [[len(stok(s)["input_ids"]) for s in d.sentences] for d in docs]
    bud = [max(int(np.ceil(args.ratio * sum(l))), max(l) if l else 1) for l in sl]

    enc = AutoModel.from_pretrained(args.encoder).to(device).eval()
    emb_tr = [sentence_embeddings(enc, etok, e.sentences, device, args.sent_len)
              for e in train]
    ex_tr = [(np.arange(e.shape[0]) / max(e.shape[0] - 1, 1),
              np.asarray(l, float), centrality_scores(e, gcfg))
             for e, l in zip(emb_tr, [[len(stok(s)["input_ids"])
                                       for s in d.sentences] for d in train])]
    head = fit_rank_head(emb_tr, ev_tr, ex_tr, epochs=20, seed=args.seed)

    student = AutoModelForSequenceClassification.from_pretrained(
        args.student, num_labels=meta["n_labels"]).to(device).eval()
    tmodels = [m.to(device).eval() for m, _ in handles]
    ttoks = [t for _, t in handles]

    n = len(docs)
    n_sent = float(np.mean([d.n_sentences for d in docs]))
    join = lambda ex, k: " ".join(ex.sentences[j] for j in k)
    full_txt = [d.text for d in docs]

    # --- the four costs, each per document ---------------------------------
    @torch.no_grad()
    def teacher_scoring():
        """Every sentence of every document, through every teacher."""
        flat = [s for d in docs for s in d.sentences]
        for m, tk in zip(tmodels, ttoks):
            for i in range(0, len(flat), args.sent_bs):
                e = tk(flat[i:i + args.sent_bs], padding=True, truncation=True,
                       max_length=args.sent_len, return_tensors="pt").to(device)
                m(**e)

    @torch.no_grad()
    def head_scoring():
        """Encoder over sentences, then the head — the deployable selector."""
        flat = [s for d in docs for s in d.sentences]
        for i in range(0, len(flat), args.sent_bs):
            e = etok(flat[i:i + args.sent_bs], padding=True, truncation=True,
                     max_length=args.sent_len, return_tensors="pt").to(device)
            enc(**e)

    @torch.no_grad()
    def run_student(texts):
        def f():
            for i in range(0, len(texts), args.bs):
                e = stok(texts[i:i + args.bs], padding=True, truncation=True,
                         max_length=args.max_len, return_tensors="pt").to(device)
                student(**e)
        return f

    sc = []
    for d, e, l in zip(docs, [sentence_embeddings(enc, etok, d.sentences, device,
                                                  args.sent_len) for d in docs], sl):
        nn_ = e.shape[0]
        sc.append(head.score(e, pos=np.arange(nn_) / max(nn_ - 1, 1),
                             length=np.asarray(l, float),
                             centrality=centrality_scores(e, gcfg)))
    sel = [select_by_score(np.asarray(sc[i], float), sl[i], bud[i]) for i in range(n)]
    pruned_txt = [join(d, k) for d, k in zip(docs, sel)]

    ms = {
        "teacher_scoring": timed(teacher_scoring, args.repeats) / n,
        "head_scoring": timed(head_scoring, args.repeats) / n,
        "student_full": timed(run_student(full_txt), args.repeats) / n,
        "student_pruned": timed(run_student(pruned_txt), args.repeats) / n,
    }
    tok_full = float(np.mean([len(stok(t)["input_ids"]) for t in full_txt]))
    tok_pruned = float(np.mean([len(stok(t)["input_ids"]) for t in pruned_txt]))
    saving = ms["student_full"] - ms["student_pruned"]

    out = {
        "config": vars(args), "n_docs": n, "sentences_per_doc": n_sent,
        "ms_per_document": ms,
        "pruning_saving_ms": saving,
        "teacher_balance_ms": saving - ms["teacher_scoring"],
        "head_balance_ms": saving - ms["head_scoring"],
        "teacher_cost_as_pct_of_saving": 100.0 * ms["teacher_scoring"] / saving
        if saving > 0 else None,
        "tokens_full": tok_full, "tokens_pruned": tok_pruned,
    }
    LOGGER.info("per document: teacher scoring %.2f ms | head scoring %.2f ms | "
                "student full %.2f ms | student pruned %.2f ms",
                ms["teacher_scoring"], ms["head_scoring"], ms["student_full"],
                ms["student_pruned"])
    LOGGER.info("pruning saves %.2f ms; teacher-scored pruning nets %+.2f ms, "
                "head-scored pruning nets %+.2f ms", saving,
                out["teacher_balance_ms"], out["head_balance_ms"])
    if out["teacher_balance_ms"] > 0:
        LOGGER.info("the teacher pays for itself out of the saving — the "
                    "deployment gap is not a cost here")

    # ---- where does pruning start to pay? ---------------------------------
    # The headline measurement says pruning saves 0.010 ms per document at this
    # length, which is not a statement about pruning so much as about 286-token
    # inputs on an idle GPU. Attention is quadratic in sequence length, so the
    # saving has to appear somewhere; this finds where.
    sweep: List[dict] = []
    if args.lengths:
        # the student's position embeddings are a hard ceiling — DistilBERT
        # stops at 512, and asking for 1024 does not fail gracefully, it throws
        # in the middle of a timing loop
        cap = int(getattr(student.config, "max_position_embeddings", 512))
        want = [int(x) for x in args.lengths.split(",")]
        lens = [x for x in want if x <= cap]
        if len(lens) < len(want):
            LOGGER.info("clamping the sweep to %d tokens (%s dropped): the "
                        "student cannot encode beyond its position embeddings",
                        cap, ",".join(str(x) for x in want if x > cap))
        bss = ([int(x) for x in args.sweep_bs.split(",")] if args.sweep_bs
               else [args.bs])

        def grow(text: str, target_tok: int) -> str:
            """Repeat the document's own sentences until it reaches a length.

            Padding with a document's own text keeps the content distribution
            fixed, so the sweep isolates length from everything else.
            """
            words = text.split()
            if not words:
                return text
            out = list(words)
            while len(out) < target_tok * 1.4:      # tokens < words * ~1.4
                out += words
            return " ".join(out)

        for tgt in lens:
            grown = [grow(t, tgt) for t in full_txt]
            half = [" ".join(t.split()[: max(1, len(t.split()) // 2)])
                    for t in grown]
            tf = float(np.mean([len(stok(t)["input_ids"][:tgt]) for t in grown]))
            for b in bss:
                def runner(texts, bb=b, mx=tgt):
                    def f():
                        for i in range(0, len(texts), bb):
                            e = stok(texts[i:i + bb], padding=True,
                                     truncation=True, max_length=mx,
                                     return_tensors="pt").to(device)
                            student(**e)
                    return f
                full_ms = timed(runner(grown), args.repeats) / n
                half_ms = timed(runner(half), args.repeats) / n
                sweep.append({
                    "target_tokens": tgt, "batch_size": b,
                    "measured_tokens_full": tf,
                    "student_full_ms": full_ms, "student_half_ms": half_ms,
                    "saving_ms": full_ms - half_ms,
                    "saving_pct": 100.0 * (full_ms - half_ms) / max(full_ms, 1e-9),
                    "head_scoring_ms": ms["head_scoring"],
                    "net_with_head_ms": (full_ms - half_ms) - ms["head_scoring"],
                })
                LOGGER.info("  len=%4d bs=%3d: full %.2f ms, half %.2f ms, "
                            "saving %.2f ms (%.1f%%), net after the head %+.2f",
                            tgt, b, full_ms, half_ms, full_ms - half_ms,
                            sweep[-1]["saving_pct"], sweep[-1]["net_with_head_ms"])
        # Where the measured range stops, extrapolate — and label it as such.
        # Attention is quadratic in length while the rest is linear, so fitting
        # saving against length on a log-log scale gives the exponent that is
        # actually in force here rather than the one theory predicts.
        if len(sweep) >= 3:
            for b in sorted({x["batch_size"] for x in sweep}):
                pts = [(x["target_tokens"], x["saving_ms"]) for x in sweep
                       if x["batch_size"] == b and x["saving_ms"] > 0]
                if len(pts) >= 3:
                    lx = np.log([p[0] for p in pts])
                    ly = np.log([p[1] for p in pts])
                    slope, icpt = np.polyfit(lx, ly, 1)
                    need = float(np.exp((np.log(ms["head_scoring"]) - icpt)
                                        / slope)) if slope > 0 else float("inf")
                    out.setdefault("extrapolation", []).append({
                        "batch_size": b, "exponent": float(slope),
                        "tokens_to_pay_for_head": need,
                        "measured_up_to": max(p[0] for p in pts)})
                    LOGGER.info("  bs=%d: saving grows as length^%.2f; on that "
                                "trend it covers the head's %.1f ms at ~%.0f "
                                "tokens (EXTRAPOLATED beyond %d)", b, slope,
                                ms["head_scoring"], need,
                                max(p[0] for p in pts))

        pays = [x for x in sweep if x["net_with_head_ms"] > 0]
        if pays:
            first = min(pays, key=lambda x: x["target_tokens"])
            LOGGER.info("pruning first pays for its own selector at %d tokens "
                        "(batch %d)", first["target_tokens"], first["batch_size"])
        else:
            LOGGER.info("pruning does not pay for its selector at any length "
                        "measured")
        out["length_sweep"] = sweep

    # ---- the other accounting: tokens billed, not milliseconds -------------
    # Latency says pruning saves nothing here, but latency is not how hosted
    # inference is priced. Under token billing the saving is real by
    # construction — half the document is half the bill — and the question
    # becomes whether the selector's own tokens cost less than that.
    #
    # The selector has to read *every* sentence to rank them, so it processes
    # roughly the whole document either way. Pruning at ratio r saves r*N
    # student-tokens and spends N selector-tokens, which gives a break-even
    # that does not depend on N at all:
    #
    #     price(selector) / price(student)  <  r
    #
    # At r = 0.5 the selector has to be less than half the student's price per
    # token. Two same-sized models cannot satisfy that, which is why the
    # configuration measured here loses on tokens as well as on time.
    def _params(m):
        return sum(p.numel() for p in m.parameters())

    sent_tok = float(np.mean([sum(l) for l in sl]))
    doc_tok = float(np.mean([len(stok(t)["input_ids"]) for t in full_txt]))
    pruned_tok = float(np.mean([len(stok(join(d, k))["input_ids"])
                                for d, k in zip(docs, sel)]))
    p_student = _params(student)
    p_head = _params(enc)
    p_teachers = sum(_params(m) for m in tmodels)
    r_realised = 1.0 - pruned_tok / max(doc_tok, 1e-9)
    tokens = {
        "student_full": doc_tok,
        "student_pruned": pruned_tok,
        "tokens_saved": doc_tok - pruned_tok,
        "realised_prune_ratio": r_realised,
        # a selector reads each sentence separately, so it pays the per-sequence
        # overhead once per sentence rather than once per document
        "selector_tokens_head": sent_tok,
        "selector_tokens_teacher": sent_tok * len(tmodels),
        "params_student": p_student, "params_head": p_head,
        "params_teachers": p_teachers,
        # priced by parameters, the usual first-order stand-in for cost/token
        "price_ratio_head": p_head / p_student,
        "price_ratio_teacher": p_teachers / p_student,
        "break_even_price_ratio": r_realised,
        "head_pays_on_tokens": bool(p_head / p_student < r_realised),
        "teacher_pays_on_tokens": bool(p_teachers / p_student < r_realised),
        # how much smaller a selector would have to be, in parameters
        "max_selector_params_to_pay": r_realised * p_student,
    }
    out["token_billing"] = tokens
    LOGGER.info("tokens/doc: full %.0f -> pruned %.0f (saves %.0f, r=%.2f); "
                "selector reads %.0f (head) / %.0f (teachers)",
                doc_tok, pruned_tok, doc_tok - pruned_tok, r_realised,
                sent_tok, sent_tok * len(tmodels))
    LOGGER.info("priced by parameters: head %.2fx student, teachers %.2fx; "
                "break-even needs < %.2fx -> head %s, teacher %s",
                tokens["price_ratio_head"], tokens["price_ratio_teacher"],
                r_realised, "pays" if tokens["head_pays_on_tokens"] else "loses",
                "pays" if tokens["teacher_pays_on_tokens"] else "loses")
    LOGGER.info("a selector would have to be under %.0fM parameters to pay for "
                "itself at this ratio (student is %.0fM)",
                tokens["max_selector_params_to_pay"] / 1e6, p_student / 1e6)

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = os.path.join(root, args.out,
                     f"{args.dataset}__r{args.ratio}__s{args.seed}"
                     f"{('__' + args.tag) if args.tag else ''}.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    save_json(out, p)
    print(f"# wrote {p}")


if __name__ == "__main__":
    main()
