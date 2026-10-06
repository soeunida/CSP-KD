"""Q1 — is the gate the weak part, or is the intervention in the wrong place?

§31 found `C_gate` within 6% of the reproduction floor of `random_gate`, and
§30 found consequence scoring only 0.61-0.66 AUROC against harmful transitions.
The obvious reading is that the gate needs a better score. Reading the pipeline
says otherwise, and this script tests which reading is right.

The causal chain that produces a harmful transition is:

    scorer quantized -> sentence ranking moves -> student reads other text
                     -> student answers wrong

`run_dcqd_train.py` trains the **scorer once, before the arm loop**, so every
arm shares it and the FP and quantized test subsets are byte-identical across
arms. The only thing an arm changes is the student classifier, via a KD term on
a gated subset of documents. The module that gets quantized is never trained,
and the module that gets trained is never quantized. If that is the binding
constraint then no gate score can help, because the ceiling is not set by the
score.

Two arms separate the explanations, both against the same control:

  ``random_gate``      KD on a random ``--gate-frac`` of documents. The control.
  ``C_gate``           KD on the top fraction by consequence. Re-run here rather
                       than cited, so the comparison is inside one harness.
  ``oracle_gate``      KD on the documents that a reference student **actually**
                       transitions harmfully on, measured on training documents
                       with training labels. A gate score cannot beat this. If
                       this lands on the control, document-level KD gating is
                       dead independently of how the documents are chosen, and
                       improving the score is wasted effort.
  ``scorer_rankstab``  Moves the intervention onto the quantized module: the
                       scorer is trained with a rank-preservation term between
                       its FP and its fake-quantized scores. Student-side KD is
                       the *same random gate* as the control, so the only
                       difference from ``random_gate`` is where the training
                       pressure is applied.

  ``scorer_stabmse``   The same auxiliary term in the same place, asking the
                       quantized branch to match the FP scores **value for
                       value** instead of keeping their order. This is the
                       control that says which property does the work. If it
                       matches ``scorer_rankstab``, the finding is "an auxiliary
                       quantization term" and the ranking form is incidental;
                       if it does not, the form is the finding.

``oracle_gate`` answers "is a better score worth chasing"; ``scorer_rankstab``
answers "is there a lever at all"; ``scorer_stabmse`` answers "is it this lever
or any lever". They can all fail, and that is a result: it closes the branch
rather than leaving it open on an untested excuse.

Primary endpoint is the harmful transition rate, against the 1.47 pp floor from
§29 — not accuracy, whose floor of 2.17 points is wider than any effect seen
here.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cspkd import (                                              # noqa: E402
    fuse, save_json, set_seed, setup_logging,
)
from cspkd.data import load_dataset_split                        # noqa: E402
from cspkd.losses import hard_loss, kd_loss                      # noqa: E402
from cspkd.qacd import (                                         # noqa: E402
    SentenceScorer, collate_documents, pairwise_rank_preservation, score_batch,
    stability_mse,
)
from cspkd.salience import sentence_evidence                     # noqa: E402
from cspkd.teachers import build_teacher_cache                   # noqa: E402
from experiments.gate_quant_selection import select_by_score     # noqa: E402
from experiments.run_dcqd_train import train                     # noqa: E402
from experiments.run_faqd_gates import train_scorer              # noqa: E402

LOGGER = setup_logging()

ARMS = ["random_gate", "C_gate", "oracle_gate", "scorer_rankstab"]
# `scorer_stabmse` is the control that isolates *which property* of the
# auxiliary term does the work. It sits in exactly the same place, on top of
# the same primary listwise loss, and differs only in what it asks of the
# quantized branch: match the full-precision scores value-for-value, rather
# than keep their order. If it works as well, the result is "any auxiliary
# quantization term", not "rank preservation"; §12's failure would then be
# fully explained by standalone-ness and the form would be incidental.
ARMS += ["scorer_stabmse"]
AUX_OF = {"scorer_rankstab": "rank", "scorer_stabmse": "mse"}


def train_scorer_stable(encoder_id, docs, targets, tok, device, epochs, lr, bs,
                        max_len, max_sent, seed, bits, w_rank, aux="rank"):
    """`train_scorer` plus a term tying the quantized ranking to the FP one.

    Identical to the baseline scorer when ``w_rank == 0``; the extra term is a
    second forward pass through the same weights under fake quantization, so
    the gradient reaches the encoder through the straight-through estimator.
    """
    from transformers import AutoModel
    set_seed(seed)
    enc = AutoModel.from_pretrained(encoder_id, attn_implementation="eager")
    model = SentenceScorer(enc, dim=enc.config.hidden_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    order = np.arange(len(docs))
    for ep in range(epochs):
        rng.shuffle(order)
        model.train()
        tot, trk, nb = 0.0, 0.0, 0
        for b0 in range(0, len(order), bs):
            b = order[b0:b0 + bs]
            ids, am, mask, tgt = collate_documents(
                [docs[i] for i in b], [targets[i] for i in b], tok, max_len,
                max_sent, device)
            s = score_batch(model, ids, am)
            neg = torch.finfo(s.dtype).min
            loss = -(F.softmax(tgt.masked_fill(~mask, neg), -1)
                     * F.log_softmax(s.masked_fill(~mask, neg), -1)).sum(-1).mean()
            if w_rank > 0:
                sq = score_batch(model, ids, am, bits=bits)
                rk = (pairwise_rank_preservation(s, sq, mask) if aux == "rank"
                      else stability_mse(s, sq, mask))
                loss = loss + w_rank * rk
                trk += float(rk)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss); nb += 1
        LOGGER.info("  stable scorer (%s) epoch %d/%d loss=%.4f aux=%.4f", aux,
                    ep + 1, epochs, tot / max(nb, 1), trk / max(nb, 1))
    model.eval()
    return model


def out_path(args) -> str:
    """The single definition of where a cell's result goes.

    The queue used to recompute this in bash, which meant every new knob that
    changed the filename had to be mirrored there. Twice it was not, and cells
    were silently skipped as "already done" because a differently-configured
    run had claimed the name. `--print-out` lets the runner ask instead of
    guess.
    """
    arms = [a.strip() for a in args.arms.split(",")]
    auxes = sorted({AUX_OF[a] for a in arms if a in AUX_OF})
    atag = "" if auxes in ([], ["rank"]) else "__" + "-".join(auxes)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, args.out,
                        f"{args.dataset}__w{args.bits}__r{args.ratio}"
                        f"__g{args.gate_frac}__wr{args.w_rank}{atag}"
                        f"__s{args.seed}"
                        f"{('__' + args.tag) if args.tag else ''}.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratio", type=float, default=0.3)
    ap.add_argument("--bits", type=int, default=3)
    ap.add_argument("--gate-frac", type=float, default=0.2)
    ap.add_argument("--w-rank", type=float, default=1.0)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--teachers", default="bert-base-uncased,roberta-base")
    ap.add_argument("--scorer-epochs", type=int, default=3)
    ap.add_argument("--scorer-lr", type=float, default=2e-5)
    ap.add_argument("--scorer-bs", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--teacher-epochs", type=int, default=3)
    ap.add_argument("--teacher-pool-mult", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--sent-len", type=int, default=64)
    ap.add_argument("--max-sent", type=int, default=16)
    ap.add_argument("--alts", type=int, default=6)
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results/gate_ceiling")
    ap.add_argument("--print-out", action="store_true",
                    help="print the result path this configuration writes, and exit")
    args = ap.parse_args()
    if args.print_out:
        print(out_path(args))
        return

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_ex, test, meta = load_dataset_split(args.dataset, seed=args.seed)
    if args.limit:
        train_ex, test = train_ex[: args.limit], test[: max(args.limit // 2, 8)]
    ml = meta["multilabel"]
    tids = [t.strip() for t in args.teachers.split(",")]
    arms = [a.strip() for a in args.arms.split(",")]

    if args.teacher_pool_mult > 1:
        big, _, _ = load_dataset_split(args.dataset, seed=args.seed + 1000)
        pool = train_ex + big[: (args.teacher_pool_mult - 1) * len(train_ex)]
    else:
        pool = train_ex
    ctr, handles = build_teacher_cache(tids, pool, train_ex, meta["n_labels"],
                                       device, ml, epochs=args.teacher_epochs,
                                       max_len=args.max_len, seed=args.seed,
                                       with_sentence_logits=True)
    for m, _ in handles:
        m.to("cpu")
    torch.cuda.empty_cache()
    ens_tr = fuse(torch.from_numpy(ctr.logits).float(), tau=1.0, multilabel=ml)
    ev_tr = []
    for i in range(len(train_ex)):
        w = ens_tr.weights[i].numpy()
        fused = np.tensordot(w, ctr.sent_logits[i], axes=(0, 0))
        ev_tr.append(sentence_evidence(fused, ens_tr.probs[i].numpy(), multilabel=ml))
    LOGGER.info("teachers ready")

    from transformers import AutoTokenizer
    etok = AutoTokenizer.from_pretrained(args.encoder)
    stok = AutoTokenizer.from_pretrained(args.student)
    S_tr = [list(e.sentences) for e in train_ex]
    S_te = [list(e.sentences) for e in test]
    L_tr = [[len(stok(s)["input_ids"]) for s in d] for d in S_tr]
    L_te = [[len(stok(s)["input_ids"]) for s in d] for d in S_te]
    bud = lambda L: [max(int(np.ceil(args.ratio * sum(l))), max(l) if l else 1)
                     for l in L]
    B_tr, B_te = bud(L_tr), bud(L_te)
    join = lambda ex, k: " ".join(ex.sentences[j] for j in k)
    y_tr = np.asarray([e.label for e in train_ex])
    y_te = np.asarray([e.label for e in test])

    # ---- the two scorers ---------------------------------------------------
    scorers = {"fp": train_scorer(args.encoder, S_tr, ev_tr, etok, device,
                                  args.scorer_epochs, args.scorer_lr,
                                  args.scorer_bs, args.sent_len, args.max_sent,
                                  args.seed)}
    for arm, aux in AUX_OF.items():
        if arm in arms:
            scorers[aux] = train_scorer_stable(
                args.encoder, S_tr, ev_tr, etok, device, args.scorer_epochs,
                args.scorer_lr, args.scorer_bs, args.sent_len, args.max_sent,
                args.seed, args.bits, args.w_rank, aux=aux)

    def enc_of(d):
        e = etok(d[: args.max_sent], padding=True, truncation=True,
                 max_length=args.sent_len, return_tensors="pt").to(device)
        return e["input_ids"], e["attention_mask"]

    pad = lambda s, n: (np.concatenate([s, np.full(n - len(s), s.min() - 1.0)])
                        if n > len(s) else s)

    @torch.no_grad()
    def scores(sc, sents, bits=None):
        out = []
        for d in sents:
            a = enc_of(d)
            s = (sc.forward_quant(*a, bits) if bits else sc(*a))
            out.append(pad(s.float().cpu().numpy().astype(np.float64), len(d)))
        return out

    def selections(key):
        """Every subset this scorer induces: train, test-FP, test-Wb, test-W4."""
        sc = scorers[key]
        s_tr = scores(sc, S_tr)
        sel_tr = [select_by_score(s_tr[i], L_tr[i], B_tr[i])
                  for i in range(len(train_ex))]
        s_trq = scores(sc, S_tr, bits=args.bits)
        sel_trq = [select_by_score(s_trq[i], L_tr[i], B_tr[i])
                   for i in range(len(train_ex))]
        mk = lambda b: [select_by_score(x, L_te[i], B_te[i]) for i, x in
                        enumerate(scores(sc, S_te, bits=b))]
        return dict(s_tr=s_tr, sel_tr=sel_tr, sel_trq=sel_trq,
                    sel_fp=mk(None), sel_q=mk(args.bits), sel_4=mk(4))

    SEL = {k: selections(k) for k in scorers}

    # ---- the gates, on training documents only -----------------------------
    rng = np.random.default_rng(args.seed)
    n = len(train_ex)
    k = max(1, int(args.gate_frac * n))
    s_tr = SEL["fp"]["s_tr"]
    sel_tr = SEL["fp"]["sel_tr"]
    C_tr = np.zeros(n)
    for _ in range(args.alts):
        alt = [select_by_score(s_tr[i] + rng.normal(size=len(s_tr[i]))
                               * (s_tr[i].std() or 1.0), L_tr[i], B_tr[i])
               for i in range(n)]
        C_tr += np.array([float(set(alt[i]) != set(sel_tr[i])) for i in range(n)])
    C_tr /= args.alts

    gates = {a: np.zeros(n, bool) for a in arms}
    rand_mask = np.zeros(n, bool)
    rand_mask[rng.permutation(n)[:k]] = True
    for a in arms:
        if a == "random_gate":
            gates[a] = rand_mask.copy()
        elif a == "C_gate":
            gates[a][np.argsort(-C_tr)[:k]] = True
    for a in arms:
        if a in AUX_OF:            # scorer arms share the control's KD gate
            gates[a] = rand_mask.copy()

    # ---- the oracle gate needs a reference student to be wrong about --------
    oracle_stats = {}
    if "oracle_gate" in arms:
        ref, rtok = train(args.student, [join(e, kk) for e, kk in
                                         zip(train_ex, sel_tr)], list(y_tr),
                          ens_tr.probs.numpy(), np.zeros(n, bool), ml,
                          meta["n_labels"], device, args.epochs, args.lr,
                          args.bs, args.max_len, args.seed)

        @torch.no_grad()
        def pred_on(model, tk, exs, sel):
            txt = [join(e, kk) for e, kk in zip(exs, sel)]
            out = []
            for i in range(0, len(txt), 32):
                enc = tk(txt[i:i + 32], padding=True, truncation=True,
                         max_length=args.max_len, return_tensors="pt").to(device)
                out.append(model(**enc).logits.float().argmax(-1).cpu().numpy())
            return np.concatenate(out)

        rf = pred_on(ref, rtok, train_ex, sel_tr) == y_tr
        rq = pred_on(ref, rtok, train_ex, SEL["fp"]["sel_trq"]) == y_tr
        harm_tr = np.where(rf & ~rq)[0]
        ref.to("cpu"); del ref
        torch.cuda.empty_cache()
        # budget-match exactly: pad with random non-harmful, or subsample
        if len(harm_tr) >= k:
            chosen = rng.choice(harm_tr, k, replace=False)
        else:
            rest = np.setdiff1d(np.arange(n), harm_tr)
            chosen = np.concatenate(
                [harm_tr, rng.choice(rest, k - len(harm_tr), replace=False)])
        gates["oracle_gate"][chosen.astype(int)] = True
        oracle_stats = {
            "train_harmful_documents": int(len(harm_tr)),
            "gate_budget": int(k),
            "oracle_purity_pct": 100 * float(min(len(harm_tr), k) / k),
            "overlap_with_C_gate_pct": (
                100 * float((gates["oracle_gate"] & gates["C_gate"]).sum() / k)
                if "C_gate" in arms else None),
        }
        LOGGER.info("oracle gate: %d harmful train documents, budget %d "
                    "(purity %.0f%%)", len(harm_tr), k,
                    oracle_stats["oracle_purity_pct"])

    results: Dict[str, dict] = {}
    for arm in arms:
        t0 = time.time()
        key = AUX_OF.get(arm, "fp")
        S = SEL[key]
        txt_tr = [join(e, kk) for e, kk in zip(train_ex, S["sel_tr"])]
        LOGGER.info("[%s] scorer=%s, kd on %d documents", arm, key,
                    int(gates[arm].sum()))
        model, tk = train(args.student, txt_tr, list(y_tr),
                          ens_tr.probs.numpy(), gates[arm], ml,
                          meta["n_labels"], device, args.epochs, args.lr,
                          args.bs, args.max_len, args.seed)

        @torch.no_grad()
        def preds(sel):
            txt = [join(e, kk) for e, kk in zip(test, sel)]
            out = []
            for i in range(0, len(txt), 32):
                enc = tk(txt[i:i + 32], padding=True, truncation=True,
                         max_length=args.max_len, return_tensors="pt").to(device)
                out.append(model(**enc).logits.float().argmax(-1).cpu().numpy())
            return np.concatenate(out)

        ok_fp = preds(S["sel_fp"]) == y_te
        ok_q = preds(S["sel_q"]) == y_te
        ok_4 = preds(S["sel_4"]) == y_te
        # how far the quantized subset moves, independent of the classifier
        moved = float(np.mean([set(a) != set(b) for a, b in
                               zip(S["sel_fp"], S["sel_q"])]))
        results[arm] = {
            "scorer": key,
            "kd_documents": int(gates[arm].sum()),
            "acc_fp_subset": 100 * float(ok_fp.mean()),
            f"acc_w{args.bits}_subset": 100 * float(ok_q.mean()),
            "acc_w4_subset": 100 * float(ok_4.mean()),
            "harmful_transition_pct": 100 * float((ok_fp & ~ok_q).mean()),
            "helpful_transition_pct": 100 * float((~ok_fp & ok_q).mean()),
            "subset_moved_pct": 100 * moved,
            "seconds": time.time() - t0,
        }
        LOGGER.info("  [%s] harmful %.2f%% | subset moved %.1f%% | acc W%d "
                    "%.2f | acc FP %.2f (%.0fs)", arm,
                    results[arm]["harmful_transition_pct"], 100 * moved,
                    args.bits, results[arm][f"acc_w{args.bits}_subset"],
                    results[arm]["acc_fp_subset"], time.time() - t0)
        model.to("cpu"); del model
        torch.cuda.empty_cache()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = out_path(args)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_json({"config": vars(args), "gate_budget": k,
               "oracle": oracle_stats, "arms": results}, out)
    print(f"# wrote {out}")


if __name__ == "__main__":
    main()
