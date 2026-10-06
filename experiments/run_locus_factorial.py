"""Q3 — is it the targeting, or just the term?

§32-34 established that a consistency term on the **scorer** reduces harmful
transitions, and that its form does not matter. What those cells never asked is
whether the term needs to be *aimed*. They apply it to every training document.
The risk-targeting hypothesis says supervision should be concentrated on
documents whose selection is fragile and consequential; §31 tested that on the
student side and found nothing, but the student side is the wrong module — the
same reason a gate score could not help there.

So the honest re-test puts the gate where the intervention actually works. The
two axes are crossed rather than confounded:

    locus   : which module the pressure is applied to  (scorer, here)
    signal  : which documents receive it               (the arms below)

Student-side KD is held at one fixed random gate for every arm, so nothing in
the comparison moves except which documents the scorer's auxiliary term sees.

  ``aux_off``          no auxiliary term. The floor: what the pipeline does
                       untreated.
  ``aux_uniform``      auxiliary term on **every** document. This is what
                       §32-34 measured, restated here as an arm so the gated
                       arms have something to beat that is not just "off".
  ``aux_random``       auxiliary term on a random ``--gate-frac``. The control
                       that isolates targeting from dose: a risk gate that only
                       matches this has selected nothing.
  ``aux_C``            top fraction by consequence (how far the selected subset
                       moves under score perturbation).
  ``aux_QC``           top fraction by susceptibility x consequence, the
                       product the risk formulation actually proposes.
  ``aux_oracle``       the documents that a reference student **actually**
                       transitions harmfully on. No signal can beat the answer
                       key, so this bounds the whole targeting question at this
                       locus — the measurement §31 only ever made on the wrong
                       module.

Four outcomes, all publishable:

  * ``aux_uniform`` ~= ``aux_oracle``  -> targeting is unnecessary; apply the
    term to everything and drop the risk machinery entirely.
  * ``aux_oracle`` >> ``aux_random``, ``aux_QC`` ~= ``aux_random`` -> targeting
    has headroom but the proposed signal does not capture it.
  * ``aux_QC`` > ``aux_random`` -> the risk formulation is supported at the
    locus where it can act.
  * ``aux_QC`` ~= ``aux_C`` -> the susceptibility factor is inert, which is what
    the predictor comparison already suggested.

Primary endpoint is the harmful transition rate against the per-bit-width floor
from §29. Accuracy is secondary and judged against its own floor; the two are
never merged.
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
from cspkd.faqd import jvp_sensitivity, quant_delta              # noqa: E402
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

ARMS = ["aux_off", "aux_uniform", "aux_random", "aux_C", "aux_QC", "aux_oracle"]


def train_scorer_gated(encoder_id, docs, targets, tok, device, epochs, lr, bs,
                       max_len, max_sent, seed, bits, w_aux, aux_kind,
                       doc_gate):
    """Scorer with the consistency term applied only to gated documents.

    ``doc_gate`` is a bool mask over documents. ``None`` means every document
    (the uniform arm); an all-false mask means the term is off. The mean of the
    auxiliary term is taken over the gated rows only, so an arm that gates
    fewer documents does not get a quieter term as a side effect of its budget
    — the dose per selected document is held, and only the selection changes.
    """
    from transformers import AutoModel
    set_seed(seed)
    enc = AutoModel.from_pretrained(encoder_id, attn_implementation="eager")
    model = SentenceScorer(enc, dim=enc.config.hidden_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    order = np.arange(len(docs))
    gt = None if doc_gate is None else torch.from_numpy(np.asarray(doc_gate, bool))
    on = (doc_gate is None) or bool(np.any(doc_gate))

    for ep in range(epochs):
        rng.shuffle(order)
        model.train()
        tot, taux, ngated, nb = 0.0, 0.0, 0, 0
        for b0 in range(0, len(order), bs):
            b = order[b0:b0 + bs]
            ids, am, mask, tgt = collate_documents(
                [docs[i] for i in b], [targets[i] for i in b], tok, max_len,
                max_sent, device)
            s = score_batch(model, ids, am)
            neg = torch.finfo(s.dtype).min
            loss = -(F.softmax(tgt.masked_fill(~mask, neg), -1)
                     * F.log_softmax(s.masked_fill(~mask, neg), -1)).sum(-1).mean()
            if w_aux > 0 and on:
                m = (torch.ones(len(b), dtype=torch.bool) if gt is None
                     else gt[b])
                if bool(m.any()):
                    sel = m.to(device)
                    sq = score_batch(model, ids, am, bits=bits)
                    fn = (pairwise_rank_preservation if aux_kind == "rank"
                          else stability_mse)
                    a = fn(s[sel], sq[sel], mask[sel])
                    loss = loss + w_aux * a
                    taux += float(a); ngated += int(m.sum())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss); nb += 1
        LOGGER.info("  scorer epoch %d/%d loss=%.4f aux=%.4f on %d docs",
                    ep + 1, epochs, tot / max(nb, 1), taux / max(nb, 1), ngated)
    model.eval()
    return model


def out_path(args) -> str:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, args.out,
                        f"{args.dataset}__w{args.bits}__r{args.ratio}"
                        f"__g{args.gate_frac}__wa{args.w_aux}__{args.aux}"
                        f"__s{args.seed}"
                        f"{('__' + args.tag) if args.tag else ''}.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratio", type=float, default=0.3)
    ap.add_argument("--bits", type=int, default=3)
    ap.add_argument("--gate-frac", type=float, default=0.2,
                    help="fraction of training documents; <=0 sizes the gate to "
                         "the measured harmful count (pure oracle)")
    ap.add_argument("--w-aux", type=float, default=50.0)
    ap.add_argument("--aux", default="mse", choices=["mse", "rank"])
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
    ap.add_argument("--kd-frac", type=float, default=0.2,
                    help="student-side KD gate, held identical across arms")
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results/locus_factorial")
    ap.add_argument("--print-out", action="store_true")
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
    arms = [a.strip() for a in args.arms.split(",")]
    tids = [t.strip() for t in args.teachers.split(",")]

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
    n = len(train_ex)

    def enc_of(d):
        e = etok(d[: args.max_sent], padding=True, truncation=True,
                 max_length=args.sent_len, return_tensors="pt").to(device)
        return e["input_ids"], e["attention_mask"]

    pad = lambda s, m: (np.concatenate([s, np.full(m - len(s), s.min() - 1.0)])
                        if m > len(s) else s)

    @torch.no_grad()
    def scores(sc, sents, bits=None):
        out = []
        for d in sents:
            a = enc_of(d)
            v = (sc.forward_quant(*a, bits) if bits else sc(*a))
            out.append(pad(v.float().cpu().numpy().astype(np.float64), len(d)))
        return out

    # ---- the signals, computed from an untreated scorer ---------------------
    # Every gate is derived from the same baseline scorer, so the arms differ in
    # which documents they select and not in what they are looking at.
    base = train_scorer(args.encoder, S_tr, ev_tr, etok, device,
                        args.scorer_epochs, args.scorer_lr, args.scorer_bs,
                        args.sent_len, args.max_sent, args.seed)
    s_tr = scores(base, S_tr)
    sel_tr = [select_by_score(s_tr[i], L_tr[i], B_tr[i]) for i in range(n)]
    s_trq = scores(base, S_tr, bits=args.bits)
    sel_trq = [select_by_score(s_trq[i], L_tr[i], B_tr[i]) for i in range(n)]

    rng = np.random.default_rng(args.seed)
    C_tr = np.zeros(n)
    for _ in range(args.alts):
        alt = [select_by_score(s_tr[i] + rng.normal(size=len(s_tr[i]))
                               * (s_tr[i].std() or 1.0), L_tr[i], B_tr[i])
               for i in range(n)]
        C_tr += np.array([float(set(alt[i]) != set(sel_tr[i])) for i in range(n)])
    C_tr /= args.alts
    d0 = quant_delta(base, args.bits)
    Q_tr = np.array([float(np.abs(jvp_sensitivity(base, enc_of(d), d0)
                                  .float().cpu().numpy()).mean()) for d in S_tr])
    rk = lambda v: np.argsort(np.argsort(v)) / max(len(v) - 1, 1)
    QC_tr = rk(Q_tr) * rk(C_tr)

    # ---- the answer key, from a reference student ---------------------------
    kd_k = max(1, int(args.kd_frac * n))
    kd_gate = np.zeros(n, bool)
    kd_gate[rng.permutation(n)[:kd_k]] = True     # identical for every arm

    @torch.no_grad()
    def pred_on(model, tk, exs, sel):
        txt = [join(e, kk) for e, kk in zip(exs, sel)]
        out = []
        for i in range(0, len(txt), 32):
            e = tk(txt[i:i + 32], padding=True, truncation=True,
                   max_length=args.max_len, return_tensors="pt").to(device)
            out.append(model(**e).logits.float().argmax(-1).cpu().numpy())
        return np.concatenate(out)

    ref, rtok = train(args.student,
                      [join(e, kk) for e, kk in zip(train_ex, sel_tr)],
                      list(y_tr), ens_tr.probs.numpy(), kd_gate, ml,
                      meta["n_labels"], device, args.epochs, args.lr, args.bs,
                      args.max_len, args.seed)
    harm_tr = np.where((pred_on(ref, rtok, train_ex, sel_tr) == y_tr)
                       & (pred_on(ref, rtok, train_ex, sel_trq) != y_tr))[0]
    ref.to("cpu"); del ref
    torch.cuda.empty_cache()

    # A fixed fraction cannot be prevalence-matched across corpora: harmful
    # training documents run 1.2% at W4 and 4.6-16% at W2, and vary by dataset
    # within a width. `--gate-frac -1` sizes the gate to the measured count, so
    # the oracle arm is pure by construction and the budget is still identical
    # across arms, which is what the comparison needs.
    k = (max(1, len(harm_tr)) if args.gate_frac <= 0
         else max(1, int(args.gate_frac * n)))
    top = lambda v: np.argsort(-v)[:k]
    if len(harm_tr) >= k:
        orc = rng.choice(harm_tr, k, replace=False)
    else:
        rest = np.setdiff1d(np.arange(n), harm_tr)
        orc = np.concatenate([harm_tr,
                              rng.choice(rest, k - len(harm_tr), replace=False)])
    mk = lambda idx: np.isin(np.arange(n), idx)
    GATES = {
        "aux_off": np.zeros(n, bool),
        "aux_uniform": None,                       # every document
        "aux_random": mk(rng.permutation(n)[:k]),
        "aux_C": mk(top(C_tr)),
        "aux_QC": mk(top(QC_tr)),
        "aux_oracle": mk(orc.astype(int)),
    }
    purity = 100 * float(min(len(harm_tr), k) / k)
    overlap = {a: (100 * float(np.isin(np.where(GATES[a])[0], harm_tr).mean())
                   if GATES[a] is not None and GATES[a].any() else None)
               for a in ("aux_random", "aux_C", "aux_QC")}
    LOGGER.info("gate k=%d of %d, %d harmful train docs (oracle purity %.0f%%); "
                "hit rate on harmful: random %.1f%% C %.1f%% QxC %.1f%%",
                k, n, len(harm_tr), purity, overlap["aux_random"] or 0,
                overlap["aux_C"] or 0, overlap["aux_QC"] or 0)

    results: Dict[str, dict] = {}
    for arm in arms:
        t0 = time.time()
        LOGGER.info("[%s] aux on %s documents", arm,
                    "all" if GATES[arm] is None else int(GATES[arm].sum()))
        sc = (base if arm == "aux_off" else
              train_scorer_gated(args.encoder, S_tr, ev_tr, etok, device,
                                 args.scorer_epochs, args.scorer_lr,
                                 args.scorer_bs, args.sent_len, args.max_sent,
                                 args.seed, args.bits, args.w_aux, args.aux,
                                 GATES[arm]))
        mkS = lambda b: [select_by_score(x, L_te[i], B_te[i]) for i, x in
                         enumerate(scores(sc, S_te, bits=b))]
        sel_fp, sel_q = mkS(None), mkS(args.bits)
        a_tr = [select_by_score(x, L_tr[i], B_tr[i]) for i, x in
                enumerate(scores(sc, S_tr))]
        model, tk = train(args.student,
                          [join(e, kk) for e, kk in zip(train_ex, a_tr)],
                          list(y_tr), ens_tr.probs.numpy(), kd_gate, ml,
                          meta["n_labels"], device, args.epochs, args.lr,
                          args.bs, args.max_len, args.seed)
        ok_fp = pred_on(model, tk, test, sel_fp) == y_te
        ok_q = pred_on(model, tk, test, sel_q) == y_te
        results[arm] = {
            "aux_documents": (n if GATES[arm] is None else int(GATES[arm].sum())),
            "acc_fp_subset": 100 * float(ok_fp.mean()),
            f"acc_w{args.bits}_subset": 100 * float(ok_q.mean()),
            "harmful_transition_pct": 100 * float((ok_fp & ~ok_q).mean()),
            "helpful_transition_pct": 100 * float((~ok_fp & ok_q).mean()),
            "subset_moved_pct": 100 * float(np.mean(
                [set(a) != set(b) for a, b in zip(sel_fp, sel_q)])),
            "seconds": time.time() - t0,
        }
        LOGGER.info("  [%s] harmful %.2f%% | moved %.1f%% | acc W%d %.2f | "
                    "acc FP %.2f (%.0fs)", arm,
                    results[arm]["harmful_transition_pct"],
                    results[arm]["subset_moved_pct"], args.bits,
                    results[arm][f"acc_w{args.bits}_subset"],
                    results[arm]["acc_fp_subset"], time.time() - t0)
        if arm != "aux_off":
            sc.to("cpu"); del sc
        model.to("cpu"); del model
        torch.cuda.empty_cache()

    out = out_path(args)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_json({"config": vars(args), "gate_budget": k,
               "train_harmful_documents": int(len(harm_tr)),
               "oracle_purity_pct": purity,
               "gate_hit_rate_on_harmful_pct": overlap,
               "kd_documents": int(kd_gate.sum()),
               "arms": results}, out)
    print(f"# wrote {out}")


if __name__ == "__main__":
    main()
