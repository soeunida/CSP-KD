"""G1 — now that the locus is known, does the intervention need targeting?

The parallel session settled two things this experiment depends on and does not
repeat. Its §32 showed that document-level gating of the *student's* KD term has
no effect to allocate: a gate holding the answer key — the documents that
actually transition harmfully — does not beat picking documents at random
(+0.105 pp, better in 2 of 9 cells). And it showed the intervention belongs on
the *scorer*: an auxiliary quantization-consistency term there beats the control
by 2.22 pp in 33 of 36 cells, past a 1.69 pp floor. Its §34 then showed the form
does not matter — value matching does as well as rank preservation — so the
simpler form is used here.

What neither session has run is the question those results make askable. The
scorer term is applied to **every** document. The D-CQD proposal is not just a
consistency term; it is a *risk-weighted* one, `mu(R)`, spent where the risk
is. Whether that weighting earns anything has never been tested, because until
the locus was known it was being tested in the module where nothing could work.

So the gate moves to where the effect lives, and every arm gets the same
student:

  ``uniform``      the auxiliary term on all documents — the parallel
                   session's arm, and the thing targeting has to beat
  ``random_gate``  the term on a random ``--gate-frac`` — the control that
                   separates "targeting" from "less of the term"
  ``C_gate``       on the top fraction by consequence
  ``QxC_gate``     on the top fraction by consequence x susceptibility
  ``oracle_gate``  on the documents a reference student actually transitions
                   harmfully on, found with training labels. It bounds the
                   whole scoring question again, this time in the module that
                   responds — if the answer key does not beat `uniform`, no
                   score will, and `mu(R)` is decoration.

Endpoint is the harmful transition rate, judged against the bit-width's own
reproduction floor. Accuracy is reported but not the claim; the parallel
session's §29 found transitions the more reproducible of the two.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cspkd import (                                              # noqa: E402
    fuse, save_json, set_seed, setup_logging,
)
from cspkd.data import load_dataset_split, stratified_head       # noqa: E402
from cspkd.losses import LossConfig                              # noqa: E402
from cspkd.qacd import SentenceScorer, collate_documents, score_batch  # noqa: E402
from cspkd.salience import sentence_evidence                     # noqa: E402
from cspkd.teachers import build_teacher_cache                   # noqa: E402
from cspkd.trainer import TrainSpec, train_arm                   # noqa: E402
from experiments.gate_quant_selection import select_by_score     # noqa: E402

LOGGER = setup_logging()
ARMS = ["uniform", "random_gate", "C_gate", "QxC_gate", "oracle_gate"]


def train_scorer_gated(encoder_id, docs, targets, tok, device, epochs, lr, bs,
                       max_len, max_sent, seed, bits, w_aux, gate):
    """Scorer trained on the evidence target, with the auxiliary term gated.

    ``gate`` is a boolean mask over documents. Where it is False the batch
    contributes only the primary listwise loss, so the arms differ in *where*
    the quantization-consistency pressure is applied and in nothing else.
    """
    from transformers import AutoModel
    set_seed(seed)
    enc = AutoModel.from_pretrained(encoder_id, attn_implementation="eager")
    model = SentenceScorer(enc, dim=enc.config.hidden_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    order = np.arange(len(docs))
    gt = np.asarray(gate, bool)

    for ep in range(epochs):
        rng.shuffle(order)
        model.train()
        tot, aux_n, nb = 0.0, 0, 0
        for b0 in range(0, len(order), bs):
            b = order[b0:b0 + bs]
            ids, am, mask, tgt = collate_documents(
                [docs[i] for i in b], [targets[i] for i in b], tok, max_len,
                max_sent, device)
            s = score_batch(model, ids, am)
            neg = torch.finfo(s.dtype).min
            loss = -(F.softmax(tgt.masked_fill(~mask, neg), -1)
                     * F.log_softmax(s.masked_fill(~mask, neg), -1)).sum(-1).mean()
            m = gt[b]
            if w_aux and m.any():
                q = score_batch(model, ids, am, bits=bits)
                sel = torch.from_numpy(m).to(device)
                d = ((q - s.detach()) ** 2) * mask
                per_doc = d.sum(-1) / mask.sum(-1).clamp_min(1)
                loss = loss + w_aux * per_doc[sel].mean()
                aux_n += int(m.sum())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss); nb += 1
        LOGGER.info("    epoch %d/%d loss=%.4f aux on %d docs", ep + 1, epochs,
                    tot / max(nb, 1), aux_n)
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratio", type=float, default=0.3)
    ap.add_argument("--bits", type=int, default=3)
    ap.add_argument("--w-aux", type=float, default=50.0,
                    help="the parallel session's interior optimum; its sweep "
                         "found 500 worse than 50, so this is not the maximum")
    ap.add_argument("--gate-frac", type=float, default=0.2)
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
    ap.add_argument("--out", default="results/locusgate")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, test, meta = load_dataset_split(args.dataset, seed=args.seed)
    if args.limit:
        train = stratified_head(train, args.limit, args.seed)
        test = stratified_head(test, max(args.limit // 2, 8), args.seed)
    ml = meta["multilabel"]
    tids = [t.strip() for t in args.teachers.split(",")]

    if args.teacher_pool_mult > 1:
        big, _, _ = load_dataset_split(args.dataset, seed=args.seed + 1000)
        pool = train + big[: (args.teacher_pool_mult - 1) * len(train)]
    else:
        pool = train
    ctr, handles = build_teacher_cache(tids, pool, train, meta["n_labels"],
                                       device, ml, epochs=args.teacher_epochs,
                                       max_len=args.max_len, seed=args.seed,
                                       with_sentence_logits=True)
    for m, _ in handles:
        m.to("cpu")
    torch.cuda.empty_cache()
    ens_tr = fuse(torch.from_numpy(ctr.logits).float(), tau=1.0, multilabel=ml)
    ev_tr = []
    for i in range(len(train)):
        w = ens_tr.weights[i].numpy()
        fused = np.tensordot(w, ctr.sent_logits[i], axes=(0, 0))
        ev_tr.append(sentence_evidence(fused, ens_tr.probs[i].numpy(), multilabel=ml))
    LOGGER.info("teachers ready")

    from transformers import AutoTokenizer
    etok = AutoTokenizer.from_pretrained(args.encoder)
    stok = AutoTokenizer.from_pretrained(args.student)
    S_tr = [list(e.sentences) for e in train]
    S_te = [list(e.sentences) for e in test]
    L_tr = [[len(stok(s)["input_ids"]) for s in d] for d in S_tr]
    L_te = [[len(stok(s)["input_ids"]) for s in d] for d in S_te]
    bud = lambda L: [max(int(np.ceil(args.ratio * sum(l))), max(l) if l else 1)
                     for l in L]
    B_tr, B_te = bud(L_tr), bud(L_te)
    join = lambda ex, k: " ".join(ex.sentences[j] for j in k)
    y_tr = np.asarray([e.label for e in train])
    y_te = np.asarray([e.label for e in test])

    # ---- a reference scorer and student, to build the gates ---------------
    ref = train_scorer_gated(args.encoder, S_tr, ev_tr, etok, device,
                             args.scorer_epochs, args.scorer_lr, args.scorer_bs,
                             args.sent_len, args.max_sent, args.seed, args.bits,
                             0.0, np.zeros(len(train), bool))

    pad = lambda s, n: (np.concatenate([s, np.full(n - len(s), s.min() - 1.0)])
                        if n > len(s) else s)

    @torch.no_grad()
    def scores(model, sents, bits=None):
        out = []
        for d in sents:
            e = etok(d[: args.max_sent], padding=True, truncation=True,
                     max_length=args.sent_len, return_tensors="pt").to(device)
            v = (model.forward_quant(e["input_ids"], e["attention_mask"], bits)
                 if bits else model(e["input_ids"], e["attention_mask"]))
            out.append(pad(v.float().cpu().numpy().astype(np.float64), len(d)))
        return out

    sc_tr = scores(ref, S_tr)
    sel_tr = [select_by_score(sc_tr[i], L_tr[i], B_tr[i]) for i in range(len(train))]
    spec = TrainSpec(arm="csp_kd", epochs=args.epochs, lr=args.lr, bs=args.bs,
                     max_len=args.max_len, seed=args.seed)
    lcfg = LossConfig(multilabel=ml, prunediff_anchor="teacher_full")
    ref_stu, ref_tok, _ = train_arm(args.student, spec, train,
                                    [join(e, k) for e, k in zip(train, sel_tr)],
                                    ens_tr.probs.numpy(), ens_tr.entropy.numpy(),
                                    meta["n_labels"], device, ml, lcfg)
    ref_stu.eval()

    @torch.no_grad()
    def preds(model, tk, texts, bs=32):
        out = []
        for i in range(0, len(texts), bs):
            e = tk(list(texts[i:i + bs]), padding=True, truncation=True,
                   max_length=args.max_len, return_tensors="pt").to(device)
            out.append(model(**e).logits.float().argmax(-1).cpu().numpy())
        return np.concatenate(out)

    # oracle gate: the training documents that actually transition harmfully
    scq_tr = scores(ref, S_tr, bits=args.bits)
    selq_tr = [select_by_score(scq_tr[i], L_tr[i], B_tr[i]) for i in range(len(train))]
    ok_fp = preds(ref_stu, ref_tok, [join(e, k) for e, k in zip(train, sel_tr)]) == y_tr
    ok_q = preds(ref_stu, ref_tok, [join(e, k) for e, k in zip(train, selq_tr)]) == y_tr
    harmful_tr = ok_fp & ~ok_q
    LOGGER.info("oracle gate: %d of %d training documents transition harmfully "
                "(%.1f%%)", int(harmful_tr.sum()), len(train),
                100 * harmful_tr.mean())
    ref_stu.to("cpu"); del ref_stu
    torch.cuda.empty_cache()

    # consequence and susceptibility, on training documents only
    rng = np.random.default_rng(args.seed)
    C_tr = np.zeros(len(train))
    for _ in range(args.alts):
        for i in range(len(train)):
            noise = rng.normal(size=len(sc_tr[i])) * (sc_tr[i].std() or 1.0)
            alt = select_by_score(sc_tr[i] + noise, L_tr[i], B_tr[i])
            C_tr[i] += float(set(alt) != set(sel_tr[i]))
    C_tr /= args.alts
    Q_tr = np.array([float(np.abs(scq_tr[i] - sc_tr[i]).mean())
                     for i in range(len(train))])
    nz = lambda v: (v - v.min()) / max(v.max() - v.min(), 1e-12)

    k = max(1, int(args.gate_frac * len(train)))
    gates = {
        "uniform": np.ones(len(train), bool),
        "random_gate": np.zeros(len(train), bool),
        "C_gate": np.zeros(len(train), bool),
        "QxC_gate": np.zeros(len(train), bool),
        "oracle_gate": np.zeros(len(train), bool),
    }
    gates["random_gate"][rng.permutation(len(train))[:k]] = True
    gates["C_gate"][np.argsort(-C_tr)[:k]] = True
    gates["QxC_gate"][np.argsort(-(nz(Q_tr) * nz(C_tr)))[:k]] = True
    oi = np.flatnonzero(harmful_tr)
    if len(oi) >= k:
        gates["oracle_gate"][rng.permutation(oi)[:k]] = True
    else:
        # fewer harmful documents than gate slots: take all of them and pad at
        # random, and record the purity, because a mostly-random gate reads as
        # a restatement of the control rather than as the answer key
        gates["oracle_gate"][oi] = True
        rest = np.setdiff1d(np.arange(len(train)), oi)
        gates["oracle_gate"][rng.permutation(rest)[:k - len(oi)]] = True
    purity = float(harmful_tr[gates["oracle_gate"]].mean())
    LOGGER.info("gate budget k=%d (%.0f%%); oracle purity %.2f; C/QxC overlap "
                "%.1f%%", k, 100 * args.gate_frac, purity,
                100 * (gates["C_gate"] & gates["QxC_gate"]).sum() / k)

    rows: Dict[str, dict] = {}
    for arm in [a.strip() for a in args.arms.split(",")]:
        t0 = time.time()
        LOGGER.info("[%s] auxiliary term on %d documents", arm,
                    int(gates[arm].sum()))
        sc = train_scorer_gated(args.encoder, S_tr, ev_tr, etok, device,
                                args.scorer_epochs, args.scorer_lr,
                                args.scorer_bs, args.sent_len, args.max_sent,
                                args.seed, args.bits, args.w_aux, gates[arm])
        a_tr, a_te = scores(sc, S_tr), scores(sc, S_te)
        q_te = scores(sc, S_te, bits=args.bits)
        s_tr = [select_by_score(a_tr[i], L_tr[i], B_tr[i]) for i in range(len(train))]
        s_fp = [select_by_score(a_te[i], L_te[i], B_te[i]) for i in range(len(test))]
        s_q = [select_by_score(q_te[i], L_te[i], B_te[i]) for i in range(len(test))]
        # the student is trained identically in every arm
        stu, tk, _ = train_arm(args.student, spec, train,
                               [join(e, kk) for e, kk in zip(train, s_tr)],
                               ens_tr.probs.numpy(), ens_tr.entropy.numpy(),
                               meta["n_labels"], device, ml, lcfg)
        stu.eval()
        p_fp = preds(stu, tk, [join(e, kk) for e, kk in zip(test, s_fp)]) == y_te
        p_q = preds(stu, tk, [join(e, kk) for e, kk in zip(test, s_q)]) == y_te
        moved = float(np.mean([set(s_q[i]) != set(s_fp[i]) for i in range(len(test))]))
        rows[arm] = {
            "aux_documents": int(gates[arm].sum()),
            "harmful_transition_pct": 100 * float((p_fp & ~p_q).mean()),
            "helpful_transition_pct": 100 * float((~p_fp & p_q).mean()),
            "subset_moved_pct": 100 * moved,
            "accuracy_fp": 100 * float(p_fp.mean()),
            f"accuracy_w{args.bits}": 100 * float(p_q.mean()),
            "seconds": time.time() - t0,
        }
        LOGGER.info("  [%s] harmful %.2f%% | subset moved %.1f%% | acc FP %.2f "
                    "| acc W%d %.2f (%.0fs)", arm,
                    rows[arm]["harmful_transition_pct"], 100 * moved,
                    rows[arm]["accuracy_fp"], args.bits,
                    rows[arm][f"accuracy_w{args.bits}"], time.time() - t0)
        stu.to("cpu"); sc.to("cpu"); del stu, sc
        torch.cuda.empty_cache()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = os.path.join(root, args.out,
                     f"{args.dataset}__w{args.bits}__r{args.ratio}"
                     f"__g{args.gate_frac}__wa{args.w_aux}__s{args.seed}"
                     f"{('__' + args.tag) if args.tag else ''}.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    save_json({"config": vars(args), "gate_budget": k,
               "oracle_purity": purity,
               "harmful_train_pct": 100 * float(harmful_tr.mean()),
               "arms": rows}, p)
    print(f"# wrote {p}")


if __name__ == "__main__":
    main()
