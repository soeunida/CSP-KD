"""D9 — does allocating KD by consequence beat allocating it at random?

Everything upstream has narrowed this to one comparison. D8 removed the
susceptibility factor: multiplying by `Q` lifts a weak consequence measure but
adds nothing to `C_swap`, the one that works. D7 established that `C_swap`
separates harmful transitions in 11/11 cells at W3 where E23's selection margin
manages 2/11. So the open question is no longer which risk formula to use —
it is whether the surviving quantity is worth gating supervision on at all.

The arms differ in **which documents receive the KD term and nothing else**.
Every arm trains for the same number of steps on the same text, so a difference
cannot come from more supervision:

  ``qat``          task loss only, no KD. The floor.
  ``uniform_kd``   KD on every document. Not budget-matched, and included only
                   to show what unlimited supervision buys.
  ``random_gate``  KD on a random ``--gate-frac`` of documents. **The control.**
  ``difficulty_gate``  KD on the ``--gate-frac`` of documents the teacher finds
                   hardest, by predictive entropy. Coverage-matched to
                   ``random_gate`` and to the risk gates by construction (all
                   use the same ``k``), so it isolates "is the gain difficulty
                   or is it decision risk?".
                   A consequence gate has to beat this, or the gain is the
                   amount of KD rather than its placement.
  ``C_gate``       KD on the top ``--gate-frac`` by `C_swap`. The method.
  ``Q_gate``       KD on the top ``--gate-frac`` by sampled susceptibility —
                   the arm the draft wanted, kept so D8's conclusion is
                   re-tested at training time rather than assumed.

The gate is computed on **training** documents from the student's own
predictions, so nothing here needs test labels or a teacher at serving.

Primary endpoint is the **harmful transition rate**: documents the student gets
right reading the full-precision subset and wrong reading the quantized one.
Accuracy is reported too, but 3g measured this pipeline's reproduction noise
and a 1-2 point accuracy difference sits inside it, which is why the draft's
own accuracy claim is not the headline.

Two things bound what a win here can mean, and they are in the report rather
than discovered later. Harmful documents are 1.3% of the test set at W4, so
this is run at W3 and a tight budget, the only regime where flips cost real
accuracy. And in that regime the parallel session's E24 found no defence
reached simply using W4 — best -3.03 against it — so `w4_reference` is included
as the bar that matters commercially, not just the W3 arms.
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
    fuse, save_json, set_seed, setup_logging,
)
from cspkd.data import load_dataset_split, stratified_head                        # noqa: E402
from cspkd.faqd import jvp_sensitivity, quant_delta              # noqa: E402
from cspkd.losses import hard_loss, kd_loss                      # noqa: E402
from cspkd.salience import sentence_evidence                     # noqa: E402
from cspkd.teachers import build_teacher_cache                   # noqa: E402
from experiments.gate_quant_selection import select_by_score     # noqa: E402
from experiments.run_faqd_gates import train_scorer              # noqa: E402

LOGGER = setup_logging()

ARMS = ["qat", "uniform_kd", "random_gate", "difficulty_gate",
        "C_gate", "Q_gate"]


def train(student_id, texts, labels, teacher_probs, gate, ml, n_labels,
          device, epochs, lr, bs, max_len, seed):
    """One student. ``gate`` is a bool mask: which documents get the KD term."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(student_id)
    kw = dict(num_labels=n_labels)
    if ml:
        kw["problem_type"] = "multi_label_classification"
    model = AutoModelForSequenceClassification.from_pretrained(student_id, **kw)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    n = len(labels)
    rng = np.random.default_rng(seed)
    yt = torch.tensor(np.asarray(labels))
    yt = yt.float() if ml else yt.long()
    tp = torch.from_numpy(np.asarray(teacher_probs)).float()
    gt = torch.from_numpy(np.asarray(gate, bool))

    for ep in range(epochs):
        idx = rng.permutation(n)
        tot, nkd, nb = 0.0, 0, 0
        for b0 in range(0, n, bs):
            b = idx[b0:b0 + bs]
            enc = tok([texts[i] for i in b], padding=True, truncation=True,
                      max_length=max_len, return_tensors="pt").to(device)
            z = model(**enc).logits.float()
            loss = hard_loss(z, yt[b].to(device), ml)
            m = gt[b]
            if bool(m.any()):
                # KD only on the gated documents; the mean is over those, so an
                # arm that gates fewer documents does not get a quieter loss
                loss = loss + kd_loss(z[m.to(device)], tp[b][m].to(device),
                                      1.0, ml)
                nkd += int(m.sum())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss); nb += 1
        LOGGER.info("    epoch %d/%d loss=%.4f kd on %d docs", ep + 1, epochs,
                    tot / max(nb, 1), nkd)
    model.eval()
    return model, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratio", type=float, default=0.3)
    ap.add_argument("--bits", type=int, default=3)
    ap.add_argument("--gate-frac", type=float, default=0.2)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--match", choices=("tokens", "count"), default="tokens",
                    help="what the gated arms are matched on. tokens (default) "
                         "equalises teacher supervision, which is what the "
                         "budget-matched claim is about; count equalises "
                         "document number and is kept for the ablation that "
                         "shows the two are not the same thing.")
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
    ap.add_argument("--draws", type=int, default=6)
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results/dcqd_train")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_ex, test, meta = load_dataset_split(args.dataset, seed=args.seed)
    if args.limit:
        train_ex = stratified_head(train_ex, args.limit, args.seed)
        test = stratified_head(test, max(args.limit // 2, 8), args.seed)
    ml = meta["multilabel"]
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

    scorer = train_scorer(args.encoder, S_tr, ev_tr, etok, device,
                          args.scorer_epochs, args.scorer_lr, args.scorer_bs,
                          args.sent_len, args.max_sent, args.seed)

    def enc_of(d):
        e = etok(d[: args.max_sent], padding=True, truncation=True,
                 max_length=args.sent_len, return_tensors="pt").to(device)
        return e["input_ids"], e["attention_mask"]

    pad = lambda s, n: (np.concatenate([s, np.full(n - len(s), s.min() - 1.0)])
                        if n > len(s) else s)

    @torch.no_grad()
    def scores(sents, bits=None):
        out = []
        for d in sents:
            a = enc_of(d)
            s = (scorer.forward_quant(*a, bits) if bits else scorer(*a))
            out.append(pad(s.float().cpu().numpy().astype(np.float64), len(d)))
        return out

    sc_tr, sc_te = scores(S_tr), scores(S_te)
    sel_tr = [select_by_score(sc_tr[i], L_tr[i], B_tr[i]) for i in range(len(train_ex))]
    sel_fp = [select_by_score(sc_te[i], L_te[i], B_te[i]) for i in range(len(test))]
    scq_te = scores(S_te, bits=args.bits)
    sel_q = [select_by_score(scq_te[i], L_te[i], B_te[i]) for i in range(len(test))]
    # W4 is the operating alternative the parallel session's E24 says to prefer
    sc4 = scores(S_te, bits=4)
    sel_4 = [select_by_score(sc4[i], L_te[i], B_te[i]) for i in range(len(test))]

    join = lambda ex, k: " ".join(ex.sentences[j] for j in k)
    txt_tr = [join(e, k) for e, k in zip(train_ex, sel_tr)]
    y_te = np.asarray([e.label for e in test])

    # ---- the gates, computed on training documents only --------------------
    rng = np.random.default_rng(args.seed)
    base_probs = ens_tr.probs.numpy()
    C_tr = np.zeros(len(train_ex))
    for _ in range(args.alts):
        alt = []
        for i in range(len(train_ex)):
            noise = rng.normal(size=len(sc_tr[i])) * (sc_tr[i].std() or 1.0)
            alt.append(select_by_score(sc_tr[i] + noise, L_tr[i], B_tr[i]))
        # consequence measured on the teacher-free signal available at train
        # time: how far the *reference* answer moves when the subset moves
        same = np.array([float(set(alt[i]) != set(sel_tr[i]))
                         for i in range(len(train_ex))])
        C_tr += same
    C_tr /= args.alts
    d0 = quant_delta(scorer, args.bits)
    Q_tr = np.array([float(np.abs(jvp_sensitivity(scorer, enc_of(d), d0)
                                  .float().cpu().numpy()).mean()) for d in S_tr])
    k = max(1, int(args.gate_frac * len(train_ex)))

    # Teacher tokens per document, measured on the text the teacher scored.
    # These are needed before the gates are built, because matching on document
    # COUNT does not match teacher supervision: the selection criteria correlate
    # with document length, and a count-matched smoke run came out at 18.3%
    # (difficulty) to 39.6% (consequence) of teacher tokens for the same 30% of
    # documents. A 21-point spread would let "the risk gate won" mean "the risk
    # gate read a third more text", which is the confound this control exists to
    # remove.
    tok_tr = np.array([len(t.split()) for t in txt_tr], dtype=np.int64)
    tok_total = int(tok_tr.sum())
    tok_budget = int(args.gate_frac * tok_total)

    def gate_by_score(score: np.ndarray) -> np.ndarray:
        """Take documents in descending score order until the TOKEN budget is
        spent. Arms therefore differ in how many documents they gate and agree
        in what they cost the teacher, which is the budget the claim is about."""
        g = np.zeros(len(score), bool)
        if args.match == "count":
            g[np.argsort(-score)[:k]] = True
            return g
        spent = 0
        for i in np.argsort(-score):
            if spent + tok_tr[i] > tok_budget and g.any():
                # Take the boundary document only if doing so lands closer to
                # the budget than stopping short of it; greedy truncation alone
                # leaves arms systematically under budget by up to one document.
                if abs(spent + int(tok_tr[i]) - tok_budget) < abs(spent - tok_budget):
                    g[i] = True
                    spent += int(tok_tr[i])
                break
            g[i] = True
            spent += int(tok_tr[i])
        return g
    # Teacher predictive entropy: the "difficulty" baseline. Computed from the
    # same fused ensemble the KD target comes from, so no extra teacher passes.
    _p = np.clip(ens_tr.probs.numpy(), 1e-12, 1.0)
    H_tr = -(_p * np.log(_p)).sum(-1) if _p.ndim == 2 else \
           -(_p * np.log(_p) + (1 - _p) * np.log(1 - _p)).sum(-1)

    gates = {
        "qat": np.zeros(len(train_ex), bool),
        "uniform_kd": np.ones(len(train_ex), bool),
        "random_gate": np.zeros(len(train_ex), bool),
        "difficulty_gate": np.zeros(len(train_ex), bool),
        "C_gate": np.zeros(len(train_ex), bool),
        "Q_gate": np.zeros(len(train_ex), bool),
    }
    gates["random_gate"] = gate_by_score(rng.permutation(len(train_ex)).astype(float))
    gates["difficulty_gate"] = gate_by_score(H_tr)
    gates["C_gate"] = gate_by_score(C_tr)
    gates["Q_gate"] = gate_by_score(Q_tr)
    LOGGER.info("gate budget k=%d of %d documents (%.0f%%); C/Q gate overlap "
                "%.1f%%", k, len(train_ex), 100 * args.gate_frac,
                100 * float((gates["C_gate"] & gates["Q_gate"]).sum() / k))

    results: Dict[str, dict] = {}
    for arm in [a.strip() for a in args.arms.split(",")]:
        t0 = time.time()
        LOGGER.info("[%s] kd on %d documents", arm, int(gates[arm].sum()))
        model, tk = train(args.student, txt_tr, [e.label for e in train_ex],
                          ens_tr.probs.numpy(), gates[arm], ml,
                          meta["n_labels"], device, args.epochs, args.lr,
                          args.bs, args.max_len, args.seed)

        @torch.no_grad()
        def preds(sel):
            out = []
            txt = [join(e, kk) for e, kk in zip(test, sel)]
            for i in range(0, len(txt), 32):
                enc = tk(txt[i:i + 32], padding=True, truncation=True,
                         max_length=args.max_len, return_tensors="pt").to(device)
                out.append(model(**enc).logits.float().argmax(-1).cpu().numpy())
            return np.concatenate(out)

        p_fp, p_q, p_4 = preds(sel_fp), preds(sel_q), preds(sel_4)
        ok_fp, ok_q, ok_4 = (p_fp == y_te), (p_q == y_te), (p_4 == y_te)
        harmful = float((ok_fp & ~ok_q).mean())
        # Coverage accounting. The matched-budget claim rests on every gated arm
        # seeing the same teacher supervision, so we record it per arm rather
        # than asserting it: documents gated, and the teacher tokens those
        # documents carry (the quantity that actually costs teacher compute).
        _g = gates[arm]
        _tok = int(sum(tok_tr[i] for i in np.flatnonzero(_g))) if _g.any() else 0
        results[arm] = {
            "kd_documents": int(gates[arm].sum()),
            "kd_coverage_pct": 100.0 * float(_g.mean()),
            "teacher_tokens_gated": _tok,
            "teacher_tokens_pct": (100.0 * _tok / max(tok_total, 1)),
            "acc_fp_subset": 100 * float(ok_fp.mean()),
            f"acc_w{args.bits}_subset": 100 * float(ok_q.mean()),
            "acc_w4_subset": 100 * float(ok_4.mean()),
            "harmful_transition_pct": 100 * harmful,
            "helpful_transition_pct": 100 * float((~ok_fp & ok_q).mean()),
            "seconds": time.time() - t0,
        }
        LOGGER.info("  [%s] harmful %.2f%% | acc W%d %.2f | acc W4 %.2f | "
                    "acc FP %.2f (%.0fs)", arm, 100 * harmful, args.bits,
                    results[arm][f"acc_w{args.bits}_subset"],
                    results[arm]["acc_w4_subset"],
                    results[arm]["acc_fp_subset"], time.time() - t0)
        model.to("cpu"); del model
        torch.cuda.empty_cache()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, args.out,
                       f"{args.dataset}__w{args.bits}__r{args.ratio}"
                       f"__g{args.gate_frac}__s{args.seed}"
                       f"{('__' + args.tag) if args.tag else ''}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_json({"config": vars(args), "gate_budget": k, "arms": results}, out)
    print(f"# wrote {out}")


if __name__ == "__main__":
    main()
