"""QACD: does supervising the *quantized* student preserve the teacher's
sentence importance?

The problem this tests was measured earlier in this project and is real: at a
matched token budget, INT4 selection keeps only 49.2% of the FP32 subsets and
INT3 only 24.0%. Distillation teaches the student which sentences matter and
quantization then reshuffles the answer.

What is not yet established — and this runner is written so it can come out
either way — is whether the reshuffled subset is a *worse* subset. The earlier
accuracy gate found no cost at ratio 0.5 (±0.40, within noise). Two readings
are possible: selection preservation is worthless, or ratio 0.5 leaves so much
text in place that no selection rule can distinguish itself. So accuracy is
measured at a tight budget too, where dropping the right sentence has somewhere
to show up.

Arms, all reading the same teacher counterfactual (leave-one-out) importance:

  ``fp_kd``       teacher -> FP student only. What standard KD does today, and
                  the baseline QACD has to beat.
  ``stability``   ``fp_kd`` plus a value-matching penalty pulling the quantized
                  scores onto the FP scores. This is the obvious fix and the
                  one the draft claims does not work; included as a control so
                  that claim is measured rather than asserted.
  ``qacd_norank`` teacher supervises the quantized student directly, no ranking
                  term. Isolates how much comes from dual supervision alone.
  ``qacd``        full method: dual supervision + pairwise rank preservation.

Reported per arm and bit-width:

  * ``tau_teacher``   Kendall tau between the student's scores and the teacher's
                      counterfactual importance — the quantity the method
                      claims to protect;
  * ``exact_match``   FP-vs-quantized selected-subset agreement at a matched
                      token budget — the symptom the draft opens with;
  * ``accuracy``      a student trained on FP-selected text, evaluated on
                      quantized-selected text, i.e. the price in the unit the
                      paper cares about.

Usage::

    python experiments/run_qacd.py --dataset imdb --ratio 0.25 --seed 42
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
    GraphConfig, fuse, prune_document, save_json, set_seed, setup_logging,
)
from cspkd.data import load_dataset_split, stratified_head                        # noqa: E402
from cspkd.losses import LossConfig                              # noqa: E402
from cspkd.qacd import (                                         # noqa: E402
    QACDConfig, SentenceScorer, collate_documents, qacd_loss, score_batch,
)
from cspkd.teachers import build_teacher_cache                   # noqa: E402
from cspkd.trainer import TrainSpec, evaluate, train_arm         # noqa: E402
from experiments.gate_quant_selection import (                   # noqa: E402
    kendall_tau, select_by_score,
)
from experiments.run_counterfactual_target import (              # noqa: E402
    counterfactual_scores,
)

LOGGER = setup_logging()

ARMS: Dict[str, QACDConfig] = {
    "fp_kd":       QACDConfig(w_cf_fp=1.0, w_cf_q=0.0, w_rank=0.0, w_stab=0.0),
    "stability":   QACDConfig(w_cf_fp=1.0, w_cf_q=0.0, w_rank=0.0, w_stab=1.0),
    "qacd_norank": QACDConfig(w_cf_fp=1.0, w_cf_q=1.0, w_rank=0.0, w_stab=0.0),
    "qacd":        QACDConfig(w_cf_fp=1.0, w_cf_q=1.0, w_rank=1.0, w_stab=0.0),
}


def train_scorer(encoder_id, docs, targets, tok, cfg: QACDConfig, device,
                 epochs, lr, bs, max_len, max_sent, seed, curriculum=None):
    """Train the sentence scorer under this arm's supervision.

    ``curriculum`` anneals the training-time bit-width across epochs (e.g.
    8 -> 4 -> 3). The motivation is that INT3 scores start far from anything
    useful, so asking the scorer to match the teacher there from step one is a
    harder optimisation than walking it down; whether that actually helps is
    what Q9 measures.
    """
    from transformers import AutoModel
    set_seed(seed)
    enc = AutoModel.from_pretrained(encoder_id)
    model = SentenceScorer(enc, dim=enc.config.hidden_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    order = np.arange(len(docs))
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        if curriculum:
            cfg.bits = curriculum[min(ep * len(curriculum) // max(epochs, 1),
                                      len(curriculum) - 1)]
        rng.shuffle(order)
        model.train()
        tot, nb, last = 0.0, 0, {}
        for b0 in range(0, len(order), bs):
            b = order[b0:b0 + bs]
            ids, am, mask, tgt = collate_documents(
                [docs[i] for i in b], [targets[i] for i in b], tok, max_len,
                max_sent, device)
            fp = score_batch(model, ids, am)
            # the quantized branch is only built when an arm needs it, so the
            # baseline is not paying for a forward it never uses
            q = (score_batch(model, ids, am, bits=cfg.bits)
                 if (cfg.w_cf_q or cfg.w_rank or cfg.w_stab) else fp)
            loss, parts = qacd_loss(fp, q, tgt, mask, cfg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss); nb += 1; last = parts
        LOGGER.info("    epoch %d/%d bits=%d loss=%.4f %s", ep + 1, epochs,
                    cfg.bits, tot / max(nb, 1),
                    " ".join(f"{k}={v:.4f}" for k, v in last.items()))
    model.eval()
    return model


@torch.no_grad()
def score_documents(model, docs, tok, device, max_len, max_sent, bits=None,
                    bs=8) -> List[np.ndarray]:
    out: List[np.ndarray] = []
    for b0 in range(0, len(docs), bs):
        chunk = docs[b0:b0 + bs]
        ids, am, mask, _ = collate_documents(
            chunk, [np.zeros(len(d), np.float32) for d in chunk], tok, max_len,
            max_sent, device)
        s = score_batch(model, ids, am, bits=bits).float().cpu().numpy()
        m = mask.cpu().numpy()
        for i, d in enumerate(chunk):
            v = s[i][m[i]]
            # sentences past max_sent were never scored; rank them last
            if len(d) > len(v):
                v = np.concatenate([v, np.full(len(d) - len(v), v.min() - 1.0)])
            out.append(v.astype(np.float64))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratio", type=float, default=0.25)
    ap.add_argument("--bits", default="8,4,3")
    ap.add_argument("--train-bits", type=int, default=4)
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--teachers", default="bert-base-uncased,roberta-base")
    ap.add_argument("--arms", default="fp_kd,stability,qacd_norank,qacd")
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
    ap.add_argument("--bit-curriculum", default="",
                    help="Q9: anneal training bits across epochs, e.g. 8,4,3")
    ap.add_argument("--tag", default="", help="suffix for the result filename")
    ap.add_argument("--limit", type=int, default=0, help="smoke: cap documents")
    ap.add_argument("--out", default="results/qacd")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, test, meta = load_dataset_split(args.dataset, seed=args.seed)
    ml = meta["multilabel"]
    if args.limit:
        train = stratified_head(train, args.limit, args.seed)
        test = stratified_head(test, max(args.limit // 2, 8), args.seed)
    tids = [t.strip() for t in args.teachers.split(",")]
    gcfg = GraphConfig()
    bit_list = [int(b) for b in args.bits.split(",")]

    # ---- teachers and the counterfactual target ---------------------------
    if args.teacher_pool_mult > 1:
        big, _, _ = load_dataset_split(args.dataset, seed=args.seed + 1000)
        pool = train + big[: (args.teacher_pool_mult - 1) * len(train)]
    else:
        pool = train
    ctr, handles = build_teacher_cache(tids, pool, train, meta["n_labels"],
                                       device, ml, epochs=args.teacher_epochs,
                                       max_len=args.max_len, seed=args.seed)
    cte, _ = build_teacher_cache(tids, pool, test, meta["n_labels"], device, ml,
                                 epochs=args.teacher_epochs,
                                 max_len=args.max_len, seed=args.seed,
                                 models=handles)
    ens_tr = fuse(torch.from_numpy(ctr.logits).float(), tau=1.0, multilabel=ml)
    ens_te = fuse(torch.from_numpy(cte.logits).float(), tau=1.0, multilabel=ml)
    for m, _ in handles:
        m.to(device)
    LOGGER.info("teachers ready; computing counterfactual importance")
    cf_tr = counterfactual_scores(train, handles,
                                  ens_tr.probs.numpy(), [e.label for e in train],
                                  device, ml, args.max_len, mode="kl",
                                  max_sent=args.max_sent)
    cf_te = counterfactual_scores(test, handles,
                                  ens_te.probs.numpy(), [e.label for e in test],
                                  device, ml, args.max_len, mode="kl",
                                  max_sent=args.max_sent)
    for m, _ in handles:
        m.to("cpu")
    torch.cuda.empty_cache()

    from transformers import AutoTokenizer
    etok = AutoTokenizer.from_pretrained(args.encoder)
    stok = AutoTokenizer.from_pretrained(args.student)
    sents_tr = [list(e.sentences) for e in train]
    sents_te = [list(e.sentences) for e in test]
    sl_tr = [[len(stok(s)["input_ids"]) for s in d] for d in sents_tr]
    sl_te = [[len(stok(s)["input_ids"]) for s in d] for d in sents_te]

    # the budget is fixed by CSP at this ratio, so every arm and every
    # bit-width reads the same amount of text and only the choice can differ
    def budgets(lens):
        # a share of the document's own tokens, so ratio means what it says.
        # Sizing the budget from the k longest sentences (an earlier version)
        # inflates it: central sentences are systematically long, and 0.25
        # ended up reading 48.7% of the text.
        return [max(int(np.ceil(args.ratio * sum(l))), max(l) if l else 1)
                for l in lens]
    bud_tr, bud_te = budgets(sl_tr), budgets(sl_te)

    tok_full = float(np.mean([len(stok(e.text)["input_ids"]) for e in test]))
    join = lambda ex, k: " ".join(ex.sentences[j] for j in k)
    results: Dict[str, dict] = {}

    for arm in [a.strip() for a in args.arms.split(",")]:
        cfg = ARMS[arm]
        cfg.bits = args.train_bits
        LOGGER.info("[%s] training sentence scorer", arm)
        t0 = time.time()
        curric = ([int(b) for b in args.bit_curriculum.split(",")]
                  if args.bit_curriculum and arm != "fp_kd" else None)
        scorer = train_scorer(args.encoder, sents_tr, cf_tr, etok, cfg, device,
                              args.scorer_epochs, args.scorer_lr, args.scorer_bs,
                              args.sent_len, args.max_sent, args.seed,
                              curriculum=curric)

        sc_fp_te = score_documents(scorer, sents_te, etok, device,
                                   args.sent_len, args.max_sent)
        sc_fp_tr = score_documents(scorer, sents_tr, etok, device,
                                   args.sent_len, args.max_sent)
        sel_fp_te = [select_by_score(sc_fp_te[i], sl_te[i], bud_te[i])
                     for i in range(len(test))]
        sel_fp_tr = [select_by_score(sc_fp_tr[i], sl_tr[i], bud_tr[i])
                     for i in range(len(train))]

        # one student, trained once on this arm's FP selection
        spec = TrainSpec(arm="csp_kd", epochs=args.epochs, lr=args.lr,
                         bs=args.bs, max_len=args.max_len, seed=args.seed)
        lcfg = LossConfig(multilabel=ml, prunediff_anchor="teacher_full")
        tr_txt = [join(e, k) for e, k in zip(train, sel_fp_tr)]
        student, stk, _ = train_arm(args.student, spec, train, tr_txt,
                                    ens_tr.probs.numpy(), ens_tr.entropy.numpy(),
                                    meta["n_labels"], device, ml, lcfg)

        rows: Dict[str, dict] = {}
        for bits in [None] + bit_list:
            sc = sc_fp_te if bits is None else score_documents(
                scorer, sents_te, etok, device, args.sent_len, args.max_sent,
                bits=bits)
            sel = [select_by_score(sc[i], sl_te[i], bud_te[i])
                   for i in range(len(test))]
            txt = [join(e, k) for e, k in zip(test, sel)]
            m = evaluate(student, stk, txt, [e.label for e in test], device, ml,
                         args.max_len)
            m.pop("probs", None)
            n = len(test)
            tau_t = float(np.mean([kendall_tau(sc[i][:len(cf_te[i])], cf_te[i])
                                   for i in range(n) if len(cf_te[i]) > 1]))
            exact = float(np.mean([set(sel[i]) == set(sel_fp_te[i])
                                   for i in range(n)]))
            jac = float(np.mean([len(set(sel[i]) & set(sel_fp_te[i])) /
                                 max(len(set(sel[i]) | set(sel_fp_te[i])), 1)
                                 for i in range(n)]))
            tp = float(np.mean([len(stok(t)["input_ids"]) for t in txt]))
            name = "fp32" if bits is None else f"int{bits}"
            rows[name] = {**m, "tau_teacher": tau_t,
                          "exact_match_vs_fp": 100.0 * exact,
                          "jaccard_vs_fp": jac, "tokens_test": tp,
                          "token_retention_pct": 100.0 * tp / max(tok_full, 1e-9)}
            LOGGER.info("  [%s] %-5s acc=%.2f tau_teacher=%.3f "
                        "exact-vs-fp=%.1f%% tok_ret=%.1f%%", arm, name,
                        100 * m["accuracy"], tau_t, 100 * exact,
                        rows[name]["token_retention_pct"])

        results[arm] = rows
        LOGGER.info("[%s] done in %.0fs", arm, time.time() - t0)
        scorer.to("cpu"); student.to("cpu")
        del scorer, student
        torch.cuda.empty_cache()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, args.out,
                       f"{args.dataset}__r{args.ratio}__s{args.seed}"
                       f"{('__' + args.tag) if args.tag else ''}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_json({"config": vars(args), "arms": results}, out)
    print(f"# wrote {out}")


if __name__ == "__main__":
    main()
