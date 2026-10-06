"""Gate 2: does the selection change quantization causes actually cost accuracy?

Gate 1 established that quantizing the sentence encoder changes *which*
sentences get selected — at INT4 only 49% of documents keep the same subset.
That is necessary for the proposed selection-preservation method but not
sufficient: a different subset is not automatically a worse one, and the
reproduction already showed centrality is a poor proxy for task evidence, so
scrambling its ranking may cost nothing.

This script prices the change in the unit the paper cares about. One student is
trained once on FP-selected text, then evaluated on test text selected by the
FP encoder and by each quantized encoder, at an identical token budget. The
accuracy difference is what a subset-consistency or ranking-margin loss would
be buying.

Two selectors are measured, because the answer can differ:

  ``centrality``  the draft's rule — the one Gate 1 measured;
  ``evidence``    the distilled evidence head, which ranks by task relevance
                  rather than typicality and may be more or less brittle.

Reading the result:
  * accuracy drop under quantized selection  -> selection fidelity has a price,
    and the proposed consistency/margin losses have something to protect;
  * no drop -> selection instability is harmless here, and the quantization
    axis reduces to ordinary prediction-fidelity QAKD.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cspkd import GraphConfig, prune_document, save_json, set_seed, setup_logging  # noqa: E402
from cspkd.data import load_dataset_split                        # noqa: E402
from cspkd.evidence_head import fit_rank_head                    # noqa: E402
from cspkd.graph import _pagerank, build_knn_graph               # noqa: E402
from cspkd.losses import LossConfig                              # noqa: E402
from cspkd.salience import sentence_evidence                     # noqa: E402
from cspkd.teachers import build_teacher_cache                   # noqa: E402
from cspkd.trainer import TrainSpec, evaluate, train_arm         # noqa: E402
from cspkd.ensemble import fuse                                  # noqa: E402
from experiments.gate_quant_selection import (                   # noqa: E402
    centrality_scores, fake_quantize_, select_by_score, sentence_embeddings,
)

LOGGER = setup_logging()


def encode_split(model, tok, examples, device, max_len):
    return [sentence_embeddings(model, tok, e.sentences, device, max_len)
            for e in examples]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratio", type=float, default=0.5)
    ap.add_argument("--bits", default="8,4,3")
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--teachers", default="bert-base-uncased,roberta-base")
    ap.add_argument("--selectors", default="centrality,evidence")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--teacher-epochs", type=int, default=3)
    ap.add_argument("--teacher-pool-mult", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--emb-len", type=int, default=128)
    ap.add_argument("--out", default="results/quant/accuracy")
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
                                       max_len=args.max_len, seed=args.seed,
                                       with_sentence_logits=True)
    cte, _ = build_teacher_cache(tids, pool, test, meta["n_labels"], device, ml,
                                epochs=args.teacher_epochs, max_len=args.max_len,
                                seed=args.seed, models=handles,
                                with_sentence_logits=True)
    for m, _ in handles:
        m.to("cpu")
    torch.cuda.empty_cache()
    LOGGER.info("teachers ready")

    def evidence_of(cache, examples):
        ens = fuse(torch.from_numpy(cache.logits).float(), tau=1.0, multilabel=ml)
        ev = []
        for i in range(len(examples)):
            w = ens.weights[i].numpy()
            fused = np.tensordot(w, cache.sent_logits[i], axes=(0, 0))
            ev.append(sentence_evidence(fused, ens.probs[i].numpy(),
                                        multilabel=ml))
        return ev, ens
    ev_tr, ens_tr = evidence_of(ctr, train)

    from transformers import AutoModel, AutoTokenizer
    etok = AutoTokenizer.from_pretrained(args.encoder)
    stok = AutoTokenizer.from_pretrained(args.student)
    sl = lambda exs: [[len(stok(s)["input_ids"]) for s in e.sentences] for e in exs]
    sl_tr, sl_te = sl(train), sl(test)

    base = AutoModel.from_pretrained(args.encoder).to(device).eval()
    emb_tr = encode_split(base, etok, train, device, args.emb_len)
    emb_te_fp = encode_split(base, etok, test, device, args.emb_len)
    base.to("cpu"); torch.cuda.empty_cache()

    # FP selection defines the token budget every variant must respect
    csp_tr = [prune_document(emb_tr[i], args.ratio, gcfg).kept_idx
              for i in range(len(train))]
    csp_te = [prune_document(emb_te_fp[i], args.ratio, gcfg).kept_idx
              for i in range(len(test))]
    bud_tr = [sum(sl_tr[i][j] for j in csp_tr[i]) for i in range(len(train))]
    bud_te = [sum(sl_te[i][j] for j in csp_te[i]) for i in range(len(test))]

    def extras(embs, lens):
        out = []
        for e, ln in zip(embs, lens):
            n = e.shape[0]
            out.append((np.arange(n) / max(n - 1, 1), np.asarray(ln, float),
                        centrality_scores(e, gcfg)))
        return out
    head = fit_rank_head(emb_tr, ev_tr, extras(emb_tr, sl_tr), epochs=20,
                         seed=args.seed)
    LOGGER.info("evidence head rank rho=%.3f", head.val_rho)

    def scores_for(embs, lens, which):
        if which == "centrality":
            return [centrality_scores(e, gcfg) for e in embs]
        out = []
        for e, ln in zip(embs, lens):
            n = e.shape[0]
            out.append(head.score(e, pos=np.arange(n) / max(n - 1, 1),
                                  length=np.asarray(ln, float),
                                  centrality=centrality_scores(e, gcfg)))
        return out

    join = lambda ex, k: " ".join(ex.sentences[j] for j in k)
    results: Dict[str, dict] = {}

    for which in [s.strip() for s in args.selectors.split(",")]:
        sc_tr = scores_for(emb_tr, sl_tr, which)
        sel_tr = [select_by_score(sc_tr[i], sl_tr[i], bud_tr[i])
                  for i in range(len(train))]
        tr_txt = [join(e, k) for e, k in zip(train, sel_tr)]

        # one student, trained once on FP-selected text
        spec = TrainSpec(arm="csp_kd", epochs=args.epochs, lr=args.lr, bs=args.bs,
                         max_len=args.max_len, seed=args.seed)
        lcfg = LossConfig(multilabel=ml, prunediff_anchor="teacher_full")
        model, tk, _ = train_arm(args.student, spec, train, tr_txt,
                                 ens_tr.probs.numpy(), ens_tr.entropy.numpy(),
                                 meta["n_labels"], device, ml, lcfg)

        rows = {}
        sc_te_fp = scores_for(emb_te_fp, sl_te, which)
        variants = [("fp32", emb_te_fp, sc_te_fp)]
        for bits in [int(b) for b in args.bits.split(",")]:
            qm = AutoModel.from_pretrained(args.encoder).to(device).eval()
            fake_quantize_(qm, bits)
            emb_q = encode_split(qm, etok, test, device, args.emb_len)
            qm.to("cpu"); del qm; torch.cuda.empty_cache()
            variants.append((f"int{bits}", emb_q, scores_for(emb_q, sl_te, which)))

        for name, embs, scs in variants:
            sel = [select_by_score(scs[i], sl_te[i], bud_te[i])
                   for i in range(len(test))]
            txt = [join(e, k) for e, k in zip(test, sel)]
            m = evaluate(model, tk, txt, [e.label for e in test], device, ml,
                         args.max_len)
            m.pop("probs", None)
            same = float(np.mean([set(sel[i]) == set(
                [j for j in select_by_score(sc_te_fp[i], sl_te[i], bud_te[i])])
                for i in range(len(test))]))
            tokens = float(np.mean([len(stok(t)["input_ids"]) for t in txt]))
            rows[name] = {**m, "exact_set_match_vs_fp": 100.0 * same,
                          "tokens_test": tokens}
            LOGGER.info("  [%s] %-6s acc=%.2f f1=%.2f same-subset=%.1f%% tok=%.0f",
                        which, name, 100 * m["accuracy"], 100 * m["macro_f1"],
                        100 * same, tokens)
        model.to("cpu"); del model; torch.cuda.empty_cache()
        results[which] = rows

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, args.out,
                       f"{args.dataset}__r{args.ratio}__s{args.seed}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_json({"config": vars(args), "head_rho": head.val_rho,
               "selectors": results}, out)
    print(f"# wrote {out}")


if __name__ == "__main__":
    main()
