"""E18 — Why does selection start to matter in the harsh regime?

The measured fact (§15): quantisation-induced selection flips cost nothing at
W4/r=0.5 but cost 1.8-3.9 points at W3 or r=0.3, in 6 of 6 conditions. Three
explanations are consistent with that and they imply different papers:

  (a) **Redundancy runs out.** At r=0.5 the kept set is redundant enough that
      swapping sentences loses nothing; at r=0.3 every kept sentence is
      load-bearing. Selection matters at tight budgets *regardless of
      quantisation*.
  (b) **The selector breaks.** At W3 the encoder representation is damaged
      enough that its ranking is no better than chance, so the cost is not
      "a different good subset" but "a bad subset".
  (c) **Fewer tokens simply hurt.** The cost tracks the realised token count,
      not the selection at all, and quantisation only adds variance.

One grid separates them, because each explanation predicts a different pattern
in the same three contrasts:

  ``informed_fp - random``  does selection matter at this budget *at all*?
                            (a) predicts this grows as r falls. (c) predicts ~0
                            everywhere.
  ``informed_q - random``   does the *quantised* selector still beat chance?
                            (b) predicts this collapses to ~0 at W3 while
                            ``informed_fp - random`` stays positive.
  ``informed_fp - informed_q`` the flip cost itself, for reference.

`oracle` (teacher evidence ranking, not deployable) bounds how much selection
could possibly be worth at each budget, which is what tells us whether a small
`informed_fp - random` means "selection is worthless here" or "our selector is".
"""
from __future__ import annotations

import argparse
import copy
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
from cspkd.graph import _pagerank, build_knn_graph  # noqa: E402
from cspkd.salience import sentence_evidence  # noqa: E402
from cspkd.teachers import build_teacher_cache, predict_logits  # noqa: E402
from cspkd.utils import LOGGER, save_json, set_seed, setup_logging  # noqa: E402


def take_to_budget(order, sent_tokens, budget):
    if not order:
        return []
    kept, used = [], 0
    for i in order:
        if kept and used + sent_tokens[i] > budget:
            continue
        kept.append(i); used += sent_tokens[i]
    return sorted(kept)


def join(sentences, idx):
    return " ".join(sentences[i] for i in idx) if idx else " ".join(sentences)


def fake_quantize_(model, bits):
    if bits <= 0:
        return model
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, torch.nn.Linear):
                w = m.weight.data
                qmax = 2 ** (bits - 1) - 1
                sc = w.abs().amax(-1, keepdim=True).clamp_min(1e-12) / qmax
                m.weight.copy_(torch.clamp(torch.round(w / sc), -qmax - 1, qmax) * sc)
    return model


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
    sch = torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.1,
                                            total_iters=max(1, args.epochs * len(dl)))
    model.train()
    for _ in range(args.epochs):
        for b in dl:
            b = {k: v.to(device) for k, v in b.items()}
            loss = F.cross_entropy(model(**b).logits, b["labels"])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step()
    model.eval()
    pred = predict_logits(model, tok, te_texts, device, max_len=args.max_len).argmax(-1)
    y = np.asarray(te_labels)
    tokp = float(np.mean([len(tok(t, truncation=True,
                                  max_length=args.max_len)["input_ids"]) for t in te_texts]))
    del model; torch.cuda.empty_cache()
    return dict(accuracy=float(accuracy_score(y, pred) * 100),
                macro_f1=float(f1_score(y, pred, average="macro", zero_division=0) * 100),
                tokens_test=round(tokp, 2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--ratios", default="0.3,0.5,0.7")
    ap.add_argument("--bits", default="3,4")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--teachers", default="bert-base-uncased,roberta-base")
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--head-epochs", type=int, default=25)
    ap.add_argument("--teacher-epochs", type=int, default=3)
    ap.add_argument("--teacher-pool-mult", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--outdir", default="results/parallel/e18_harsh_mechanism")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    out = root / args.outdir / f"{args.dataset}__s{args.seed}.json"
    if out.exists() and out.stat().st_size > 0:
        print(f"SKIP (done) {out.name}"); return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    setup_logging(logfile=out.with_suffix(".log"))
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    from transformers import AutoModel, AutoTokenizer
    from cspkd.teachers import sentence_embeddings

    tids = [t.strip() for t in args.teachers.split(",")]
    train, test, meta = load_dataset_split(args.dataset, seed=args.seed)
    if meta["multilabel"]:
        print("multilabel unsupported"); return 0
    pool = train
    if args.teacher_pool_mult > 1:
        big, _, _ = load_dataset_split(args.dataset, seed=args.seed + 1000)
        pool = train + big[: (args.teacher_pool_mult - 1) * len(train)]
    ctr, handles = build_teacher_cache(tids, pool, train, meta["n_labels"], device, False,
                                       epochs=args.teacher_epochs, max_len=args.max_len,
                                       seed=args.seed, with_sentence_logits=True)
    cte, _ = build_teacher_cache(tids, pool, test, meta["n_labels"], device, False,
                                 epochs=args.teacher_epochs, max_len=args.max_len,
                                 seed=args.seed, models=handles, with_sentence_logits=True)
    for m, _ in handles:
        m.to("cpu")
    torch.cuda.empty_cache()
    LOGGER.info("teachers ready in %.0fs", time.time() - t0)

    def evidence_of(cache, exs):
        ens = fuse(torch.from_numpy(cache.logits).float(), tau=1.0, multilabel=False)
        o = []
        for i in range(len(exs)):
            w = ens.weights[i].numpy()
            fused = np.tensordot(w, cache.sent_logits[i], axes=(0, 0))
            o.append(sentence_evidence(fused, ens.probs[i].numpy(), multilabel=False))
        return o

    ev_tr, ev_te = evidence_of(ctr, train), evidence_of(cte, test)

    gcfg = GraphConfig(budget="global")
    stok = AutoTokenizer.from_pretrained(args.student)
    etok = AutoTokenizer.from_pretrained(args.encoder)
    enc = AutoModel.from_pretrained(args.encoder).to(device).eval()

    def embed(model, exs):
        return [sentence_embeddings(model, etok, e.sentences, device, max_len=128)
                if e.sentences else np.zeros((0, model.config.hidden_size), np.float32)
                for e in exs]

    emb_tr, emb_te = embed(enc, train), embed(enc, test)
    q_emb = {}
    for b in [int(x) for x in args.bits.split(",")]:
        qm = fake_quantize_(copy.deepcopy(enc), b)
        q_emb[b] = (embed(qm, train), embed(qm, test))
        del qm; torch.cuda.empty_cache()
    del enc; torch.cuda.empty_cache()

    def extras_for(embs, lens):
        o = []
        for e, ln in zip(embs, lens):
            n = e.shape[0]
            g, _ = build_knn_graph(e, gcfg)
            pr = _pagerank(g, gcfg)
            o.append((np.arange(n) / max(n - 1, 1), np.asarray(ln, float),
                      np.array([pr.get(i, 0.0) for i in range(n)])))
        return o

    sl_tr = [[len(stok(s)["input_ids"]) for s in e.sentences] for e in train]
    sl_te = [[len(stok(s)["input_ids"]) for s in e.sentences] for e in test]
    ex_tr, ex_te = extras_for(emb_tr, sl_tr), extras_for(emb_te, sl_te)
    head = fit_rank_head(emb_tr, ev_tr, ex_tr, epochs=args.head_epochs, seed=args.seed)

    def scores(embs, exs):
        return [np.asarray(head.score(embs[i], *exs[i]), float) for i in range(len(embs))]

    s_tr, s_te = scores(emb_tr, ex_tr), scores(emb_te, ex_te)
    qs = {b: (scores(q_emb[b][0], extras_for(q_emb[b][0], sl_tr)),
              scores(q_emb[b][1], extras_for(q_emb[b][1], sl_te)))
          for b in q_emb}

    y_tr = [e.label for e in train]
    y_te = [e.label for e in test]
    rng = np.random.default_rng(args.seed)
    cells = {}

    for r in [float(x) for x in args.ratios.split(",")]:
        b_tr = [int(round(r * sum(s))) for s in sl_tr]
        b_te = [int(round(r * sum(s))) for s in sl_te]

        def pick(sc_tr, sc_te):
            ktr = [take_to_budget(list(np.argsort(-sc_tr[i], kind="stable")), sl_tr[i], b_tr[i])
                   for i in range(len(train))]
            kte = [take_to_budget(list(np.argsort(-sc_te[i], kind="stable")), sl_te[i], b_te[i])
                   for i in range(len(test))]
            return ktr, kte

        arms = {}
        k_fp = pick(s_tr, s_te)
        arms["informed_fp"] = k_fp
        arms["oracle"] = pick([np.asarray(x, float) for x in ev_tr],
                              [np.asarray(x, float) for x in ev_te])
        arms["random"] = ([take_to_budget(rng.permutation(len(train[i].sentences)).tolist(),
                                          sl_tr[i], b_tr[i]) for i in range(len(train))],
                          [take_to_budget(rng.permutation(len(test[i].sentences)).tolist(),
                                          sl_te[i], b_te[i]) for i in range(len(test))])
        for b in qs:
            arms[f"informed_w{b}"] = pick(qs[b][0], qs[b][1])

        res = {}
        for name, (ktr, kte) in arms.items():
            tr_txt = [join(e.sentences, ktr[i]) for i, e in enumerate(train)]
            te_txt = [join(e.sentences, kte[i]) for i, e in enumerate(test)]
            res[name] = train_eval(args.student, tr_txt, y_tr, te_txt, y_te,
                                   meta["n_labels"], device, args)
            if name.startswith("informed_w"):
                ov = [len(set(kte[i]) & set(k_fp[1][i])) / max(1, len(k_fp[1][i]))
                      for i in range(len(test))]
                res[name]["overlap_vs_fp"] = round(float(np.mean(ov)), 4)
            LOGGER.info("  r=%.2f %-14s acc=%.2f tok=%.0f", r, name,
                        res[name]["accuracy"], res[name]["tokens_test"])
        res["none"] = train_eval(args.student, [e.text for e in train], y_tr,
                                 [e.text for e in test], y_te, meta["n_labels"], device, args)

        g = lambda k: res[k]["accuracy"] if k in res else None  # noqa: E731
        cells[str(r)] = dict(
            arms=res,
            # does selection matter at this budget at all?
            informed_minus_random=(None if None in (g("informed_fp"), g("random"))
                                   else round(g("informed_fp") - g("random"), 3)),
            oracle_minus_random=(None if None in (g("oracle"), g("random"))
                                 else round(g("oracle") - g("random"), 3)),
            **{f"w{b}_minus_random": (None if None in (g(f"informed_w{b}"), g("random"))
                                      else round(g(f"informed_w{b}") - g("random"), 3))
               for b in qs},
            **{f"flip_cost_w{b}": (None if None in (g("informed_fp"), g(f"informed_w{b}"))
                                   else round(g("informed_fp") - g(f"informed_w{b}"), 3))
               for b in qs})

    save_json(dict(dataset=args.dataset, seed=args.seed, bits=list(qs),
                   ratios=[float(x) for x in args.ratios.split(",")],
                   n_train=len(train), n_test=len(test), cells=cells,
                   runtime_s=round(time.time() - t0, 1)), out)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "arms"}
                      for k, v in cells.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
