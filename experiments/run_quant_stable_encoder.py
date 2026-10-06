"""E11 — Put the loss where the error is: training the encoder for selection stability.

E9 established the target and the location. Quantising the *selector head* changes
nothing (0% of documents, at any bit-width); all instability comes from the
*encoder* that produces the sentence embeddings, and that is also the only part
of the serving path with meaningful compute (E6: ~27 ms/doc vs ~5 ms for the
whole student forward). So the loss belongs on the encoder's representation.

Arms, all evaluated with a W4 encoder unless stated:

  ``fp_ref``      full-precision encoder — the reference selection, not deployable
  ``w8_noloss``   W8 encoder, no training — **the control that decides everything**
  ``w4_noloss``   W4 encoder, no training — the current state
  ``w4_mse``      conventional QAT: minimise ||h_FP - h_Q||^2 (feature reconstruction)
  ``w4_rank``     margin on the *decision*: keep every selected sentence above every
                  rejected one by more than the perturbation quantisation causes
  ``w4_listwise`` match the FP selection distribution, softmax over sentences
  ``w4_rank_adv`` rank margin against the worst perturbation inside the quantisation
                  ball, not just the one quantisation happens to produce

Why `w8_noloss` is the load-bearing control: E9 measured W8 at 98.5% subset
overlap untrained. A method that trains an encoder to be stable at W4 has to beat
simply using W8, at matched memory. If it does not, the honest conclusion is
"use W8", and no amount of loss design changes that.

The selector head is frozen throughout: it is fitted once on full-precision
embeddings and is the artefact that ships. Training it jointly would confound
"the encoder became stable" with "the head adapted to a different encoder".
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
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cspkd.config import GraphConfig  # noqa: E402
from cspkd.data import load_dataset_split  # noqa: E402
from cspkd.ensemble import fuse  # noqa: E402
from cspkd.evidence_head import fit_rank_head  # noqa: E402
from cspkd.graph import _pagerank, build_knn_graph  # noqa: E402
from cspkd.salience import sentence_evidence  # noqa: E402
from cspkd.teachers import build_teacher_cache, predict_logits  # noqa: E402
from cspkd.utils import LOGGER, save_json, set_seed, setup_logging  # noqa: E402


# --------------------------------------------------------------------------
# Fake quantisation with a straight-through estimator
# --------------------------------------------------------------------------
class _FakeQuant(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, bits):
        qmax = 2 ** (bits - 1) - 1
        scale = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / qmax
        return torch.clamp(torch.round(w / scale), -qmax - 1, qmax) * scale

    @staticmethod
    def backward(ctx, g):
        # Straight-through: rounding has zero gradient almost everywhere, so the
        # encoder could never learn to be quantisation-stable without this.
        return g, None


def fq(w: torch.Tensor, bits: int) -> torch.Tensor:
    return w if bits <= 0 else _FakeQuant.apply(w, bits)


class QuantWrapper(torch.nn.Module):
    """Runs a transformer encoder with every Linear weight fake-quantised.

    Implemented by temporarily replacing each Linear's ``forward`` with one that
    quantises the weight on the fly. Two alternatives do not work here: mutating
    ``module.weight`` is rejected by ``nn.Module.__setattr__`` (a Tensor is not a
    Parameter), and quantising in place would destroy the full-precision weights
    the optimiser needs. Going through the STE on every call keeps the graph
    connected to the original parameters, which is what makes QAT possible.
    """

    def __init__(self, encoder, bits: int):
        super().__init__()
        self.encoder = encoder
        self.bits = bits
        self._linears = [m for m in encoder.modules() if isinstance(m, torch.nn.Linear)]

    def forward(self, **enc):
        if self.bits <= 0:
            return self.encoder(**enc)
        saved = []
        for m in self._linears:
            saved.append(m.forward)
            m.forward = _make_qforward(m, self.bits)
        try:
            return self.encoder(**enc)
        finally:
            for m, f in zip(self._linears, saved):
                m.forward = f


def _make_qforward(module: torch.nn.Linear, bits: int):
    def qforward(x):
        return F.linear(x, fq(module.weight, bits), module.bias)
    return qforward


def mean_pool(model, tok, sentences, device, max_len=128, grad=False):
    enc = tok(list(sentences), padding=True, truncation=True, max_length=max_len,
              return_tensors="pt").to(device)
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        h = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        return (h * m).sum(1) / m.sum(1).clamp_min(1e-6)


def take_to_budget(order, sent_tokens, budget):
    if not order:
        return []
    kept, used = [], 0
    for i in order:
        if kept and used + sent_tokens[i] > budget:
            continue
        kept.append(i)
        used += sent_tokens[i]
    return sorted(kept)


def join(sentences, idx):
    return " ".join(sentences[i] for i in idx) if idx else " ".join(sentences)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="imdb")
    ap.add_argument("--ratio", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--arms",
                    default="fp_ref,w8_noloss,w4_noloss,w4_mse,w4_rank,w4_listwise,w4_rank_adv")
    ap.add_argument("--teachers", default="bert-base-uncased,roberta-base")
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--head-epochs", type=int, default=25)
    ap.add_argument("--teacher-epochs", type=int, default=3)
    ap.add_argument("--teacher-pool-mult", type=int, default=3)
    ap.add_argument("--enc-epochs", type=int, default=2)
    ap.add_argument("--enc-lr", type=float, default=1e-5)
    ap.add_argument("--enc-docs", type=int, default=600)
    # The margin is calibrated to the perturbation quantisation actually causes
    # on this dataset rather than fixed: E9 measured a mean max score shift of
    # 0.389 at W4 against a decision margin whose median is -0.015, so any
    # hand-picked constant is either inert or absurd. gamma scales the measured
    # shift, implementing m_Q = gamma * eps with eps observed rather than assumed.
    ap.add_argument("--margin-gamma", type=float, default=1.0)
    ap.add_argument("--margin", type=float, default=None,
                    help="override the calibrated margin (diagnostic only)")
    ap.add_argument("--adv-steps", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--outdir", default="results/parallel/e11_quant_encoder")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    # gamma is part of the identity: without it a sweep silently overwrites itself
    # and the resume-skip would report the whole sweep as already done.
    gtag = "" if args.margin is not None else f"__g{args.margin_gamma}"
    out = (root / args.outdir /
           f"{args.dataset}__r{args.ratio}__w{args.bits}{gtag}__s{args.seed}.json")
    if out.exists() and out.stat().st_size > 0:
        print(f"SKIP (done) {out.name}"); return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    setup_logging(logfile=out.with_suffix(".log"))
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    from transformers import AutoModel, AutoTokenizer

    tids = [t.strip() for t in args.teachers.split(",")]
    train, test, meta = load_dataset_split(args.dataset, seed=args.seed)
    ml = meta["multilabel"]
    if ml:
        print("multilabel unsupported"); return 0
    pool = train
    if args.teacher_pool_mult > 1:
        big, _, _ = load_dataset_split(args.dataset, seed=args.seed + 1000)
        pool = train + big[: (args.teacher_pool_mult - 1) * len(train)]

    ctr, handles = build_teacher_cache(tids, pool, train, meta["n_labels"], device, ml,
                                       epochs=args.teacher_epochs, max_len=args.max_len,
                                       seed=args.seed, with_sentence_logits=True)
    for m, _ in handles:
        m.to("cpu")
    torch.cuda.empty_cache()
    LOGGER.info("teachers ready in %.0fs", time.time() - t0)

    ens = fuse(torch.from_numpy(ctr.logits).float(), tau=1.0, multilabel=ml)
    ev_tr = []
    for i in range(len(train)):
        w = ens.weights[i].numpy()
        fused = np.tensordot(w, ctr.sent_logits[i], axes=(0, 0))
        ev_tr.append(sentence_evidence(fused, ens.probs[i].numpy(), multilabel=ml))

    gcfg = GraphConfig(budget="global")
    stok = AutoTokenizer.from_pretrained(args.student)
    etok = AutoTokenizer.from_pretrained(args.encoder)
    sl_tr = [[len(stok(s)["input_ids"]) for s in e.sentences] for e in train]
    sl_te = [[len(stok(s)["input_ids"]) for s in e.sentences] for e in test]
    budget_tr = [int(round(args.ratio * sum(s))) for s in sl_tr]
    budget_te = [int(round(args.ratio * sum(s))) for s in sl_te]

    base = AutoModel.from_pretrained(args.encoder).to(device).eval()

    def embed_all(model, exs, bits=0):
        wrap = QuantWrapper(model, bits) if bits > 0 else None
        out_ = []
        for e in exs:
            if not e.sentences:
                out_.append(np.zeros((0, model.config.hidden_size), np.float32)); continue
            with torch.no_grad():
                v = (mean_pool(wrap, etok, e.sentences, device) if wrap is not None
                     else mean_pool(model, etok, e.sentences, device))
            out_.append(v.float().cpu().numpy())
        return out_

    def extras_for(embs, lens):
        out_ = []
        for e, ln in zip(embs, lens):
            n = e.shape[0]
            g, _ = build_knn_graph(e, gcfg)
            pr = _pagerank(g, gcfg)
            out_.append((np.arange(n) / max(n - 1, 1), np.asarray(ln, float),
                         np.array([pr.get(i, 0.0) for i in range(n)])))
        return out_

    LOGGER.info("fitting selector head on full-precision embeddings")
    emb_tr_fp = embed_all(base, train)
    ex_tr_fp = extras_for(emb_tr_fp, sl_tr)
    head = fit_rank_head(emb_tr_fp, ev_tr, ex_tr_fp, epochs=args.head_epochs, seed=args.seed)

    def scores_for(embs, exs):
        return [np.asarray(head.score(embs[i], *exs[i]), float) for i in range(len(embs))]

    emb_te_fp = embed_all(base, test)
    ex_te_fp = extras_for(emb_te_fp, sl_te)
    s_ref = scores_for(emb_te_fp, ex_te_fp)
    kept_ref = [take_to_budget(list(np.argsort(-s_ref[i], kind="stable")), sl_te[i], budget_te[i])
                for i in range(len(test))]

    # differentiable head, so the encoder can be trained through it
    W1 = torch.tensor(head.state["0.weight"] if "0.weight" in head.state
                      else list(head.state.values())[0], device=device).float()
    st = {k: torch.as_tensor(v).to(device).float() for k, v in head.state.items()}
    mu = torch.tensor(head.mu, device=device).float()
    sg = torch.tensor(head.sigma, device=device).float()

    def head_forward(emb_t: torch.Tensor, extra_t: torch.Tensor) -> torch.Tensor:
        x = torch.cat([emb_t, extra_t], dim=1)
        x = (x - mu) / sg
        h = F.relu(F.linear(x, st["0.weight"], st["0.bias"]))
        return F.linear(h, st["2.weight"], st["2.bias"]).squeeze(-1)

    def train_encoder(loss_kind: str):
        enc = copy.deepcopy(base).train()
        wrap = QuantWrapper(enc, args.bits)
        opt = torch.optim.AdamW(enc.parameters(), lr=args.enc_lr)
        idx = list(range(min(args.enc_docs, len(train))))
        for ep in range(args.enc_epochs):
            tot = 0.0
            for d in idx:
                ex = train[d]
                n = len(ex.sentences)
                if n < 3:
                    continue
                ref = torch.tensor(np.asarray(
                    head.score(emb_tr_fp[d], *ex_tr_fp[d]), float), device=device).float()
                extra = torch.tensor(np.stack(ex_tr_fp[d], 1), device=device).float()
                emb_q = mean_pool(wrap, etok, ex.sentences, device, grad=True)
                if loss_kind == "mse":
                    tgt = torch.tensor(emb_tr_fp[d], device=device).float()
                    loss = F.mse_loss(emb_q, tgt)
                else:
                    sq = head_forward(emb_q, extra)
                    if loss_kind == "listwise":
                        loss = F.kl_div(F.log_softmax(sq, -1),
                                        F.softmax(ref, -1), reduction="sum")
                    elif loss_kind == "rank_adv":
                        # Worst case inside the perturbation ball, not just the
                        # perturbation quantisation happened to produce: take a
                        # gradient step that maximises ranking violation, then
                        # train against it. Radius is the measured eps.
                        k = take_to_budget(list(torch.argsort(-ref).cpu().numpy()),
                                           sl_tr[d], budget_tr[d])
                        sel = torch.tensor(k, device=device)
                        rej = torch.tensor([i for i in range(n) if i not in set(k)],
                                           device=device)
                        if len(rej) == 0:
                            continue
                        delta = torch.zeros_like(emb_q, requires_grad=True)
                        for _ in range(max(1, args.adv_steps)):
                            sa = head_forward(emb_q + delta, extra)
                            viol = F.relu(margin - (sa[sel].unsqueeze(1)
                                                    - sa[rej].unsqueeze(0))).mean()
                            g, = torch.autograd.grad(viol, delta, retain_graph=True)
                            delta = (delta + eps_hat * g.sign()).detach().requires_grad_(True)
                        sa = head_forward(emb_q + delta.detach(), extra)
                        loss = F.relu(margin - (sa[sel].unsqueeze(1) - sa[rej].unsqueeze(0))).mean()
                    else:  # rank margin on the actual decision boundary
                        k = take_to_budget(list(torch.argsort(-ref).cpu().numpy()),
                                           sl_tr[d], budget_tr[d])
                        sel = torch.tensor(k, device=device)
                        rej = torch.tensor([i for i in range(n) if i not in set(k)], device=device)
                        if len(rej) == 0:
                            continue
                        loss = F.relu(margin - (sq[sel].unsqueeze(1) - sq[rej].unsqueeze(0))).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
                opt.step()
                tot += float(loss.detach())
            LOGGER.info("    %s epoch %d/%d loss=%.5f", loss_kind, ep + 1, args.enc_epochs,
                        tot / max(1, len(idx)))
        return enc.eval()

    def student_accuracy(kept_te, kept_tr):
        """Downstream accuracy on this arm's selections.

        Agreement with the full-precision selection is not the objective —
        a arm could match FP perfectly and still be worse than W8. Accuracy is
        what decides, so every arm is trained and evaluated end to end.
        """
        from sklearn.metrics import accuracy_score, f1_score
        from torch.utils.data import DataLoader
        from transformers import AutoModelForSequenceClassification
        from cspkd.teachers import TextDS, collate

        set_seed(args.seed)
        tr_txt = [join(e.sentences, kept_tr[i]) for i, e in enumerate(train)]
        te_txt = [join(e.sentences, kept_te[i]) for i, e in enumerate(test)]
        model = AutoModelForSequenceClassification.from_pretrained(
            args.student, num_labels=meta["n_labels"]).to(device)
        dl = DataLoader(TextDS(tr_txt, [e.label for e in train], stok, args.max_len),
                        batch_size=args.bs, shuffle=True, collate_fn=collate(stok))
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
        pred = predict_logits(model, stok, te_txt, device, max_len=args.max_len).argmax(-1)
        y = np.asarray([e.label for e in test])
        tokp = float(np.mean([len(stok(t, truncation=True,
                                       max_length=args.max_len)["input_ids"]) for t in te_txt]))
        del model; torch.cuda.empty_cache()
        return dict(accuracy=float(accuracy_score(y, pred) * 100),
                    macro_f1=float(f1_score(y, pred, average="macro", zero_division=0) * 100),
                    tokens_test=round(tokp, 2))

    def evaluate_arm(enc_model, bits):
        emb = embed_all(enc_model, test, bits)
        ex = extras_for(emb, sl_te)
        sc = scores_for(emb, ex)
        kept = [take_to_budget(list(np.argsort(-sc[i], kind="stable")), sl_te[i], budget_te[i])
                for i in range(len(test))]
        ov = [len(set(kept[i]) & set(kept_ref[i])) / max(1, len(kept_ref[i]))
              for i in range(len(test))]
        t1 = [float(int(np.argmax(sc[i])) == int(np.argmax(s_ref[i])))
              for i in range(len(test)) if len(sc[i]) > 1]
        # train-side selections come from the same encoder, so the student never
        # sees a train/test mismatch in how its inputs were built
        emb_tr_a = embed_all(enc_model, train, bits)
        ex_tr_a = extras_for(emb_tr_a, sl_tr)
        sc_tr = scores_for(emb_tr_a, ex_tr_a)
        kept_tr = [take_to_budget(list(np.argsort(-sc_tr[i], kind="stable")), sl_tr[i],
                                  budget_tr[i]) for i in range(len(train))]
        acc = student_accuracy(kept, kept_tr)
        return dict(subset_overlap=round(float(np.mean(ov)), 4),
                    top1_agreement=round(float(np.mean(t1)), 4), **acc), kept

    # Calibrate the ranking margin on the perturbation the untrained quantised
    # encoder actually produces, per document, before any arm is trained.
    emb_te_q0 = embed_all(base, test, args.bits)
    ex_te_q0 = extras_for(emb_te_q0, sl_te)
    s_q0 = scores_for(emb_te_q0, ex_te_q0)
    shifts = [float(np.abs(s_q0[i] - s_ref[i]).max()) for i in range(len(test))
              if len(s_ref[i]) > 1]
    eps_hat = float(np.median(shifts)) if shifts else 0.1
    margin = args.margin if args.margin is not None else args.margin_gamma * eps_hat
    LOGGER.info("measured W%d score shift (median max) = %.4f -> margin %.4f",
                args.bits, eps_hat, margin)

    arms = {}
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        LOGGER.info("=== %s ===", arm)
        if arm == "fp_ref":
            stats, kept = evaluate_arm(base, 0)
        elif arm == "w8_noloss":
            stats, kept = evaluate_arm(base, 8)
        elif arm == "w4_noloss":
            stats, kept = evaluate_arm(base, args.bits)
        else:
            kind = arm.split("_", 2)[-1]
            enc = train_encoder(kind)
            stats, kept = evaluate_arm(enc, args.bits)
            del enc
            torch.cuda.empty_cache()
        arms[arm] = stats
        LOGGER.info("  %-12s overlap=%.4f top1=%.4f", arm, stats["subset_overlap"],
                    stats["top1_agreement"])

    result = dict(dataset=args.dataset, ratio=args.ratio, seed=args.seed, bits=args.bits,
                  margin_gamma=args.margin_gamma,
                  encoder=args.encoder, n_test=len(test), enc_docs=args.enc_docs,
                  enc_epochs=args.enc_epochs, arms=arms,
                  best_w4_vs_w8=None, runtime_s=round(time.time() - t0, 1))
    result["measured_eps"] = round(eps_hat, 5)
    result["margin"] = round(float(margin), 5)
    # W4 stores half the bytes of W8, so a W4 arm may trail W8 slightly and still
    # be the better operating point. State the ratio rather than leaving the
    # comparison to look like a straight loss.
    result["encoder_bytes_ratio_w4_over_w8"] = 0.5
    w8 = arms.get("w8_noloss")
    w4s = {k: v for k, v in arms.items() if k.startswith("w4_") and k != "w4_noloss"}
    if w8 and w4s:
        best_ov = max(w4s, key=lambda k: w4s[k]["subset_overlap"])
        best_ac = max(w4s, key=lambda k: w4s[k]["accuracy"])
        result["best_w4_vs_w8"] = dict(
            by_overlap=dict(arm=best_ov, overlap=w4s[best_ov]["subset_overlap"],
                            delta=round(w4s[best_ov]["subset_overlap"] - w8["subset_overlap"], 4)),
            by_accuracy=dict(arm=best_ac, accuracy=w4s[best_ac]["accuracy"],
                             delta=round(w4s[best_ac]["accuracy"] - w8["accuracy"], 3)))
    save_json(result, out)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
