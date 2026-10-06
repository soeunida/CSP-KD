"""E6 — The accuracy/latency trade-off, measured.

If the paper's claim becomes "pruning trades accuracy for latency" (rather than
"pruning improves accuracy"), then latency stops being a footnote and becomes
half the result. The draft's Table 5 reports a 17-30% latency reduction, but its
token-retention figures are not reachable on these corpora, so the table cannot
be a measurement of this pipeline. This measures the real curve.

Reported per (dataset, ratio):
  * student latency on full vs pruned inputs, batched and single-example
  * the CPU-side graph pipeline cost, split into embedding / graph+cluster /
    centrality, because the deployment story hinges on which part dominates
  * the cost of community detection specifically, which is what item 6 of the
    revision plan proposes to delete

Latency is measured with CUDA synchronisation and a warm-up, and reported as a
median over repeats: a mean over a cold first call would flatter whichever arm
runs first.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cspkd.data import load_dataset_split  # noqa: E402
from cspkd.teachers import sentence_embeddings  # noqa: E402
from cspkd.utils import LOGGER, save_json, set_seed, setup_logging  # noqa: E402


@torch.no_grad()
def time_inference(model, tok, texts, device, bs, max_len, repeats=5, warmup=2,
                   sort_by_length=False):
    """Median wall-clock over `repeats` full passes; returns (median_ms_total, per_sample_ms)."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i])) if sort_by_length \
        else list(range(len(texts)))
    texts = [texts[i] for i in order]

    def one_pass():
        for i in range(0, len(texts), bs):
            enc = tok(list(texts[i:i + bs]), padding=True, truncation=True,
                      max_length=max_len, return_tensors="pt").to(device)
            model(**enc)
        if device.startswith("cuda"):
            torch.cuda.synchronize()

    for _ in range(warmup):
        one_pass()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        one_pass()
        times.append((time.perf_counter() - t0) * 1000.0)
    med = statistics.median(times)
    return med, med / max(1, len(texts))


def graph_pipeline_cost(examples, emb_list, ratio, gcfg, clustering: str):
    """CPU cost of the selection pipeline, per document, in milliseconds."""
    from cspkd.config import GraphConfig
    from cspkd.graph import build_knn_graph, detect_communities, select_representatives

    cfg = GraphConfig(**{**gcfg.__dict__, "clustering": clustering})
    t_graph, t_clust, t_cent = [], [], []
    for emb in emb_list:
        if emb.shape[0] <= 1:
            continue
        t0 = time.perf_counter()
        g, _ = build_knn_graph(emb, cfg)
        t1 = time.perf_counter()
        comms, _ = detect_communities(g, emb, cfg)
        t2 = time.perf_counter()
        select_representatives(g, comms, ratio, cfg)
        t3 = time.perf_counter()
        t_graph.append((t1 - t0) * 1000)
        t_clust.append((t2 - t1) * 1000)
        t_cent.append((t3 - t2) * 1000)
    med = lambda x: float(statistics.median(x)) if x else 0.0  # noqa: E731
    return dict(graph_ms=med(t_graph), cluster_ms=med(t_clust), centrality_ms=med(t_cent),
                total_ms=med(t_graph) + med(t_clust) + med(t_cent), n_docs=len(t_graph))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--ratio", type=float, default=0.5)
    ap.add_argument("--student", default="distilbert-base-uncased")
    ap.add_argument("--encoder", default="distilbert-base-uncased")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--n-docs", type=int, default=250)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                    help="CPU timing matters: on GPU a 66M model at these lengths is "
                         "launch-bound, not sequence-bound, so nothing can be saved.")
    ap.add_argument("--sort-by-length", action="store_true",
                    help="bucket by length before batching; without it, batch latency "
                         "is set by the longest document in the batch, so cutting the "
                         "*mean* token count saves nothing.")
    ap.add_argument("--out-dir", default="results/parallel/e6_latency")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    out = (root / args.out_dir /
           f"{args.dataset}__r{args.ratio}__{args.student.split('/')[-1]}"
           f"__L{args.max_len}__bs{args.bs}__{args.device}"
           f"{'__sorted' if args.sort_by_length else ''}__s{args.seed}.json")
    if out.exists() and out.stat().st_size > 0:
        print(f"SKIP (done) {out.name}")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    setup_logging(logfile=out.with_suffix(".log"))
    set_seed(args.seed)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    from cspkd.config import GraphConfig
    from cspkd.graph import prune_document
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    gcfg = GraphConfig(seed=args.seed)
    _, test, meta = load_dataset_split(args.dataset, seed=args.seed)
    test = test[: args.n_docs]

    enc_tok = AutoTokenizer.from_pretrained(args.encoder)
    enc = AutoModel.from_pretrained(args.encoder).to(device).eval()

    t0 = time.perf_counter()
    emb_list = [sentence_embeddings(enc, enc_tok, e.sentences, device, max_len=128)
                if e.sentences else np.zeros((0, enc.config.hidden_size), np.float32)
                for e in test]
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    embed_ms_per_doc = (time.perf_counter() - t0) * 1000 / max(1, len(test))
    del enc
    torch.cuda.empty_cache()

    kept = [prune_document(e, args.ratio, gcfg, min_sentences=1).kept_idx if e.shape[0] else []
            for e in emb_list]
    full_txt = [e.text for e in test]
    pruned_txt = [" ".join(e.sentences[i] for i in k) if k else e.text
                  for e, k in zip(test, kept)]

    stok = AutoTokenizer.from_pretrained(args.student)
    student = AutoModelForSequenceClassification.from_pretrained(
        args.student, num_labels=meta["n_labels"]).to(device).eval()

    tf = float(np.mean([len(stok(t, truncation=True, max_length=args.max_len)["input_ids"])
                        for t in full_txt]))
    tp = float(np.mean([len(stok(t, truncation=True, max_length=args.max_len)["input_ids"])
                        for t in pruned_txt]))

    LOGGER.info("timing full inputs (%d docs, %.0f tok avg)", len(test), tf)
    _, ms_full = time_inference(student, stok, full_txt, device, args.bs, args.max_len, args.repeats,
                                    sort_by_length=args.sort_by_length)
    LOGGER.info("timing pruned inputs (%.0f tok avg)", tp)
    _, ms_pruned = time_inference(student, stok, pruned_txt, device, args.bs, args.max_len, args.repeats,
                                    sort_by_length=args.sort_by_length)
    _, ms_full_b1 = time_inference(student, stok, full_txt[:64], device, 1, args.max_len, max(2, args.repeats // 2))
    _, ms_pruned_b1 = time_inference(student, stok, pruned_txt[:64], device, 1, args.max_len, max(2, args.repeats // 2))

    cost_louvain = graph_pipeline_cost(test, emb_list, args.ratio, gcfg, "louvain")
    cost_nocluster = graph_pipeline_cost(test, emb_list, args.ratio, gcfg, "none")

    saved = ms_full - ms_pruned
    overhead = embed_ms_per_doc + cost_louvain["total_ms"]
    result = dict(
        device=device, max_len=args.max_len, sort_by_length=args.sort_by_length,
        dataset=args.dataset, ratio=args.ratio, student=args.student,
        encoder=args.encoder, seed=args.seed, batch_size=args.bs, n_docs=len(test),
        tokens_full=round(tf, 1), tokens_pruned=round(tp, 1),
        token_retention_pct=round(100 * tp / max(tf, 1e-9), 2),
        latency_full_ms=round(ms_full, 3), latency_pruned_ms=round(ms_pruned, 3),
        latency_saved_ms=round(saved, 3),
        latency_reduction_pct=round(100 * saved / max(ms_full, 1e-9), 2),
        latency_full_bs1_ms=round(ms_full_b1, 3),
        latency_pruned_bs1_ms=round(ms_pruned_b1, 3),
        embed_ms_per_doc=round(embed_ms_per_doc, 3),
        graph_cost_louvain=cost_louvain, graph_cost_no_clustering=cost_nocluster,
        clustering_ms=round(cost_louvain["cluster_ms"], 4),
        total_overhead_ms=round(overhead, 3),
        # The number that decides whether pruning is worth doing online at all.
        net_saving_ms=round(saved - overhead, 3),
        net_positive=bool(saved > overhead),
    )
    save_json(result, out)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
