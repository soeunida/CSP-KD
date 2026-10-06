"""Seeding, device selection, logging, and sentence splitting."""
from __future__ import annotations

import json
import logging
import os
import random
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

LOGGER = logging.getLogger("cspkd")


def setup_logging(level: str = "INFO", logfile: str | Path | None = None) -> logging.Logger:
    LOGGER.setLevel(getattr(logging, level.upper()))
    LOGGER.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    LOGGER.addHandler(sh)
    if logfile is not None:
        Path(logfile).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(logfile)
        fh.setFormatter(fmt)
        LOGGER.addHandler(fh)
    return LOGGER


def set_seed(seed: int) -> None:
    """Seed every RNG the pipeline touches.

    Note that this does *not* make the run bitwise deterministic on GPU; cuBLAS
    reductions stay non-deterministic unless CUBLAS_WORKSPACE_CONFIG is set and
    torch.use_deterministic_algorithms is enabled, which costs speed. We seed for
    reproducible data splits and initialisation, and report mean/std over seeds.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(device: str | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------
# Sentence splitting
# --------------------------------------------------------------------------
# The draft assumes documents decompose into sentences but does not specify a
# splitter. We use a dependency-free regex splitter by default (nltk's punkt
# needs a download that fails on offline nodes) and fall back to nltk when it is
# available and explicitly requested, so the choice is visible in the config
# rather than hidden in the environment.

_ABBREV = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g",
    "i.e", "fig", "no", "inc", "ltd", "co", "corp", "u.s", "u.k",
}
_SENT_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+")
_WS = re.compile(r"\s+")


def split_sentences(text: str, min_chars: int = 2, splitter: str = "regex") -> list[str]:
    """Split `text` into sentences.

    Returns at least one element for any non-empty input: a document that does
    not split is a single-sentence document, not an empty one. Pruning on such a
    document is a no-op, which is the correct behaviour (the draft applies
    pruning "conservatively" to single-sentence datasets such as SST-2/MRPC).
    """
    text = _WS.sub(" ", (text or "").strip())
    if not text:
        return []
    if splitter == "nltk":
        try:
            import nltk

            sents = nltk.sent_tokenize(text)
            return [s.strip() for s in sents if len(s.strip()) >= min_chars] or [text]
        except Exception:  # missing package or missing punkt data
            LOGGER.warning("nltk sentence splitter unavailable; falling back to regex")

    parts, buf = [], ""
    for chunk in _SENT_END.split(text):
        buf = f"{buf} {chunk}".strip() if buf else chunk
        tail = buf.rstrip(""")]'""").rstrip()
        last = tail.split()[-1].lower().rstrip(".") if tail.split() else ""
        if last in _ABBREV:  # "Dr." did not end the sentence
            continue
        parts.append(buf)
        buf = ""
    if buf:
        parts.append(buf)
    out = [p.strip() for p in parts if len(p.strip()) >= min_chars]
    return out or [text]


# --------------------------------------------------------------------------
# IO
# --------------------------------------------------------------------------
def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def load_json(path: str | Path) -> Any:
    with open(path) as f:
        return json.load(f)


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def mean_std(xs: Iterable[float]) -> tuple[float, float]:
    a = np.asarray(list(xs), dtype=float)
    if a.size == 0:
        return float("nan"), float("nan")
    # ddof=1 for a sample std; with a single seed the std is undefined, and we
    # return nan rather than 0.0 so downstream tables cannot print a fake +-0.00.
    return float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else float("nan")


def env_report() -> dict[str, Any]:
    import transformers

    return {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
