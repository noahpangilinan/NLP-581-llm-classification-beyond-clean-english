"""JSON API for the large models, so the static website can call them.

    python serve.py                                  # real models (needs a GPU)
    python serve.py --preload qwen --load-4bit
    python serve.py --stub                           # keyword stand-in, no GPU
    python serve.py --dialect-python .venv-value/bin/python

Endpoints (CORS open, the site is served from another origin):
    GET  /api/info                 models, tasks, labels, which perturbations work
    GET  /api/sample?task=...      a random TweetEval test tweet with its gold label
    POST /api/predict              classify a sentence before and after a perturbation

Uses the same classifier, perturbations and few-shot sampling as app.py and the
harness. The Colab notebook in colab/ starts this server and exposes it with a tunnel.
"""

from __future__ import annotations

import argparse
import logging
import random
import threading
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app import SETTINGS, StubClassifier, get_classifier
from harness.config import load_models, load_tasks
from harness.perturb.typo import typo

log = logging.getLogger("serve")

OPTS = {"dialect_python": None}
DIALECTS = ["aave", "indian_english", "singlish"]
_LOCK = threading.Lock()  # one GPU, one request at a time
_STATE: dict = {"loaded": None, "loading": None}
_TRAIN: dict[str, list[dict]] = {}
_TEST: dict[str, list[dict]] = {}

app = FastAPI(title="Same meaning, different words: model API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ---------------------------------------------------------------- helpers


def natural_typo_available() -> bool:
    from harness.perturb.natural_typo import DEFAULT_MAP
    from harness.config import resolve

    return Path(resolve(DEFAULT_MAP)).exists()


def dialect_available() -> bool:
    if OPTS["dialect_python"]:
        return True
    try:
        import multivalue  # noqa: F401
        return True
    except ImportError:
        return False


def perturb(text: str, kind: str, severity: float, dialect_name: str, seed: str) -> str:
    if kind == "none":
        return text
    if kind == "typo":
        return typo(text, severity, seed)
    if kind == "natural_typo":
        from harness.perturb.natural_typo import load_typo_map, natural_typo

        return natural_typo(text, severity, seed, load_typo_map())
    if kind == "dialect":
        if dialect_name not in DIALECTS:
            raise ValueError(f"unknown dialect {dialect_name!r}")
        if OPTS["dialect_python"]:
            from harness.data.build_sets import subprocess_dialect

            return subprocess_dialect(OPTS["dialect_python"])([text], dialect_name, [seed])[0]
        from harness.perturb.dialect import dialect

        return dialect(text, dialect_name, seed)
    raise ValueError(f"unknown perturbation {kind!r}")


def train_rows(task: str) -> list[dict]:
    if task not in _TRAIN:
        from harness.data.loaders import load_tweeteval

        _TRAIN[task] = load_tweeteval(load_tasks()[task], "train")
    return _TRAIN[task]


def classifier(model_key: str, adapter: str | None):
    """Load (or reuse) a model, recording what is loaded for /api/info."""
    if SETTINGS["stub"]:
        return StubClassifier()
    _STATE["loading"] = model_key
    try:
        clf = get_classifier(model_key, adapter)
    finally:
        _STATE["loading"] = None
    _STATE["loaded"] = {"model": model_key, "hf_id": clf.model_id, "adapter": adapter}
    return clf


# ---------------------------------------------------------------- API


class PredictIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    task: str = "sentiment"
    model: str = "qwen"
    regime: str = "zeroshot"          # zeroshot | fewshot
    k: int = Field(default=4, ge=1, le=16)
    perturbation: str = "typo"        # none | typo | natural_typo | dialect
    severity: float = Field(default=0.2, ge=0.0, le=1.0)
    dialect: str = "aave"
    seed: int = 13
    adapter: str | None = None


@app.get("/api/info")
def info():
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        gpu = None
    tasks = load_tasks()
    return {
        "stub": SETTINGS["stub"],
        "gpu": gpu,
        "load_4bit": SETTINGS["load_4bit"],
        "models": {k: m.hf_id for k, m in load_models().items()},
        "tasks": {name: t.label_names for name, t in tasks.items()},
        "perturbations": {
            "none": True, "typo": True,
            "natural_typo": natural_typo_available(),
            "dialect": dialect_available(),
        },
        "dialects": DIALECTS,
        "loaded": _STATE["loaded"],
        "loading": _STATE["loading"],
    }


@app.get("/api/sample")
def sample(task: str = "sentiment"):
    tasks = load_tasks()
    if task not in tasks:
        raise HTTPException(400, f"unknown task {task!r}")
    try:
        if task not in _TEST:
            from harness.data.loaders import load_tweeteval

            _TEST[task] = load_tweeteval(tasks[task], "test")
    except Exception as e:
        raise HTTPException(503, f"Could not load TweetEval: {type(e).__name__}: {e}")
    s = random.choice(_TEST[task])
    return {"text": s["text"], "label": s["label"]}


@app.post("/api/predict")
def predict(req: PredictIn):
    tasks = load_tasks()
    if req.task not in tasks:
        raise HTTPException(400, f"unknown task {req.task!r}")
    if req.model not in load_models():
        raise HTTPException(400, f"unknown model {req.model!r}")
    if req.regime not in ("zeroshot", "fewshot"):
        raise HTTPException(400, "regime must be zeroshot or fewshot")
    text = req.text.strip()
    seed = f"{req.seed}:{text}"

    try:
        pert = perturb(text, req.perturbation, req.severity, req.dialect, seed)
    except (ImportError, FileNotFoundError, ValueError) as e:
        raise HTTPException(400, f"Could not apply {req.perturbation}: {e}")

    demos = None
    if req.regime == "fewshot":
        from harness.models.fewshot import sample_demos

        try:
            demos = sample_demos(train_rows(req.task), req.k, req.seed, labels=tasks[req.task].label_names)
        except Exception as e:
            raise HTTPException(503, f"Could not load few-shot examples: {type(e).__name__}: {e}")

    t0 = time.time()
    with _LOCK:
        try:
            clf = classifier(req.model, (req.adapter or "").strip() or None)
            clean_p, pert_p = clf.predict([text, pert], req.task, req.regime, demos=demos, batch_size=2)
        except Exception as e:
            log.exception("predict failed")
            raise HTTPException(500, f"Model error: {type(e).__name__}: {e}")

    return {
        "text": text,
        "perturbed_text": pert,
        "labels": tasks[req.task].label_names,
        "clean": clean_p,
        "perturbed": pert_p,
        "model": req.model,
        "hf_id": load_models()[req.model].hf_id,
        "regime": req.regime if req.regime == "zeroshot" else f"{req.k}-shot",
        "demos": [{"text": d["text"], "label": d["label"]} for d in demos or []],
        "seconds": round(time.time() - t0, 2),
    }


@app.get("/")
def root():
    return {"ok": True, "see": "/api/info"}


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--preload", help="Model key to load at startup (e.g. qwen).")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--stub", action="store_true", help="Keyword stand-in, no GPU or model download.")
    ap.add_argument("--dialect-python", help="Python of a separate env with Multi-VALUE installed.")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    SETTINGS.update(stub=args.stub, load_4bit=args.load_4bit)
    OPTS["dialect_python"] = args.dialect_python
    if args.preload and not args.stub:
        log.info("preloading %s ...", args.preload)
        classifier(args.preload, None)
        log.info("loaded %s", args.preload)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
