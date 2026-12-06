"""Web demo: perturb a sentence and compare clean vs perturbed model predictions.

    python app.py                       # real models (needs a GPU)
    python app.py --stub                # stand-in classifier, no GPU or model download
    python app.py --model qwen --load-4bit --share

Same idea as demo.py, in the browser: type a sentence, choose how to damage it,
and see how the model's label probabilities change.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import html
import random
import re

try:
    import gradio as gr
except ImportError:  # serve.py imports this module without needing the UI
    gr = None

from harness.config import load_models, load_tasks
from harness.perturb.typo import typo

PERTURBATIONS = {
    "No change": "none",
    "Random typos": "typo",
    "Real misspellings": "natural_typo",
    "Dialect": "dialect",
}
DIALECT_LABELS = {"aave": "AAVE", "indian_english": "Indian English", "singlish": "Singlish"}

GRADIO_MAJOR = int(gr.__version__.split(".")[0]) if gr else 0

# ---------------------------------------------------------------- classifiers


class StubClassifier:
    """Keyword stand-in so the UI can be built and tested without a GPU.

    Typos break the keyword matches, so damaging a sentence visibly changes the output.
    """

    POS = {"love", "loved", "great", "good", "amazing", "fantastic", "happy", "best", "awesome"}
    NEG = {"hate", "hated", "bad", "awful", "terrible", "worst", "sad", "horrible", "trash"}

    def predict(self, texts, task, regime, demos=None, batch_size=16):
        names = load_tasks()[task].label_names
        out = []
        for t in texts:
            words = set(re.findall(r"[a-z']+", t.lower()))
            score = len(words & self.POS) - len(words & self.NEG)
            seed = int(hashlib.sha256(t.encode()).hexdigest()[:8], 16)
            raw = {n: 0.2 + (seed >> (4 * i) & 0xF) / 60 for i, n in enumerate(names)}
            favored = {"positive": score > 0, "negative": score < 0, "offensive": score < 0,
                       "neutral": score == 0, "not_offensive": score >= 0}
            for n in names:
                if favored.get(n):
                    raw[n] += 1.5
            z = sum(raw.values())
            probs = {n: round(v / z, 6) for n, v in raw.items()}
            out.append({"label": max(probs, key=probs.get), "probs": probs})
        return out


_CLF_CACHE: dict[tuple, object] = {}
SETTINGS = {"stub": False, "load_4bit": False}


def get_classifier(model_key: str, adapter: str | None):
    """Load a model once and reuse it across requests."""
    if SETTINGS["stub"]:
        return StubClassifier()
    key = (model_key, adapter or None, SETTINGS["load_4bit"])
    if key not in _CLF_CACHE:
        from harness.models.wrapper import LLMClassifier  # heavy import (torch)

        _CLF_CACHE.clear()  # keep one model in memory at a time
        _CLF_CACHE[key] = LLMClassifier(model_key, adapter_path=adapter or None,
                                        load_4bit=SETTINGS["load_4bit"])
    return _CLF_CACHE[key]


# ---------------------------------------------------------------- perturbation


def apply_perturbation(text: str, kind: str, severity: float, dialect_name: str, seed: int, turn: int) -> str:
    seed_str = f"{seed}:{turn}"
    if kind == "typo":
        return typo(text, severity, seed_str)
    if kind == "natural_typo":
        from harness.perturb.natural_typo import load_typo_map, natural_typo

        return natural_typo(text, severity, seed_str, load_typo_map())
    if kind == "dialect":
        from harness.perturb.dialect import dialect

        return dialect(text, dialect_name, seed_str)
    return text


# ---------------------------------------------------------------- rendering

_TOKEN = re.compile(r"\s+|\w+|[^\w\s]", re.UNICODE)
esc = html.escape


def proof_html(clean: str, pert: str) -> tuple[str, int]:
    """Word-level diff: struck words in the original, red-pen underline on the edits."""
    a, b = _TOKEN.findall(clean), _TOKEN.findall(pert)
    left, right, edits = [], [], 0
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        old, new = "".join(a[i1:i2]), "".join(b[j1:j2])
        if op == "equal":
            left.append(esc(old))
            right.append(esc(new))
            continue
        edits += 1
        if old:
            left.append(f"<del>{esc(old)}</del>")
        if new:
            right.append(f'<ins title="was: {esc(old.strip(), quote=True)}">{esc(new)}</ins>')
    count = ("No words were changed." if not edits
             else f"{edits} edit{'s' if edits != 1 else ''}. Hover an underlined word to see the original.")
    body = (
        '<div class="proof">'
        f'<div class="row"><span class="who"><i class="sw blue"></i>Original</span><p>{"".join(left)}</p></div>'
        f'<div class="row"><span class="who"><i class="sw red"></i>After changes</span><p>{"".join(right)}</p></div>'
        f'<p class="count">{count}</p></div>'
    )
    return body, edits


def verdict_html(clean: dict, pert: dict, edits: int) -> str:
    c, p = clean["label"], pert["label"]
    cp, pp = clean["probs"][c], pert["probs"][p]
    if not edits:
        text = (f"Nothing was changed, so both versions are the same. "
                f"The model says <b>{esc(c)}</b> ({cp:.0%}).")
        cls = "same"
    elif c != p:
        text = (f"The model changed its answer, from <b>{esc(c)}</b> ({cp:.0%}) "
                f"to <b>{esc(p)}</b> ({pp:.0%}).")
        cls = "flip"
    else:
        text = (f"The model kept its answer: <b>{esc(c)}</b>, at {cp:.0%} before "
                f"and {pert['probs'][c]:.0%} after.")
        cls = "hold"
    return f'<p class="verdict {cls}">{text}</p>'


def bars_html(labels: list[str], clean: dict, pert: dict) -> str:
    rows = []
    for l in labels:
        lines = []
        for tone, pred in (("blue", clean), ("red", pert)):
            v = pred["probs"][l]
            top = " top" if pred["label"] == l else ""
            lines.append(f'<div class="line{top}"><span class="bar {tone}" style="width:{v * 100:.1f}%"></span>'
                         f'<span class="num">{v:.2f}</span></div>')
        rows.append(f'<div class="row"><span class="name">{esc(l.replace("_", " "))}</span>'
                    f'<div class="pair">{"".join(lines)}</div></div>')
    return f'<div class="bars">{"".join(rows)}</div>'


EMPTY = '<p class="empty">Enter a sentence and choose Compare predictions to see the result here.</p>'


def toggle_controls(kind_label: str):
    kind = PERTURBATIONS[kind_label]
    return (gr.update(visible=kind in ("typo", "natural_typo")),
            gr.update(visible=kind == "dialect"))


# ---------------------------------------------------------------- handlers

_SAMPLES: dict[str, list[dict]] = {}


def random_sample(task: str):
    try:
        if task not in _SAMPLES:
            from harness.data.loaders import load_tweeteval

            _SAMPLES[task] = load_tweeteval(load_tasks()[task], "test")
        s = random.Random().choice(_SAMPLES[task])
    except Exception as e:  # no network or datasets not installed
        raise gr.Error(f"Could not load TweetEval ({type(e).__name__}: {e}). Type a sentence instead.")
    return s["text"], f"Gold label for this tweet: {s['label']}"


def run(text, task, model_key, adapter, kind_label, severity_pct, dialect_label, seed, state_turn):
    text = (text or "").strip()
    if not text:
        raise gr.Error("Enter a sentence first, or load a random tweet.")
    kind = PERTURBATIONS[kind_label]
    dialect_name = next((k for k, v in DIALECT_LABELS.items() if v == dialect_label), "aave")
    turn = int(state_turn) + 1
    try:
        pert = apply_perturbation(text, kind, float(severity_pct) / 100, dialect_name, int(seed), turn)
    except (ImportError, FileNotFoundError, ValueError) as e:
        raise gr.Error(f"Could not apply '{kind_label}': {e}")
    try:
        clf = get_classifier(model_key, (adapter or "").strip() or None)
        labels = load_tasks()[task].label_names
        clean_p, pert_p = clf.predict([text, pert], task, "zeroshot", batch_size=2)
    except ImportError as e:
        raise gr.Error(f"A model dependency is missing ({e}). Run with --stub to try the UI without a model.")
    except Exception as e:
        raise gr.Error(f"Model error: {type(e).__name__}: {e}")
    proof, edits = proof_html(text, pert)
    return verdict_html(clean_p, pert_p, edits) + proof + bars_html(labels, clean_p, pert_p), turn


# ---------------------------------------------------------------- styling

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Bitter:wght@400;600&family=Fira+Sans:wght@400;500&display=swap');

.gradio-container, .dark .gradio-container {
  --ink: #1E2A38; --paper: #F4F6F8; --rule: #D3D9E0; --muted: #5E6B7A;
  --blue: #2B5C8F; --red: #B5382F;
  --body-background-fill: var(--paper); --body-text-color: var(--ink);
  --body-text-color-subdued: var(--muted);
  --background-fill-primary: var(--paper); --background-fill-secondary: var(--paper);
  --block-background-fill: transparent; --block-border-width: 0px; --block-shadow: none;
  --block-label-background-fill: transparent; --block-label-text-color: var(--ink);
  --block-title-text-color: var(--ink); --block-info-text-color: var(--muted);
  --border-color-primary: var(--rule); --border-color-accent: var(--blue);
  --input-background-fill: #FFFFFF; --input-background-fill-focus: #FFFFFF;
  --input-border-color: var(--rule); --input-border-color-focus: var(--blue);
  --input-shadow: none; --input-shadow-focus: 0 0 0 2px rgba(43,92,143,.25);
  --input-radius: 3px; --button-large-radius: 3px; --button-small-radius: 3px;
  --checkbox-label-background-fill: #FFFFFF; --checkbox-label-background-fill-hover: #EEF2F6;
  --checkbox-label-background-fill-selected: var(--blue);
  --checkbox-label-text-color: var(--ink); --checkbox-label-text-color-selected: #FFFFFF;
  --checkbox-label-border-color: var(--rule); --checkbox-label-border-color-selected: var(--blue);
  --checkbox-label-border-width: 1px; --checkbox-label-shadow: none;
  --slider-color: var(--blue);
  --checkbox-background-color-selected: #FFFFFF; --checkbox-border-color-selected: #FFFFFF;
  --checkbox-border-color: #9AA6B4;
  --button-primary-background-fill: var(--blue); --button-primary-background-fill-hover: #234C77;
  --button-primary-text-color: #FFFFFF; --button-primary-border-color: var(--blue);
  --button-secondary-background-fill: transparent; --button-secondary-background-fill-hover: #E8EDF2;
  --button-secondary-text-color: var(--ink); --button-secondary-border-color: var(--rule);
  --block-padding: .3rem 0; --button-shadow: none; --accordion-text-color: var(--ink);
  max-width: 760px !important; margin: 0 auto !important; padding: 2.5rem 1rem 4rem !important;
  font-family: 'Fira Sans', ui-sans-serif, system-ui, sans-serif;
}
html, body, gradio-app, .gradio-container, .dark .gradio-container { background: var(--paper) !important; }
.gradio-container .form, .gradio-container .block, .gradio-container .gap {
  background: transparent !important; border: 0 !important; box-shadow: none !important; }
.gradio-container .form { padding: 0 !important; }
#adv > *:not(button) { padding-left: 0 !important; padding-right: 0 !important; }
footer { display: none !important; }

#title h1 { font-family: 'Bitter', Georgia, serif; font-weight: 600; font-size: 2.1rem;
            line-height: 1.15; margin: 0 0 .6rem; color: var(--ink); }
#title p  { max-width: 56ch; font-size: 1.02rem; line-height: 1.55; color: var(--muted); margin: 0; }
.stubnote p { margin: .9rem 0 0; padding-left: .7rem; border-left: 3px solid var(--red);
              font-size: .92rem; color: var(--ink); }

#sentence textarea { font-family: 'Bitter', Georgia, serif; font-size: 1.12rem; line-height: 1.55; }
#gold p { margin: 0; color: var(--muted); font-size: .92rem; }
#kind .wrap { gap: .4rem; }
#actions { gap: .6rem; margin-top: .4rem; }
#actions > * { flex: 0 0 auto !important; min-width: 12rem !important; }
#actions button.secondary { border: 1px solid #9AA6B4 !important; font-weight: 400; }
#adv { border-top: 1px solid var(--rule) !important; border-bottom: 1px solid var(--rule) !important;
       margin: .8rem 0 1rem; }
#adv .icon, #adv .label-wrap .icon { font-size: .65rem; color: var(--muted); }

.rule { border: 0; border-top: 1px solid var(--rule); margin: 1.6rem 0 1.2rem; }

/* results */
#result p, #result div { font-family: 'Fira Sans', ui-sans-serif, system-ui, sans-serif; }
#result .verdict { font-family: 'Bitter', Georgia, serif; font-size: 1.45rem; line-height: 1.4;
                   margin: 0 0 1.4rem; max-width: 34ch; color: var(--ink); }
#result .verdict b { font-weight: 600; }
#result .verdict.flip b:last-of-type { color: var(--red); }
#result .empty { color: var(--muted); font-size: .98rem; margin: 0; }

#result .proof .row { display: grid; grid-template-columns: 8.5rem 1fr; gap: 1rem; padding: .5rem 0;
                      border-top: 1px solid var(--rule); }
#result .proof .who { display: flex; align-items: baseline; gap: .5rem; font-size: .92rem; color: var(--muted); }
#result .proof .row p { font-family: 'Bitter', Georgia, serif; font-size: 1.06rem; line-height: 1.6;
                        margin: 0; color: var(--ink); overflow-wrap: anywhere; }
#result .sw { width: .7rem; height: .7rem; border-radius: 1px; flex: none; transform: translateY(1px); }
#result .sw.blue { background: var(--blue); } #result .sw.red { background: var(--red); }
#result ins { text-decoration-line: underline !important; text-decoration-style: wavy !important;
              text-decoration-color: var(--red) !important; text-decoration-thickness: 1.5px !important;
              text-underline-offset: 5px; background: none !important; }
#result del { color: var(--muted); text-decoration-line: line-through !important;
              text-decoration-color: var(--red) !important; }
#result .proof .count { font-size: .88rem; color: var(--muted); margin: .5rem 0 0; padding-top: .5rem;
                        border-top: 1px solid var(--rule); }

#result .bars { margin-top: 1.5rem; }
#result .bars .row { display: grid; grid-template-columns: 8.5rem 1fr; gap: 1rem; align-items: center;
                     padding: .7rem 0; border-top: 1px solid var(--rule); }
#result .bars .name { font-size: .98rem; }
#result .bars .pair { display: grid; gap: .3rem; }
#result .bars .line { display: grid; grid-template-columns: 1fr 3rem; align-items: center; gap: .6rem; }
#result .bars .bar { display: block; height: .55rem; border-radius: 1px; min-width: 2px; }
#result .bars .bar.blue { background: var(--blue); } #result .bars .bar.red { background: var(--red); }
#result .bars .num { font-size: .9rem; color: var(--muted); font-variant-numeric: tabular-nums; }
#result .bars .line.top .num { color: var(--ink); font-weight: 500; }

@media (max-width: 520px) {
  #title h1 { font-size: 1.7rem; }
  #result .proof .row, #result .bars .row { grid-template-columns: 1fr; gap: .25rem; }
  #result .verdict { font-size: 1.25rem; }
}
"""


# ---------------------------------------------------------------- UI


def build_ui(default_model: str, default_task: str) -> gr.Blocks:
    models = list(load_models())
    tasks = sorted(load_tasks())
    # Gradio 6 moved css from Blocks() to launch().
    kw = {} if GRADIO_MAJOR >= 6 else {"css": CSS}
    with gr.Blocks(title="Same meaning, different words", **kw) as demo:
        gr.Markdown(
            "# Same meaning, different words\n"
            "Type a sentence, damage it the way real people do, and check whether the model "
            "still gives the same answer.", elem_id="title")
        if SETTINGS["stub"]:
            gr.Markdown("Stub mode: predictions come from a keyword stand-in, not a language model.",
                        elem_classes="stubnote")
        turn = gr.State(0)

        text = gr.Textbox(label="Sentence", lines=3, elem_id="sentence",
                          placeholder="I absolutely loved this movie, the acting was fantastic")
        gold = gr.Markdown(elem_id="gold")
        kind = gr.Radio(list(PERTURBATIONS), value="Random typos", label="How to change it", elem_id="kind",
                        info="Random typos swap, drop, add or transpose letters near each other on a keyboard. "
                             "Real misspellings replace words with mistakes people actually make.")
        severity = gr.Slider(0, 50, value=20, step=5, label="Words to change (%)")
        dialect_dd = gr.Dropdown(list(DIALECT_LABELS.values()), value="AAVE", label="Dialect", visible=False)
        with gr.Accordion("Model and task", open=False, elem_id="adv"):
            task = gr.Dropdown(tasks, value=default_task, label="Task")
            model = gr.Dropdown(models, value=default_model, label="Model")
            adapter = gr.Textbox(label="LoRA adapter path (optional)", placeholder="outputs/adapters/...")
            seed = gr.Number(value=13, precision=0, label="Seed")
        with gr.Row(elem_id="actions"):
            run_btn = gr.Button("Compare predictions", variant="primary")
            sample_btn = gr.Button("Load a random tweet")

        gr.HTML('<hr class="rule">')
        result = gr.HTML(EMPTY, elem_id="result")

        kind.change(toggle_controls, kind, [severity, dialect_dd])
        sample_btn.click(random_sample, task, [text, gold])
        task.change(lambda: "", None, gold)
        inputs = [text, task, model, adapter, kind, severity, dialect_dd, seed, turn]
        run_btn.click(run, inputs, [result, turn])
        text.submit(run, inputs, [result, turn])
    return demo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--task", default="sentiment")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--stub", action="store_true", help="Stand-in model: try the UI without a GPU.")
    ap.add_argument("--share", action="store_true", help="Create a public Gradio link.")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    SETTINGS.update(stub=args.stub, load_4bit=args.load_4bit)
    launch_kw = {"css": CSS} if GRADIO_MAJOR >= 6 else {}
    build_ui(args.model, args.task).launch(server_name="0.0.0.0", server_port=args.port,
                                           share=args.share, **launch_kw)


if __name__ == "__main__":
    main()
