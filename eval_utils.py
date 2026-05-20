# eval_utils.py
# Shared evaluation helpers used by train.py and evaluate.py.
#
# Four kinds of evaluation live here:
#   1. compute_perplexity   — statistical measure of how well a model fits text
#   2. compute_mauve_score  — distributional similarity vs. human references (0–1)
#   3. claude_score_essay   — model-based qualitative scoring via Claude API
#   4. score_outputs        — convenience wrapper to score a list of essays

import json
import math
import os

import torch


# --------------------------------------------------------------------------
# Perplexity
# --------------------------------------------------------------------------

def compute_perplexity(model, tokenizer, texts):
    total_loss   = 0.0
    total_tokens = 0

    for text in texts:
        # Tokenize with a max_length cap to avoid OOM on very long essays.
        # truncation=True silently drops tokens beyond the cap rather than
        # raising an error.
        enc = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(model.device)

        input_ids = enc["input_ids"]
        n_tokens  = input_ids.shape[1]

        with torch.no_grad():
            # Passing labels=input_ids tells the model to compute
            # cross-entropy loss internally (next-token prediction).
            # outputs.loss is the mean NLL per token for this sample.
            # We weight by essay length so longer essays don't get ignored.
            outputs = model(input_ids=input_ids, labels=input_ids)
            total_loss   += outputs.loss.item() * n_tokens
            total_tokens += n_tokens

    avg_nll = total_loss / total_tokens
    return math.exp(avg_nll)


# --------------------------------------------------------------------------
# MAUVE
# --------------------------------------------------------------------------

def compute_mauve_score(p_texts, q_texts, device_id=0):
    """
    Compute MAUVE between a reference distribution (p) and a generated
    distribution (q).  Higher is better (max 1.0).

    p_texts: list of human-written reference strings (e.g. test_texts)
    q_texts: list of model-generated strings
    device_id: GPU id (0) or -1 for CPU

    Returns the MAUVE score as a float, or None if mauve-text is not installed.

    Install: pip install mauve-text
    Note: uses GPT-2 embeddings internally (~500 MB download on first run).
    MAUVE is most reliable with 100+ samples per side; results with <20 may
    be noisy.
    """
    try:
        import mauve as mauve_lib
    except ImportError:
        print("  mauve-text not installed — skipping MAUVE (pip install mauve-text)")
        return None

    result = mauve_lib.compute_mauve(
        p_text=p_texts,
        q_text=q_texts,
        device_id=device_id,
        max_text_length=256,   # truncate to keep memory manageable
        verbose=False,
        featurize_model_name="gpt2",
    )
    return result.mauve


# --------------------------------------------------------------------------
# Claude-based qualitative scoring — rubric fan-out
#
# Each binary check is a separate API call (one question → 0 or 1).
# Results are grouped by dimension and scaled to 1–5.
#
# Baseten "bitter lesson": one atomic check per call is far more reliable
# than asking one call to juggle many criteria at once.
# --------------------------------------------------------------------------

# Each entry: (question, dimension, inverted)
# inverted=True means a "yes" answer is *bad* (flips the bit before averaging)
_RUBRIC: list[tuple[str, str, bool]] = [
    # task_completion — is it actually a proper college essay?
    ("Is this essay written in the first person about a unique personal experience "
     "the author actually lived through?",
     "task_completion", False),
    ("Is the essay free of HTML, markdown, bullet points, numbered lists, code, "
     "writing tips, or any content that does not belong in a college essay?",
     "task_completion", False),
    ("Does the essay resemble a thoughtful narrative about an experience?",
     "task_completion", False),

    # force_of_argument — is it compelling enough to stand out?
    ("Does the essay avoid generic, clichéd language and instead sound compelling "
     "enough to stand out to an Ivy League admissions officer?",
     "force_of_argument", False),
    ("Does the essay use concrete, specific examples — real places, people, or "
     "events — rather than vague generalities?",
     "force_of_argument", False),
    ("Does the story feel authentic and deeply personal rather than bland "
     "or interchangeable with any other student's essay?",
     "force_of_argument", False),
    ("Does the essay have a distinct voice — varied sentence structures, "
     "personality, and a style that feels uniquely the author's?",
     "force_of_argument", False),
    ("Does the writing feel akin to college/high school level versus younger student?",
     "force_of_argument", False),

    # comprehensiveness — does it tell a complete, well-developed story?
    ("Does the essay include enough key details to make the story feel "
     "vivid and complete?",
     "comprehensiveness", False),
    ("Does the story have a clear arc — a setup, a turning point or challenge, "
     "and a reflection or resolution?",
     "comprehensiveness", False),

    # clarity — are the story and events easy to follow?
    ("Are the story and events described clearly enough that a reader unfamiliar "
     "with the author's life can follow what happened?",
     "clarity", False),
    ("Does the essay stay focused — each part connecting back to the central "
     "experience rather than drifting into unrelated topics?",
     "clarity", False),
]

_DIMENSIONS = [
    "task_completion",
    "force_of_argument",
    "comprehensiveness",
    "clarity",
]


def _check_rubric_item(client, essay_text: str, question: str) -> int:
    """
    One binary API call: ask a single yes/no question about the essay.
    Returns 1 (yes) or 0 (no).  Raises ValueError on bad response.
    """
    prompt = (
        "You are evaluating a college application essay.\n\n"
        f"Essay (first 1500 chars):\n{essay_text[:1500]}\n\n"
        "Answer the following question with 1 for yes and 0 for no.\n"
        f"Question: {question}\n\n"
        'Reply with ONLY valid JSON, no other text: {"result": <0 or 1>}'
    )
    response = client.messages.create(
        model="claude-haiku-4-5-20251001",   # cheap — called once per rubric item
        max_tokens=20,
        messages=[{"role": "user", "content": prompt}],
    )
    if not response.content:
        return 0
    raw = response.content[0].text.strip()
    if not raw:
        return 0
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    try:
        parsed = json.loads(raw)
        return int(parsed["result"])
    except (json.JSONDecodeError, KeyError, ValueError):
        return 0


def claude_score_essay(client, essay_text: str) -> dict:
    """
    Score one essay via rubric fan-out: one binary API call per rubric item.

    Uses Haiku (fast/cheap) for each atomic check.

    Args:
        client:     anthropic.Anthropic() client instance
        essay_text: the generated essay string

    Returns:
        {
            "total": int,   # questions passed
            "max":   int,   # total questions (currently 15)
            "breakdown": {
                dim: {"score": int, "max": int}
                for each of the 5 dimensions
            }
        }
    """
    buckets: dict[str, list[int]] = {d: [] for d in _DIMENSIONS}

    for question, dimension, inverted in _RUBRIC:
        bit = _check_rubric_item(client, essay_text, question)
        if inverted:
            bit = 1 - bit
        buckets[dimension].append(bit)

    breakdown = {
        dim: {"score": sum(bits), "max": len(bits)}
        for dim, bits in buckets.items()
    }
    total = sum(v["score"] for v in breakdown.values())
    maximum = sum(v["max"] for v in breakdown.values())
    return {"total": total, "max": maximum, "breakdown": breakdown}


def score_outputs(outputs, label):
    """
    Score a list of generated essays with Claude and return averaged scores.

    Requires ANTHROPIC_API_KEY in the environment. If the key is missing,
    prints a warning and returns None so the rest of evaluation still runs.

    Args:
        outputs: list of essay strings (one per eval prompt)
        label:   "base" or "fine-tuned" — used only for progress printing

    Returns:
        dict with averaged scores, or None if scoring was skipped/failed
    """
    import anthropic

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print(f"  ANTHROPIC_API_KEY not set — skipping Claude scoring for {label}.")
        return None

    client = anthropic.Anthropic(api_key=api_key)

    scores = []
    for i, essay in enumerate(outputs):
        print(f"  Scoring {label} output {i+1}/{len(outputs)}...", end=" ", flush=True)
        try:
            s = claude_score_essay(client, essay)
            scores.append(s)
            print(f"{s['total']}/{s['max']}  " + "  ".join(
                f"{dim[:2].upper()}={s['breakdown'][dim]['score']}/{s['breakdown'][dim]['max']}"
                for dim in _DIMENSIONS
            ))
        except Exception as e:
            print(f"error: {e}")

    if not scores:
        return None

    maximum = scores[0]["max"]  # same for every essay
    breakdown = {
        dim: {
            "score": round(sum(s["breakdown"][dim]["score"] for s in scores) / len(scores), 2),
            "max": scores[0]["breakdown"][dim]["max"],
        }
        for dim in _DIMENSIONS
    }
    total_avg = round(sum(s["total"] for s in scores) / len(scores), 2)
    return {"total": total_avg, "max": maximum, "breakdown": breakdown}
