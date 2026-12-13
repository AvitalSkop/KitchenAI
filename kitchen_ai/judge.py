"""Optional LLM-as-a-judge (default: google/gemma-3-12b-it).

The judge only scores what the rule-based verifier CANNOT check:
  * recipe_quality (1-5)   - are the steps coherent, complete and in a sensible order?
  * explanation_quality (1-5) - is the yes/no explanation correct, specific and helpful?
  * soft_constraints_ok (bool) - does the answer respect taste / meal-type constraints?

Design choices
  * A model from a DIFFERENT family than the evaluated model (Gemma vs Qwen) reduces
    self-preference bias.
  * The judge sees the gold metadata (feasibility, blockers), i.e. it is a reference-guided
    judge, which is more reliable than reference-free judging.
  * Rubric + JSON output in the style of G-Eval / MT-Bench single-answer grading.
  * Judge reliability is itself measured (scripts/07_meta_eval.py --judge): it must rank
    the gold output above the synthetic negative outputs.
"""
from __future__ import annotations

import json

from .verifier import parse_output

JUDGE_SYSTEM = """You are a strict evaluator of a cooking assistant called Kitchen AI.
You receive the user's message, reference facts computed by an exact solver, and the assistant's JSON answer.
Grade the answer and reply with ONLY a JSON object:
{"recipe_quality": 1-5 or null, "explanation_quality": 1-5, "soft_constraints_ok": true/false, "rationale": "<one sentence>"}

Rubric
- recipe_quality (null if there is no recipe): 5 = coherent, complete, correctly ordered steps that use the listed ingredients and produce the named dish; 3 = usable but with gaps or odd steps; 1 = incoherent or not the named dish.
- explanation_quality: 5 = correct decision with a specific, accurate reason (e.g. names the missing ingredient or violated constraint); 3 = correct but vague; 1 = wrong or contradicts the reference facts.
- soft_constraints_ok: false if the answer ignores a taste (sweet/savory) or meal-type (breakfast/dinner/dessert/snack) constraint of the user, or uses an ingredient the user DISLIKES when it could easily have been avoided; otherwise true."""


def build_judge_messages(ex: dict, output: str) -> list[dict]:
    ref = {"input_is_valid": ex["input_valid"], "correct_decision": ex["gold"]["label"],
           "requested_dish": ex.get("requested_dish"), "constraints": ex.get("constraints"),
           "servings": ex.get("servings"), "user_profile": ex.get("profile"),
           "feasible_dishes_in_reference_kb": ex["gold"]["feasible"][:8],
           "reasons_it_cannot_be_made": ex["gold"]["blockers"]}
    user = (f"### User message\n{ex['input_text']}\n\n### Reference facts\n{json.dumps(ref)}\n\n"
            f"### Assistant answer\n{output}")
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def _as_bool(x) -> bool:
    """Explicit parsing: bool("false") would be True."""
    if isinstance(x, bool):
        return x
    if isinstance(x, str) and x.strip().lower() in ("true", "yes"):
        return True
    if isinstance(x, str) and x.strip().lower() in ("false", "no"):
        return False
    raise ValueError(f"not a boolean: {x!r}")


def parse_judge(text: str) -> dict | None:
    o, _ = parse_output(text)
    if not o:
        return None
    try:
        rq = o.get("recipe_quality")
        return {"recipe_quality": None if rq in (None, "null") else float(rq),
                "explanation_quality": float(o["explanation_quality"]),
                "soft_constraints_ok": _as_bool(o.get("soft_constraints_ok"))}
    except (KeyError, TypeError, ValueError):
        return None


def summarize_judgements(js: list[dict | None]) -> dict:
    ok = [j for j in js if j]
    rq = [j["recipe_quality"] for j in ok if j["recipe_quality"] is not None]
    return {"judge_n": len(js), "judge_parse_rate": len(ok) / len(js) if js else 0.0,
            "judge_recipe_quality": sum(rq) / len(rq) if rq else None,
            "judge_explanation_quality": sum(j["explanation_quality"] for j in ok) / len(ok) if ok else None,
            "judge_soft_constraints_ok": sum(j["soft_constraints_ok"] for j in ok) / len(ok) if ok else None}
