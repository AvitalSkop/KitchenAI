"""Kitchen AI: pantry-aware recipe assistant (LLM course final project).

Package layout
--------------
knowledge_base  ingredient lexicon + recipe knowledge base (source of ground truth)
units           unit parsing / conversion to canonical base units (g, ml, pcs)
solver          deterministic feasibility solver: can recipe R be made from pantry P under constraints C?
prompts         system prompt (formal input/output contract) + output JSON schema
data_gen        synthetic dataset generation (valid/invalid inputs, gold + negative outputs)
verifier        rule-based verifier that scores a model output against the gold metadata
metrics         aggregate metrics, bootstrap CIs, McNemar test
judge           optional LLM-as-a-judge (e.g. Gemma-3-12B-IT)
inference       batched generation with vLLM (preferred) or Hugging Face transformers
"""
