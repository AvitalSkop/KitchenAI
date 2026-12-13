"""Batched generation: vLLM (fast, preferred) or Hugging Face transformers (fallback).

Decoding is greedy (temperature 0) so that evaluation is deterministic and the
before/after comparison is not confounded by sampling noise.
"""
from __future__ import annotations

from typing import Sequence


def generate(model: str, conversations: Sequence[list[dict]], adapter: str | None = None,
             backend: str = "vllm", max_new_tokens: int = 1024, batch_size: int = 16,
             tensor_parallel: int = 1, gpu_memory_utilization: float = 0.85, max_model_len: int = 4096,
             enable_thinking: bool = False, load_in_4bit: bool = False, lora_rank: int = 64,
             dtype: str = "bfloat16") -> list[str]:
    """dtype: 'bfloat16' (Ampere+ GPUs: A100, RTX 30xx/40xx, H100, L4...) or 'float16' (V100, T4, RTX 20xx)."""
    if backend == "vllm":
        return _generate_vllm(model, conversations, adapter, max_new_tokens, tensor_parallel,
                              gpu_memory_utilization, max_model_len, enable_thinking, lora_rank, dtype)
    return _generate_hf(model, conversations, adapter, max_new_tokens, batch_size, enable_thinking, load_in_4bit,
                        dtype)


def _generate_vllm(model, conversations, adapter, max_new_tokens, tp, gpu_mem, max_len, enable_thinking,
                   lora_rank, dtype):
    import os
    # FlashInfer's sampler is JIT-compiled with nvcc on first use and fails on machines whose CUDA toolkit does
    # not match torch's build. Greedy decoding does not need it, so use vLLM's own PyTorch sampler.
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from vllm import LLM, SamplingParams

    kw = {}
    lora_req = None
    if adapter:
        from vllm.lora.request import LoRARequest
        kw = {"enable_lora": True, "max_lora_rank": lora_rank}
        lora_req = LoRARequest("kitchen_ai", 1, adapter)
    # KITCHEN_ATTENTION_BACKEND (e.g. TRITON_ATTN or FLASH_ATTN) forces vLLM's attention backend. Used for the judge:
    # for Gemma-3 vLLM may pick FlashInfer, whose kernels are JIT-compiled with nvcc and fail when nvcc is too old.
    attn = os.environ.get("KITCHEN_ATTENTION_BACKEND")
    if attn:
        try:
            llm = LLM(model=model, tensor_parallel_size=tp, gpu_memory_utilization=gpu_mem, max_model_len=max_len,
                      dtype=dtype, seed=0, attention_backend=attn, **kw)
        except TypeError:  # older vLLM: no attention_backend argument, it reads the environment instead
            os.environ["VLLM_ATTENTION_BACKEND"] = attn
            llm = LLM(model=model, tensor_parallel_size=tp, gpu_memory_utilization=gpu_mem, max_model_len=max_len,
                      dtype=dtype, seed=0, **kw)
    else:
        llm = LLM(model=model, tensor_parallel_size=tp, gpu_memory_utilization=gpu_mem, max_model_len=max_len,
                  dtype=dtype, seed=0, **kw)
    sp = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    outs = llm.chat(list(conversations), sp, lora_request=lora_req, use_tqdm=True,
                    chat_template_kwargs={"enable_thinking": enable_thinking})
    return [o.outputs[0].text for o in outs]


def _generate_hf(model, conversations, adapter, max_new_tokens, batch_size, enable_thinking, load_in_4bit, dtype):
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tdtype = getattr(torch, dtype)
    kw = {"dtype": tdtype, "device_map": "auto"}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=tdtype)
    m = AutoModelForCausalLM.from_pretrained(model, **kw)
    if adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter)
    m.eval()
    texts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True,
                                     enable_thinking=enable_thinking) for c in conversations]
    out = []
    for i in tqdm(range(0, len(texts), batch_size), desc="generate"):
        batch = tok(texts[i: i + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(m.device)
        with torch.no_grad():
            gen = m.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        out += tok.batch_decode(gen[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
    return out
