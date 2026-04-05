import torch
from dataclasses import dataclass
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer

from src.inference.generator import build_chat_prompt


@dataclass
class KVCacheState:
    cache: object = None       # past_key_values tensors from last generate call
    cached_ids: object = None  # token IDs already covered by the cache


def generate_streaming(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    messages: list[dict],
    max_new_tokens: int = 200,
    cache_state: KVCacheState | None = None,
) -> str:
    prompt = build_chat_prompt(tokenizer, messages)
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    full_ids = inputs["input_ids"]

    # Decide whether to use cached KV or do a full recompute
    past_kv = None
    if (cache_state is not None
            and cache_state.cache is not None
            and cache_state.cached_ids is not None):
        cached_len = cache_state.cached_ids.shape[1]
        if (full_ids.shape[1] > cached_len
                and torch.equal(full_ids[0, :cached_len], cache_state.cached_ids[0])):
            # Context is a continuation of the cache — only pass new tokens
            input_ids = full_ids[:, cached_len:]
            # Attention mask must cover cached tokens + new tokens
            attention_mask = torch.ones(1, cached_len + input_ids.shape[1], device="cuda", dtype=torch.long)
            past_kv = cache_state.cache
        else:
            input_ids = full_ids
            attention_mask = inputs["attention_mask"]
    else:
        input_ids = full_ids
        attention_mask = inputs["attention_mask"]

    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    # Only pass past_key_values when we actually have a cache
    generate_kwargs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        streamer=streamer,
        use_cache=True,
        return_dict_in_generate=True,
    )
    if past_kv is not None:
        generate_kwargs["past_key_values"] = past_kv

    with torch.no_grad():
        output = model.generate(**generate_kwargs)

    # Update cache: now covers full_ids + the newly generated tokens
    if cache_state is not None:
        generated_ids = output.sequences[:, input_ids.shape[1]:]
        cache_state.cached_ids = torch.cat([full_ids, generated_ids], dim=1)
        cache_state.cache = output.past_key_values

    # Decode only the generated part (not the input delta)
    generated_tokens = output.sequences[0][input_ids.shape[1]:]
    return tokenizer.decode(generated_tokens, skip_special_tokens=True)
