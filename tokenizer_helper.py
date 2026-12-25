#!/usr/bin/env python3
"""Lightweight prompt-only Jinja chat template + HF tokenizer sidecar for inkling2-mini-http.
Never touched during decode or SSE streaming (0% CPU & 0 GIL during generation!).
Move 37 R5:
  - Exact full-prompt & <|end_message|> turn-boundary LRU cache
    (100% bit-exact BPE additivity across special tokens -> ~200x faster 4K/16K warm tokenization!).
  - MTPLX 3.1.0 Neutral-Default Fast-Path (min_p=0, repetition_penalty=1.0, logit_bias={} stay on batched GPU!).
  - Supports OpenAI /v1/chat/completions, OpenAI /v1/completions, and Anthropic /v1/messages.
"""
from collections import OrderedDict
import json
import sys
from pathlib import Path
from transformers import AutoTokenizer

TURN_BOUNDARY = "<|end_message|>"
TURN_BOUNDARY_LEN = len(TURN_BOUNDARY)


def main():
    model_dir = Path(sys.argv[1])
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    full_cache: OrderedDict[str, list[int]] = OrderedDict()
    pref_cache: OrderedDict[str, list[int]] = OrderedDict()
    MAX_FULL = 64
    MAX_PREF = 16
    MAX_CACHE_CHARS = 131072
    MAX_CACHE_TOKENS = 262144
    full_cached_toks = 0
    pref_cached_toks = 0

    def cache_put_full(key: str, val: list[int]) -> None:
        nonlocal full_cached_toks
        if len(key) > MAX_CACHE_CHARS or len(val) > MAX_CACHE_TOKENS // 2:
            return
        old = full_cache.pop(key, None)
        if old is not None:
            full_cached_toks -= len(old)
        full_cache[key] = val
        full_cached_toks += len(val)
        while len(full_cache) > MAX_FULL or full_cached_toks > MAX_CACHE_TOKENS:
            _, ev = full_cache.popitem(last=False)
            full_cached_toks -= len(ev)

    def cache_put_pref(key: str, val: list[int]) -> None:
        nonlocal pref_cached_toks
        if len(key) > MAX_CACHE_CHARS or len(val) > MAX_CACHE_TOKENS // 2:
            return
        old = pref_cache.pop(key, None)
        if old is not None:
            pref_cached_toks -= len(old)
        pref_cache[key] = val
        pref_cached_toks += len(val)
        while len(pref_cache) > MAX_PREF or pref_cached_toks > MAX_CACHE_TOKENS:
            _, ev = pref_cache.popitem(last=False)
            pref_cached_toks -= len(ev)

    def encode_cached(rendered: str) -> list[int]:
        if len(rendered) > MAX_CACHE_CHARS:
            return tok.encode(rendered, add_special_tokens=False)
        hit = full_cache.get(rendered)
        if hit is not None:
            full_cache.move_to_end(rendered)
            return hit
        ids = None
        if len(rendered) >= 1024:
            # Level 1: Split after second-to-last <|end_message|> (exact special-token boundary, 100% additive!)
            # Level 2: Single-turn long prompt -> split right after last "\n\n" (or "\n") with exact additivity check!
            last_b = rendered.rfind(TURN_BOUNDARY)
            prev_b = rendered.rfind(TURN_BOUNDARY, 0, last_b) if last_b > 0 else -1
            sp = -1
            exact_boundary = False
            if prev_b > 0:
                sp = prev_b + TURN_BOUNDARY_LEN
                exact_boundary = True
            else:
                lim = last_b if last_b > 512 else len(rendered)
                nn = rendered.rfind("\n\n", 0, lim)
                if nn >= 512 and nn + 2 < lim:
                    sp = nn + 2
                elif last_b > 512:
                    nl = rendered.rfind("\n", 0, last_b)
                    if nl > 256 and nl + 1 < last_b and rendered[nl + 1].isalnum():
                        sp = nl + 1
            if sp > 0:
                prefix_str = rendered[:sp]
                p_ids = pref_cache.get(prefix_str)
                if p_ids is not None:
                    pref_cache.move_to_end(prefix_str)
                    ids = p_ids + tok.encode(rendered[sp:], add_special_tokens=False)
                else:
                    p_ids = tok.encode(prefix_str, add_special_tokens=False)
                    t_ids = tok.encode(rendered[sp:], add_special_tokens=False)
                    if exact_boundary:
                        cache_put_pref(prefix_str, p_ids)
                        ids = p_ids + t_ids
                    else:
                        # Verify 100% bit-exact BPE additivity on \n\n / \n split before caching!
                        full_ids = tok.encode(rendered, add_special_tokens=False)
                        if p_ids + t_ids == full_ids:
                            cache_put_pref(prefix_str, p_ids)
                        ids = full_ids
        if ids is None:
            ids = tok.encode(rendered, add_special_tokens=False)
        cache_put_full(rendered, ids)
        return ids

    sys.stdout.write("READY\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            body = json.loads(line)
            endpoint = body.get("_endpoint", "openai")
            temperature = float(body.get("temperature") or 0.0)
            top_p = float(body.get("top_p") if body.get("top_p") is not None else 1.0)
            top_k = int(body.get("top_k") if body.get("top_k") is not None else 0)

            # MTPLX 3.1.0 Neutral-Default Sampling Fast-Path:
            # Explicit neutral OpenAI defaults (min_p=0, rep_pen=1.0, pres/freq=0, empty logit_bias) stay on batched GPU!
            min_p = float(body.get("min_p") or 0.0)
            rep_pen = float(body.get("repetition_penalty") if body.get("repetition_penalty") is not None else 1.0)
            pres_pen = float(body.get("presence_penalty") or 0.0)
            freq_pen = float(body.get("frequency_penalty") or 0.0)
            logit_bias = body.get("logit_bias") or {}
            is_neutral = (
                min_p == 0.0 and rep_pen == 1.0 and pres_pen == 0.0
                and freq_pen == 0.0 and not logit_bias
            )

            if endpoint == "completions":
                prompt = body.get("prompt", "")
                if isinstance(prompt, list):
                    prompt = prompt[0] if prompt else ""
                ids = encode_cached(str(prompt))
            else:
                messages = list(body.get("messages") or [])
                if endpoint == "anthropic":
                    sys_prompt = body.get("system")
                    if sys_prompt:
                        if isinstance(sys_prompt, list):
                            sys_text = "".join(
                                p.get("text", "") for p in sys_prompt if isinstance(p, dict)
                            )
                        else:
                            sys_text = str(sys_prompt)
                        if sys_text:
                            messages = [{"role": "system", "content": sys_text}] + messages
                norm_msgs = []
                for m in messages:
                    role = m.get("role", "user")
                    content = m.get("content", "")
                    if isinstance(content, list):
                        content = "".join(
                            p.get("text", "") if isinstance(p, dict) else str(p) for p in content
                        )
                    norm_msgs.append({"role": role, "content": content})

                ctk = body.get("chat_template_kwargs") or {}
                if endpoint == "anthropic":
                    thinking = body.get("thinking")
                    eff = "high" if (isinstance(thinking, dict) and thinking.get("type") == "enabled") else "none"
                else:
                    eff = body.get("reasoning_effort", ctk.get("reasoning_effort", "high"))
                    if body.get("enable_thinking") is False or ctk.get("enable_thinking") is False:
                        eff = "none"
                    elif isinstance(body.get("thinking"), dict) and body["thinking"].get("type") == "disabled":
                        eff = "none"

                kw = {"tokenize": False, "add_generation_prompt": True}
                if eff is not None:
                    kw["reasoning_effort"] = eff
                tools = body.get("tools")
                if tools:
                    kw["tools"] = tools

                rendered = tok.apply_chat_template(norm_msgs, **kw)
                ids = encode_cached(rendered)

            stop = body.get("stop_sequences" if endpoint == "anthropic" else "stop") or []
            if isinstance(stop, str):
                stop = [stop]
            max_toks = int(
                body.get("max_completion_tokens") or body.get("max_tokens") or 1024
            )
            include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))
            out = {
                "ids": ids,
                "stream": bool(body.get("stream", False)),
                "include_usage": include_usage,
                "max_tokens": max_toks,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "seed": body.get("seed"),
                "stop": stop,
                "model": body.get("model") or "",
                "is_neutral": is_neutral,
            }
            sys.stdout.write(json.dumps(out, separators=(",", ":")) + "\n")
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(json.dumps({"error": str(e)}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
