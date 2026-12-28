#!/usr/bin/env python3
"""
Radiance Local AI Benchmark Suite
1. Long-context scaling + needle retrieval + prefix cache hit (4k / 16k / 32k / 64k)
2. Agentic coding & multi-turn tool calling benchmark
"""

import argparse
import json
import time
import urllib.request
import urllib.error

BASE_URL = "http://127.0.0.1:8081/v1/chat/completions"

FILLER_PARAGRAPH = (
    "In distributed systems and GPU-accelerated inference engines, memory bandwidth "
    "and KV cache management are critical bottlenecks. Tiered expert placement allows "
    "large Mixture-of-Experts models to keep hot experts in VRAM while streaming cold "
    "experts from pinned host memory over PCIe. Speculative decoding further amortizes "
    "memory reads by verifying multiple draft tokens in a single forward pass. "
)


def make_prompt(target_tokens: int, needle: str) -> str:
    # Roughly ~1.3 tokens per word; FILLER_PARAGRAPH is ~60 tokens
    repeats = max(1, target_tokens // 62)
    half = repeats // 2
    parts = [f"[Block {i}] {FILLER_PARAGRAPH}" for i in range(half)]
    parts.append(f"\nIMPORTANT SYSTEM NOTE: The secret verification code is {needle}.\n")
    parts.extend([f"[Block {i}] {FILLER_PARAGRAPH}" for i in range(half, repeats)])
    return "\n".join(parts)


def stream_chat(payload: dict, timeout: int = 300) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        BASE_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft = None
    content_chunks = []
    reasoning_chunks = []
    tool_calls_map = {}
    usage = {}

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            chunk = json.loads(body)
            if "usage" in chunk and chunk["usage"]:
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"):
                if ttft is None:
                    ttft = time.perf_counter() - t0
            if delta.get("content"):
                content_chunks.append(delta["content"])
            if delta.get("reasoning_content"):
                reasoning_chunks.append(delta["reasoning_content"])
            if delta.get("tool_calls"):
                for tc in delta["tool_calls"]:
                    idx = tc.get("index", 0)
                    entry = tool_calls_map.setdefault(
                        idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                    )
                    if tc.get("id"):
                        entry["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["function"]["arguments"] += fn["arguments"]

    total_time = time.perf_counter() - t0
    if ttft is None:
        ttft = total_time
    decode_time = max(1e-6, total_time - ttft)
    comp_toks = usage.get("completion_tokens", 0)
    prompt_toks = usage.get("prompt_tokens", 0)
    decode_tps = (comp_toks / decode_time) if comp_toks > 0 else 0.0

    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_s": round(ttft, 2),
        "total_s": round(total_time, 2),
        "decode_tps": round(decode_tps, 1),
        "content": "".join(content_chunks),
        "reasoning": "".join(reasoning_chunks),
        "tool_calls": [tool_calls_map[k] for k in sorted(tool_calls_map)],
    }


def run_long_context(models: list[str], lengths: list[int]):
    results = []
    for model in models:
        print(f"\n=== Long-Context Benchmark: {model} ===", flush=True)
        # Warmup model load
        _ = stream_chat({
            "model": model,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": 16,
            "reasoning_effort": "none",
            "messages": [{"role": "user", "content": "Hi"}],
        })
        for target_len in lengths:
            needle = f"RAD-{target_len}-X9"
            ctx = make_prompt(target_len, needle)
            messages = [
                {"role": "system", "content": "You are a concise assistant."},
                {
                    "role": "user",
                    "content": (
                        f"{ctx}\n\n"
                        "Question: What is the secret verification code mentioned above? "
                        "State the code and then write a 3-sentence summary of tiered expert placement."
                    ),
                },
            ]
            res = stream_chat({
                "model": model,
                "stream": True,
                "stream_options": {"include_usage": True},
                "max_tokens": 128,
                "temperature": 0.0,
                "reasoning_effort": "none",
                "messages": messages,
            })
            hit = needle in res["content"]
            row = {
                "model": model,
                "target": f"{target_len // 1024}k",
                "cache": "cold",
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "ttft_s": res["ttft_s"],
                "decode_tps": res["decode_tps"],
                "needle_ok": hit,
            }
            results.append(row)
            print(
                f"  [{row['target']} cold] prompt={row['prompt_tokens']} "
                f"gen={row['completion_tokens']} ttft={row['ttft_s']}s "
                f"decode={row['decode_tps']} tok/s needle={'PASS' if hit else 'FAIL'}",
                flush=True,
            )

            # Prefix cache hit test at 32k
            if target_len == 32768:
                messages_cached = list(messages) + [
                    {"role": "assistant", "content": res["content"]},
                    {
                        "role": "user",
                        "content": "Repeat the secret verification code and explain speculative decoding in 2 sentences.",
                    },
                ]
                res2 = stream_chat({
                    "model": model,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "max_tokens": 128,
                    "temperature": 0.0,
                    "reasoning_effort": "none",
                    "messages": messages_cached,
                })
                hit2 = needle in res2["content"]
                row2 = {
                    "model": model,
                    "target": "32k",
                    "cache": "warm",
                    "prompt_tokens": res2["prompt_tokens"],
                    "completion_tokens": res2["completion_tokens"],
                    "ttft_s": res2["ttft_s"],
                    "decode_tps": res2["decode_tps"],
                    "needle_ok": hit2,
                }
                results.append(row2)
                print(
                    f"  [32k warm] prompt={row2['prompt_tokens']} "
                    f"gen={row2['completion_tokens']} ttft={row2['ttft_s']}s "
                    f"decode={row2['decode_tps']} tok/s needle={'PASS' if hit2 else 'FAIL'}",
                    flush=True,
                )
    return results


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a source file from the repository.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run pytest on a specific test file.",
            "parameters": {
                "type": "object",
                "properties": {"test_path": {"type": "string"}},
                "required": ["test_path"],
            },
        },
    },
]

BUGGY_FILE = """\
import time

class TokenBucket:
    def __init__(self, rate: float, capacity: float):
        self.rate = rate
        self.capacity = capacity
        self.tokens = capacity
        self.last = time.monotonic()

    def allow(self, cost: float = 1.0) -> bool:
        now = time.monotonic()
        elapsed = now - self.last
        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False
"""


def run_coding_tool_bench(models: list[str]):
    results = []
    for model in models:
        print(f"\n=== Coding & Tool-Calling Benchmark: {model} ===", flush=True)
        msgs = [
            {
                "role": "system",
                "content": "You are a senior Python engineer. Use the provided tools to inspect code before proposing fixes.",
            },
            {
                "role": "user",
                "content": "Users report that `rate_limiter.py` allows way more requests than configured after idle periods. Please inspect `rate_limiter.py` first.",
            },
        ]
        r1 = stream_chat({
            "model": model,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": 512,
            "temperature": 0.0,
            "reasoning_effort": "high",
            "tools": TOOLS,
            "messages": msgs,
        })
        t1_ok = False
        tc_id = "call_1"
        if r1["tool_calls"]:
            tc = r1["tool_calls"][0]
            tc_id = tc["id"] or "call_1"
            try:
                args = json.loads(tc["function"]["arguments"])
                t1_ok = tc["function"]["name"] == "read_file" and "rate_limiter.py" in args.get("path", "")
            except Exception:
                t1_ok = False

        print(
            f"  [Turn 1 tool_call] ok={t1_ok} ttft={r1['ttft_s']}s "
            f"total={r1['total_s']}s gen={r1['completion_tokens']} decode={r1['decode_tps']} tok/s",
            flush=True,
        )

        # Turn 2: feed file content and ask for root cause + fixed code
        msgs2 = msgs + [
            {
                "role": "assistant",
                "content": r1["content"] or None,
                "tool_calls": r1["tool_calls"] if r1["tool_calls"] else [
                    {"id": tc_id, "type": "function", "function": {"name": "read_file", "arguments": '{"path": "rate_limiter.py"}'}}
                ],
            },
            {
                "role": "tool",
                "tool_call_id": tc_id,
                "content": BUGGY_FILE,
            },
        ]
        r2 = stream_chat({
            "model": model,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": 1024,
            "temperature": 0.0,
            "reasoning_effort": "high",
            "tools": TOOLS,
            "messages": msgs2,
        })
        # Bug is missing `self.last = now`
        fix_ok = ("self.last = now" in r2["content"]) or ("self.last=now" in r2["content"])
        print(
            f"  [Turn 2 bugfix]    ok={fix_ok} ttft={r2['ttft_s']}s "
            f"total={r2['total_s']}s gen={r2['completion_tokens']} decode={r2['decode_tps']} tok/s",
            flush=True,
        )
        results.append({
            "model": model,
            "turn1_tool_ok": t1_ok,
            "turn1_ttft_s": r1["ttft_s"],
            "turn1_tps": r1["decode_tps"],
            "turn2_fix_ok": fix_ok,
            "turn2_ttft_s": r2["ttft_s"],
            "turn2_total_s": r2["total_s"],
            "turn2_gen": r2["completion_tokens"],
            "turn2_tps": r2["decode_tps"],
        })
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["long", "code", "all"], default="all")
    parser.add_argument("--models", nargs="+", default=["qwen4-35b-a3b", "nemochonk-nano"])
    parser.add_argument("--lengths", nargs="+", type=int, default=[4096, 16384, 32768, 65536])
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    output = {}
    if args.suite in ("long", "all"):
        output["long_context"] = run_long_context(args.models, args.lengths)
    if args.suite in ("code", "all"):
        output["coding_tool"] = run_coding_tool_bench(args.models)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
