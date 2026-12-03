"""Measure warm, single-request inter-token throughput over the local MLX-Serve API."""
import argparse
import json
import os
import time
from pathlib import Path

import requests
from transformers import AutoTokenizer

MODEL_NAME = "MiniCPM5-15B-A2.5B-4bit"
PROMPTS = {
    "中文解释": "向一位刚学编程的人解释为什么需要缓存。用三个具体例子，每个例子都说明读取、命中和失效的过程。",
    "Python 代码": "Write a Python function that merges overlapping intervals. Include type hints, a docstring, and three example calls with their expected outputs.",
}


def measure(session, endpoint, model, input_ids, limit):
    payload = {
        "model": model, "prompt": input_ids, "temperature": 0, "max_tokens": limit,
        "stream": True, "stream_options": {"include_usage": True},
        "frequency_penalty": 0, "presence_penalty": 0, "repetition_penalty": 1.0,
    }
    start = time.perf_counter()
    times, parts, usage = [], [], {}
    with session.post(endpoint + "/completions", json=payload, stream=True, timeout=(10, 240)) as resp:
        if not resp.ok:
            raise RuntimeError((resp.status_code, resp.text[:800]))
        for line in resp.iter_lines(chunk_size=1):
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            data = json.loads(line[6:])
            usage = data.get("usage") or usage
            for choice in data.get("choices", []):
                if choice["finish_reason"] is None:
                    times.append(time.perf_counter())
                    parts.append(choice["text"])
    wall = time.perf_counter() - start
    if usage.get("prompt_tokens") != len(input_ids) or usage.get("completion_tokens") != limit or len(times) < 2:
        raise ValueError((usage, len(times), parts))
    return {
        "input": len(input_ids), "input_ids": input_ids, "n": limit, "chunks": len(times),
        "text": "".join(parts), "ttft_ms": (times[0] - start) * 1000,
        "decode_tps": (limit - 1) / (times[-1] - times[0]), "wall_s": wall, "usage": usage,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode")
    parser.add_argument("--endpoint", default="http://127.0.0.1:19787/v1")
    parser.add_argument("--tokenizer", type=Path, default=Path.home()/".mlx-serve/models/openbmb"/MODEL_NAME)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or Path(__file__).with_name(args.mode + ".json")
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    session = requests.Session()
    session.trust_env = False
    models = session.get(args.endpoint + "/models", timeout=8).json()["data"]
    model = next(entry["id"] for entry in models if entry["id"].split("/")[-1] == os.environ.get("MINICPM5_BENCH_NAME", "MiniCPM5-15B-A2.5B-4bit-Fast"))
    print("model", model, flush=True)
    def run(text, limit):
        ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                      tokenize=True, return_dict=False, enable_thinking=False)
        return measure(session, args.endpoint, model, ids, limit)
    print("warmup", run("Give three reasons why the sky looks blue.", 24)["text"], flush=True)
    rows = []
    for i in range(3):
        for name, prompt in PROMPTS.items():
            row = {"mode": args.mode, "trial": i + 1, "case": name, **run(prompt, 128)}
            rows.append(row)
            print(name, i + 1, round(row["decode_tps"], 2), round(row["ttft_ms"], 1), repr(row["text"][:38]), flush=True)
            output.write_text(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
