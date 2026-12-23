"""Generate reasoning samples with vLLM in a separate process (clean GPU teardown).

Usage (called by the E1 notebook):
  python e1_gen_vllm.py --model DIR --prompts prompts.jsonl --out gens.jsonl \
      --max_tokens 8192 --temperature 0.6 --top_p 0.95 --n 2 --seed 0
prompts.jsonl: one {"id": ..., "prompt": ...} per line (prompt already chat-formatted).
Output: one line per (prompt, sample) with id, sample, text, token_ids, finish_reason.
On a T4 use dtype float16; if vLLM does not start on the GPU, the notebook falls back to HF.
"""
import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    ap.add_argument("--max_model_len", type=int, default=9216)
    ap.add_argument("--dtype", default="float16")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    rows = [json.loads(l) for l in open(args.prompts)]
    llm = LLM(model=args.model, dtype=args.dtype, gpu_memory_utilization=args.gpu_mem,
              max_model_len=args.max_model_len, seed=args.seed, enforce_eager=False)
    sp = SamplingParams(n=args.n, temperature=args.temperature, top_p=args.top_p,
                        max_tokens=args.max_tokens, seed=args.seed,
                        skip_special_tokens=False)
    outs = llm.generate([r["prompt"] for r in rows], sp)
    with open(args.out, "w") as f:
        for r, o in zip(rows, outs):
            for k, c in enumerate(o.outputs):
                f.write(json.dumps({"id": r["id"], "sample": k, "text": c.text,
                                    "token_ids": list(c.token_ids),
                                    "finish_reason": c.finish_reason}) + "\n")


if __name__ == "__main__":
    main()
