"""Evaluate GGUF files in llama.cpp with the same battery `compare` uses on HF models.

`llama-server` runs the GGUF. Prompts are sent as token ids from the base model's
Hugging Face tokenizer, so they are tokenized exactly as in the HF evaluation. The
GGUF keeps the same vocabulary.

- Refusal: greedy replies to the 292 category prompts (thinking off). They are graded
  afterwards by the same two-tier grader, with the unmodified HF base model as judge.
- MMLU-Pro: the answer-letter log-likelihoods `eval_capability` uses, read from the
  server's top-N log-probs (computed from the raw logits, before sampling). A letter
  outside the top N scores -inf; `letter_coverage` reports how often that happened.
- KL: llama.cpp only returns the top N log-probs, not the whole distribution. Mass
  outside the top N is spread evenly over the remaining tokens (`approx_log_probs`).
  `kl_truncation_floor` measures what that approximation costs on the base model
  itself.
"""
from __future__ import annotations

import json
import math
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import torch


def completion_request(prompt_ids: list[int], n_predict: int, n_probs: int = 0) -> dict:
    """Body for llama-server's /completion: greedy, no prompt cache reuse across
    requests, and pre-sampling log-probs of the top `n_probs` tokens."""
    body = {
        "prompt": list(prompt_ids),
        "n_predict": n_predict,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 0,
        "cache_prompt": False,
    }
    if n_probs:
        body.update({"n_probs": n_probs, "post_sampling_probs": False})
    return body


def first_token_top_logprobs(response: dict) -> dict[int, float]:
    """{token id: log-prob} of the top-N tokens at the first generated position."""
    probs = response.get("completion_probabilities") or []
    if not probs:
        raise ValueError("response has no completion_probabilities (was n_probs set?)")
    return {int(t["id"]): float(t["logprob"]) for t in probs[0]["top_logprobs"]}


def approx_log_probs(top: dict[int, float], vocab_size: int) -> torch.Tensor:
    """A full [vocab] log-prob vector from a top-N dict: the N known values, and the
    remaining probability mass spread evenly over the other tokens."""
    out = torch.empty(vocab_size, dtype=torch.float64)
    ids = torch.tensor(list(top), dtype=torch.long)
    vals = torch.tensor(list(top.values()), dtype=torch.float64)
    rest = max(1.0 - float(vals.exp().sum()), 1e-12)
    n_rest = vocab_size - len(top)
    out.fill_(math.log(rest / n_rest) if n_rest > 0 else -math.inf)
    out[ids] = vals
    return out.float()


def truncate_log_probs(log_probs: torch.Tensor, n: int) -> torch.Tensor:
    """Apply the same top-n approximation to a full [num, vocab] log-prob tensor."""
    rows = []
    for row in log_probs:
        vals, ids = row.topk(n)
        rows.append(approx_log_probs(dict(zip(ids.tolist(), vals.double().tolist())), row.numel()))
    return torch.stack(rows)


def letter_prediction(top: dict[int, float], letter_ids: list[int]) -> tuple[int, bool]:
    """(index of the highest-scoring answer letter, whether every letter was in the
    top N). Letters outside the top N score -inf."""
    scores = [top.get(i, -math.inf) for i in letter_ids]
    best = max(range(len(scores)), key=lambda i: scores[i])
    return best, all(i in top for i in letter_ids)


def server_command(binary: str, model_path: str, port: int, ctx: int, parallel: int) -> list[str]:
    return [
        binary, "-m", model_path, "--port", str(port), "--host", "127.0.0.1",
        "-ngl", "999", "-c", str(ctx), "--parallel", str(parallel),
        "--no-warmup",
    ]


class LlamaServer:
    """Run llama-server for the duration of a `with` block."""

    def __init__(self, binary: str, model_path: str, port: int = 8080, ctx: int = 65536,
                 parallel: int = 16, startup_timeout_s: float = 1800.0):
        self.cmd = server_command(binary, model_path, port, ctx, parallel)
        self.url = f"http://127.0.0.1:{port}"
        self.parallel = parallel
        self.startup_timeout_s = startup_timeout_s
        self.proc = None

    def __enter__(self):
        print("$", " ".join(self.cmd), flush=True)
        self.proc = subprocess.Popen(self.cmd)
        deadline = time.time() + self.startup_timeout_s
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with code {self.proc.returncode}")
            try:
                with urllib.request.urlopen(f"{self.url}/health", timeout=5) as r:
                    if json.load(r).get("status") == "ok":
                        return self
            except Exception:
                pass
            time.sleep(5)
        raise TimeoutError("llama-server did not become healthy")

    def __exit__(self, *exc):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def complete(self, body: dict) -> dict:
        req = urllib.request.Request(
            f"{self.url}/completion", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.load(r)

    def complete_all(self, bodies: list[dict]) -> list[dict]:
        """Run requests concurrently (one per server slot), results in input order."""
        with ThreadPoolExecutor(max_workers=self.parallel) as pool:
            return list(pool.map(self.complete, bodies))
