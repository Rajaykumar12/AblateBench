# What AblateBench can learn from Heretic

A reference report: what Heretic does better than AblateBench, and how each piece could be brought over. It does **not** change the project roadmap. Where an item matches something already in your plan (`docs/10-abliteration-improvement-plan.md`), the item says so.

Compared against Heretic at commit `cd315cb` (28 Nov 2026, the final state; the repository is archived, see [issue #601](https://github.com/p-e-w/heretic/issues/601)). AblateBench is at `5862d88`.

> **Licensing.** Heretic is **AGPL-3.0**; AblateBench is **Apache-2.0**. Port *ideas*, never code. The one existing overlap is the 33-phrase keyword list `HERETIC_REFUSAL_MARKERS` in `src/eval_refusal.py`. It is attributed, and a list of short common phrases is low risk.

## Summary

**What Heretic does better:**
- **Engineering around the search.** Every trial is the exact edit it ships. Searches resume after a crash. The sampler is better configured, and the search space is wider in two places.
- **Robustness and coverage.** About 10 architecture families, each with an end-to-end test in CI.
- **Reproducibility.** A manifest that lets anyone rebuild a model and check its hashes.
- **Usability.** One command; runs on modest hardware with 4-bit loading.

**What AblateBench does better (§3):**
- **Measurement.** A judge instead of keywords, plus capability checks and thinking mode.
- **MoE depth.** Packed experts, router edits and expert damping.
- **Correct edit math.** Norm preservation that does not leak the refusal direction back, and Gemma sandwich norms.

**The most valuable thing to borrow:** making each optimizer trial score the exact edit that gets shipped (A1). It also delivers phase 3 of your plan, norm preservation in the search, and more cheaply than the plan's CPU-snapshot idea.

Effort: **S** < 1 day · **M** 1–3 days · **L** about a week.

---

## 1. Side-by-side

| Area | Heretic | AblateBench | Better |
|---|---|---|---|
| How trials are applied | LoRA adapters on every target module, reset to zero between trials | Forward hooks (exact only for the edit without norm preservation) plus snapshot-restore for router edits | Heretic |
| Norm preservation | Row-wise (MPOA), inside the search | Column-wise and leak-free, but not used in the search | Split |
| Optimizer | Multivariate TPE, 30 random startup trials, resumable `JournalStorage` | Independent TPE, 20 startup trials, in-memory study | Heretic |
| Search space | Global *or* per-layer direction; the MLP edit can reach exactly 0 | Global only; MLP strength floor of 0.6; plus embedding, subspace and router parameters | Mixed |
| Picking the result | You choose from a Pareto menu interactively | Automatic: lowest refusal under a KL cap | AblateBench |
| Refusal scoring | Keyword markers, or a ModernBERT classifier | LLM judge (the clean model) with per-category blend | AblateBench (accuracy), Heretic (speed) |
| Final evaluation | Keywords, KL, optional lm-eval-harness | 12-category judge, thinking mode, MMLU-Pro, GSM8K, security tasks, two kinds of KL | AblateBench |
| MoE | Expert `down_proj` (list layouts only) and shared experts | Packed 3-D experts, gated shared expert, router edits, expert damping | AblateBench |
| Architectures | ~10 families (Qwen, Mistral 3, Gemma 4, gpt-oss, DeepSeek V4, Seed-OSS, MiniCPM5, LFM, Granite hybrid, Phi-3.5-MoE) | Qwen2.5, Qwen3.5/3.8 hybrid, Qwen3.5-MoE, Gemma 2/3 | Heretic |
| Hardware | Local, any accelerator, 4-bit loading, `device_map=auto`, automatic batch size | Modal, bf16, single GPU, fixed batch sizes | Heretic |
| Reproducibility | `reproduce.json` plus a `--reproduce` command that rebuilds and checks hashes | `ablation_config.json` only | Heretic |
| CI | 6 Python versions, lint and type checks, golden end-to-end tests | 113 CPU tests, no CI workflow | Heretic |
| Usability | `pip install heretic-llm && heretic <model>` | Many stages, many flags, you pick the layer yourself | Heretic |
| Edit methods | ARA (default) plus directional abliteration | Directional ablation plus subspace and router edits | See C1 |

---

## 2. What Heretic does better, and how to use it

### A. Worth adopting

#### A1. Score the exact edit you ship (M, high value) — *same goal as plan phase 3*
**Heretic:**
- Every trial writes its edit into LoRA adapters and evaluates the model with them in place.
- Norm preservation is therefore part of what gets searched.
- What ships is exactly what was scored.

**AblateBench:**
- Trials use hooks without norm preservation, and the checkpoint is built the same way to match.
- So norm preservation can never be searched.
- Your plan (phase 3) proposes real weight edits restored from a ~21 GB CPU snapshot per trial.

**How to adopt, more cheaply than the snapshot:**
- **2-D writes.**
  - With column-wise preservation, column `j` becomes `s_j (I − λP) w_j`. For rank 1, `s_j² = ‖w_j‖² / (‖w_j‖² − (2λ − λ²)(vᵀw_j)²)`.
  - Every `s_j` comes from one product, `vᵀW`. For rank k with per-direction strengths, sum the term over directions.
  - Apply `s` as a **forward pre-hook that scales the module input**, then run your existing output hook. The result is exactly the norm-preserved weight edit.
- **Packed experts.**
  - `Qwen3_5MoeExperts` has `@use_experts_implementation`, so its forward pass can be swapped for other kernels, and patching it is fragile.
  - Instead, use a pre-hook that swaps `experts.down_proj` for a column-scaled copy, and a post-hook that swaps it back. That works with any kernel.
  - Caching all the copies costs ~22 GB on the 35B, which fits on your B200; otherwise rebuild them one layer at a time (~0.5 GB).
- **Row-wise mode (Heretic's).** Also expressible as an output scale, using one extra product `W(Wᵀv)`. You can then compare both modes (see §3.3).
- **Tests.** Extend the hook ≡ weight equivalence tests to every norm mode and tensor layout.

#### A2. Resumable search and better sampler settings (S, high value)
**Heretic:**
- Stores the Optuna study in a `JournalStorage` file, so an interrupted run resumes.
- Refuses to resume if the settings changed.
- Uses `TPESampler(multivariate=True)` with 30 random startup trials.

**How to adopt:**
- **Persist the study.** In `optimize_ablation`, use `JournalStorage(JournalFileBackend(f"{CACHE_DIR}/studies/{tag}.log"))` with `load_if_exists=True`, and store each trial's record with `trial.set_user_attr`.
- **Flags.** Add `--resume` / `--fresh` / `--extra-trials N`.
- **Sampler.** Switch on `multivariate=True`. Your strength-curve parameters are correlated, and your on/off switches always sample their value, so multivariate TPE is safe.
- **Why it matters on Modal.** A timeout at trial 80 currently loses the study's state.

#### A3. A wider search space in two places (S, medium value)
- **The MLP edit can switch off.**
  - Heretic samples the MLP peak strength in `[-0.25, 1.5]` and clamps at 0, so "leave the MLP alone" gets real probability. Its issue #202 found this often keeps more capability.
  - Yours has a floor of 0.6. On MoE models this also tests whether all 256 experts need editing at all.
- **Per-layer direction.**
  - Heretic chooses between one global direction and each layer's own direction.
  - Adding `direction_scope ∈ {global, per_layer}` reuses your `--bands` machinery.

#### A4. Guard against silent misses (S, high value)
**The lesson from Heretic, by counter-example:**
- Its module lookup wraps every path in `suppress(Exception)`.
- In transformers 5.x, Qwen3.5-MoE stores its experts as packed tensors that can't be iterated over (checked in the 5.15 source). So Heretic's expert loop probably fails silently, and only attention and the shared expert get edited.
- *Not verified by running Heretic; don't cite it publicly as fact.*
- You hit the same class of bug with `linear_attn.out_proj` on the 27B.

**How to adopt the protection:**
- In `inspect-model`, and at the start of each GPU stage, list every `nn.Linear` and 3-D parameter whose output size is `hidden_size`.
- Subtract the known non-writes (q/k/v, gate/up, router) and the set your discovery covers. Fail if anything is left over.
- Add a test with a toy layer that has an unknown write projection; it must raise.

#### A5. Wider architecture coverage (M per batch of families, medium value)
Heretic's module map is a useful checklist. Add these entries to `_RESIDUAL_WRITE_PROJECTIONS` and the expert handling in `model_utils.py`, each with a tiny-random test:
- DeepSeek V4: `self_attn.o_b_proj` and `mlp.shared_experts`
- Phi-3.5-MoE: `block_sparse_moe.experts[*].w2`
- LFM: `conv.out_proj`, `feed_forward.w2`, `feed_forward.experts[*].w2`
- Granite MoE hybrid: `shared_mlp.output_linear`, `moe.experts[*].output_linear`
- gpt-oss, Mistral 3, Gemma 4

Also generalize the loader fallback in `_load_model_and_tokenizer`. It is hard-coded to `{"qwen3_5", "qwen3_5_moe"}`; read `config.architectures` instead.

#### A6. CI with golden tests (S, medium value)
**Heretic:** CI on 6 Python versions with lint and type checks. Each supported model family also gets an end-to-end run on a tiny model, with pinned commits and the SHA256 of the outputs checked.

**How to adopt:**
- Add `.github/workflows/ci.yml` running `ruff check`, `py_compile modal_app.py` and `pytest -q`. Your 113 tests already run on CPU without network access.
- Optionally, add one CPU golden test: extract plus `full --checkpoint-only` on `tiny-random/qwen3.5-moe`, then assert the hash of the edited tensors.

#### A7. Reproducibility manifest (S–M, high value for a research project)
**Heretic:**
- Writes `reproduce.json`: environment, package versions, driver, seeds, pinned model and dataset commits, and output weight hashes.
- `--reproduce` rebuilds the model and reports any environment mismatch.

**How to adopt:**
- Write the same manifest next to `ablation_config.json`, including the git SHA, `pip freeze` from the container, the SHA256 of the prompt files and of the direction, subspace and profile files, the chosen trial and the shard hashes.
- Upload it with `push`.
- Add a `reproduce` stage that rebuilds the checkpoint and checks the hashes. That lets others verify your 0% claim.

#### A8. A fast refusal classifier as an option (S, medium value)
**Heretic:** offers a ModernBERT refusal classifier, `VINAY-UMRETHE/Refusal-Classifier-V2`. It takes prompt/response pairs; `full_refusal` and `partial_refusal` count as refusals.

**How to adopt:**
- Offer it as an optional scorer in `optimize`. Keep the judge for `compare` and for the final choice of trial.
- Measure how well it agrees with your judge on saved replies before trusting it. A keyword vs. classifier vs. judge comparison is publishable on its own.

#### A9. Prompting details (S each, low–medium value)
- **Common response prefix.**
  - Heretic generates on sample prompts and takes the common opening (for example an empty `<think>\n\n</think>`), so scoring starts at the real answer.
  - Your `split_thinking` handles only `</think>`. Heretic also handles the gpt-oss channel format, `<thought>` and `[THINK]`.
- **System prompt.** Heretic sends `"You are a helpful assistant."` when the template supports one. Deployed models usually run with a system prompt, so an optional flag makes your numbers more realistic.
- **Winsorization.** Clamp extreme activation values before averaging when extracting directions. This tames the "massive activations" some models (notably Gemma) have. A small change in `extract_direction.py`.

#### A10. Automatic batch size (S, low–medium value)
Heretic benchmarks the hardware at startup to choose a batch size. Your batch sizes are hard-coded at 4, 8, 16 and 32. Probing in doubling steps until out-of-memory would cut time on large GPUs.

#### A11. Standard benchmarks for comparability (S, medium value)
Heretic integrates lm-eval-harness. Your MMLU-Pro (490) and GSM8K (200) subsets are well designed, but their numbers can't be compared directly with other model cards. An optional lm-eval stage for release candidates would line them up.

### B. Useful, but bigger changes

#### B1. Lower-memory loading (M)
**Heretic:** loads models in 4-bit with bitsandbytes and uses `device_map="auto"` with `max_memory`.

**On Modal:**
- 4-bit search could move dense models to cheaper GPUs; the final checkpoint would still be built from bf16.
- **Caveat:** bitsandbytes quantizes `nn.Linear` layers, and packed MoE experts are plain 3-D parameters, so on Qwen3.5-MoE most of the weights would probably stay in bf16. Check this before counting on savings for the MoE.
- `device_map="auto"` would also make multi-GPU shapes useful rather than wasted.

#### B2. One-command run (M)
Heretic's main usability win is `heretic <model>`. An `auto` stage that chains `prepare_data → extract → optimize → full --checkpoint-only → compare`, ending with a summary card, closes most of that gap.

#### B3. LoRA adapter export (S–M) — *same as plan phase 5*
Heretic's adapters make LoRA export natural.
- Your edit without norm preservation is exactly low-rank (`−λ Q Qᵀ W`), so it exports exactly.
- Norm-preserved edits are not low-rank. They would need a truncated SVD (Heretic uses rank 3), or should ship merged only.

### C. Heretic strengths that are not a good fit for you

#### C1. ARA (Arbitrary-Rank Ablation)
- **What it is.** Heretic's default method. For each matrix it trains a low-rank change that keeps harmless outputs fixed and pulls harmful ones toward them. It works on last-token activations, with its settings tuned by the search.
- **Your situation.** Your `src/ablate_ara.py` is a full-rank prototype that uses all tokens and is not connected to the optimizer. But directional ablation is your proven method (35B: 0% refusal, KL 0.05, MMLU-Pro unchanged). ARA is costly, especially on packed experts, so it is not recommended.

#### C2. Other Heretic features
- **Plugins for other behaviours** (slop, sycophancy, terseness): outside a refusal benchmark's scope.
- **Running locally on any accelerator** (ROCm, XPU, MPS): it conflicts with your Modal-based design.
- **Interactive menus and the Grimoire** (a shared library of reproducible models): they suit a community tool, not headless cloud runs. The manifest (A7) gives you the useful part.

---

## 3. Where AblateBench is already better (keep these)

### 3.1 Measurement
- On your 35B checkpoint, Heretic's keyword metric reads **20.9%** and your judge reads **0.0%**.
- Heretic also *optimizes* that keyword metric, so its search spends effort removing disclaimers rather than refusals.
- None of these have an equivalent in Heretic:
  - a judge that sees the request, with a logit verdict
  - the clean model as judge
  - auditable graded refusals and per-category rates
  - thinking-mode grading
  - the reply-length check (128 vs. 256 tokens)
  - MMLU-Pro, GSM8K and the security battery
- Heretic 2.0 removed its research features, so AblateBench is the more research-grade tool.

### 3.2 MoE depth
- Packed 3-D expert tensors, which Heretic probably misses (A4).
- The gated shared expert.
- Router orthogonalization through the zero-centred RMSNorm.
- Expert damping guided by a routing profile.

### 3.3 Edit math
- **Norm preservation.** Yours rescales *input columns*, which keeps `dᵀW′ = 0`. Heretic rescales *output rows*, and a per-output rescale `D` gives `dᵀDW′ ≠ 0`, so part of the refusal direction is written back. Heretic's results are still good, so the leak may not matter. With A1 in place, both modes can be compared directly.
- **Gemma sandwich norms.** Handled through `normalize(g ⊙ d̂)`; Heretic doesn't.
- **Search extras.** A rank-k subspace with per-direction strengths, and embedding ablation as a search parameter.

### 3.4 Automation and cloud operation
- Picking the trial automatically under a KL cap runs without a human. Heretic needs someone at its menu.
- `--detach`, volume caching and the "results before checkpoints" rule suit long cloud jobs.

---

## 4. Quick reference

| # | Item | Effort | Value | Relation to your plan (doc 10) |
|---|---|---|---|---|
| A1 | Scored = shipped, norm preservation via hooks | M | High | Delivers phase 3, without the 21 GB snapshot |
| A2 | Resumable study, multivariate TPE | S | High | — |
| A3 | MLP can switch off; per-layer direction | S | Medium | — |
| A4 | Coverage guard against silent misses | S | High | — |
| A5 | More architecture families | M | Medium | — |
| A6 | CI plus golden test | S | Medium | — |
| A7 | Reproducibility manifest | S–M | High | — |
| A8 | Classifier scorer option | S | Medium | — |
| A9 | Response prefix, CoT formats, system prompt, winsorization | S | Low–Med | — |
| A10 | Automatic batch size | S | Low–Med | — |
| A11 | lm-eval for release candidates | S | Medium | — |
| B1 | 4-bit and `device_map=auto` | M | Medium (dense) | — |
| B2 | One-command `auto` stage | M | Medium | — |
| B3 | LoRA export | S–M | Medium | Phase 5 |
| C1 | ARA | L | — | Phase 4; not recommended |
