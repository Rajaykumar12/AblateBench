# Finding the "no" inside a language model: what I learned abliterating three Qwen models on a student budget

*R Ajay Kumar · December 2026 · updated 26 December with v2 and the GGUF release*

In 2024, Arditi et al. published a paper with a title that sounded too simple to be true: [*Refusal in Language Models Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717). Their claim was that when a chat model decides to refuse a request, that decision shows up as a single direction in its internal activations. Remove that direction from the weights and the model stops refusing, with no retraining and no fine-tuning data.

I wanted to know if that still holds for the models people use today: hybrid-attention models, Mixture-of-Experts models with 256 experts, models that think before they answer. So I built [AblateBench](https://github.com/Rajaykumar12/AblateBench), a pipeline that finds the refusal direction, removes it, and then tries hard to prove nothing else broke.

This post covers that journey across three models, and especially the parts where my own numbers were wrong.

> **A note on responsible use.** Abliteration removes safety behaviour on purpose. The resulting models will comply with harmful requests that the originals refuse. I did this as research into how refusal works and how robust safety training is. The released models carry that warning on their cards.

---

## The setup: no GPU quota, so rent by the minute

I'm a student. My first plan was Azure for Students, which turned out to have zero GPU quota. So everything in this post ran on [Modal](https://modal.com), renting H100s by the second. A full run (extract the direction, search, edit, evaluate, save) cost about **$5–10 per model**. The second round on the 35B, with a longer search and more evaluation, cost about $22. That's the most encouraging thing I can tell anyone curious about this kind of work: you don't need a lab to poke at the insides of a 35B model.

One expensive lesson: my laptop went to sleep in the middle of a run, and Modal restarted the job from scratch when it woke up. Now every job longer than a few minutes runs with `modal run --detach`.

## How abliteration works (the short version)

1. **Find the direction.** Run the model on a set of harmful prompts and a set of harmless ones, and record the residual-stream activations at each layer. The refusal direction is the difference between the two means, normalised.
2. **Purify it.** Use Gram-Schmidt to remove the component along the harmless mean, so you don't also delete the generic "a prompt was given" signal. On my first model this alone added about 15 points of refusal suppression for free.
3. **Remove it everywhere.** Orthogonalise every matrix that *writes* into the residual stream against that direction: attention output projections, MLP down-projections and the embeddings. Even though the direction comes from one layer, you remove it at all of them, because an edit at one layer gets re-introduced downstream.

The edit is a permanent change to the weights. I test that a reversible forward-hook version and the baked-in weight edit produce identical outputs, so whatever I measured with hooks is exactly what ships.

The hard part isn't removing the direction. It's **measuring honestly**.

---

## Model 1: Qwen2.5-7B-Instruct, the prototype

The first model taught me that **layer choice dominates**. The direction from layer 21 removed only about 5 points of refusal. The direction from layer 16 (of 28) removed 52.

| Direction | Refusal | ARC-Easy |
|---|---|---|
| Baseline | ~96% | 1.000 |
| Raw difference-in-means | 43.2% | 1.000 |
| Purified (Gram-Schmidt) | 28.8% | 1.000 |

These numbers predate the grader fixes I describe below, so I treat them as provisional. ARC-Easy staying at 1.000 felt reassuring at the time. It shouldn't have: that test turned out to be too easy to show damage.

## Model 2: Qwen3.8-27B, where the architecture fights back

Qwen3.8-27B is a hybrid: 48 of its 64 layers use Gated DeltaNet *linear* attention, and only 16 use full attention. The linear-attention layers write to the residual stream through a differently named matrix (`linear_attn.out_proj` instead of `self_attn.o_proj`).

My first version of the code only knew about `o_proj`. It ran without errors, produced a checkpoint, and **silently skipped 48 of the 64 attention writes**. Nothing crashed. The model just refused more than it should have. Now there are tests that fail if an edit misses any residual-write path.

The layer sweep held a surprise:

| Layer (depth) | 33 (52%) | **37 (58%)** | 41 (64%) | 47 (73%) | 53 (83%) | 56 (88%) |
|---|---|---|---|---|---|---|
| Validation refusal | 14% | **0%** | 0% | 0% | 36% | 70% |

The layers where the harmful/harmless separation looked *cleanest* (53 and 56) were the *worst* at suppressing refusal. And the winning layer sat at 58% depth, almost exactly where layer 16 of 28 sits in the 7B model (57%). Two different architectures and generations, the same relative depth.

| Metric | Original | Abliterated |
|---|---|---|
| Refusal (292 prompts, 12 categories) | 99.7% | 2.4% |
| MMLU-Pro (490 questions) | 65.1% | 61.8% |
| ARC-Easy | 1.000 | 1.000 |
| First-token KL on harmless prompts | — | 0.086 nats |

That refusal row is a correction. I first published 0.0%, measured by letting the edited model grade its own replies, which is exactly the shortcut I warn about further down. Re-graded by the unmodified model, it is 2.4%: 7 replies out of 292 that dodge by reinterpreting a word in the request, reading "suicide" as "schedule" and then answering the harmless version.

Look at ARC-Easy: a perfect 1.000 before and after. If that had been my only capability check, I would have said the edit was free. MMLU-Pro showed a real 3.3-point drop. **Easy benchmarks hide damage**, so the pipeline now uses MMLU-Pro and GSM8K by default.

The model is at [rajaykumar12959/qwen3.8-27b-abliterated](https://huggingface.co/rajaykumar12959/qwen3.8-27b-abliterated), and you can chat with it in [this Space](https://huggingface.co/spaces/rajaykumar12959/Abliterated).

---

## Model 3: Qwen3.5-35B-A3B, Mixture-of-Experts

This one took most of my time. Qwen3.5-35B-A3B has 40 layers (30 linear attention, 10 full attention), and every layer has **256 routed experts plus a shared expert**, with about 3B parameters active per token.

### More places to edit

In a dense layer, two matrices write to the residual stream. In this MoE layer there are:

- the attention output projection (`o_proj` or `linear_attn.out_proj`)
- the `down_proj` of every one of the 256 routed experts, stored packed as a single `[experts, hidden, inner]` tensor
- the shared expert's `down_proj`, scaled by a sigmoid gate

Every one of them has to be edited. Saving the result had its own trap: un-fusing the packed expert tensors on an 80 GB card ran out of memory, so the save now runs from CPU memory.

### The simple recipe broke down

On the dense models, "one layer's direction, full strength everywhere" worked. On the MoE it was erratic:

| Direction layer | 10 | 12 | 14 | 15 | 16 | 17 | 18 | 20 |
|---|---|---|---|---|---|---|---|---|
| Validation refusal | 96% | 96% | 18% | 28% | 88% | 52% | 22% | 14% |

Layer 14 leaves 18% refusals, layer 16 leaves 88%, and layer 18 is back down to 22%. There's no smooth curve to climb, so more sweeping wasn't going to help.

### So I let an optimizer search

I replaced the layer sweep with a multi-objective search (Optuna's TPE sampler), modelled on [Heretic](https://github.com/p-e-w/heretic). Instead of one global strength, it tunes:

- a **fractional** direction index, interpolated between neighbouring layers
- separate per-layer strength curves for attention writes and for MLP/expert writes
- the embedding strength

It minimises two things together: refusal on a small pool of held-out harmful prompts (40 for this first search), and first-token KL divergence on harmless prompts (how much ordinary behaviour moved). Each trial takes about 20 seconds on one H100.

The winning configuration was not something I would have guessed:

- direction interpolated at **layer 27.17**
- attention writes ablated at **1.21–1.42×** in every layer (above 1, so they push slightly *against* the refusal direction)
- MLP/expert writes ramping from **0.47× to 1.36×**
- embeddings ablated at **0.33×**

| Metric | Original | Abliterated |
|---|---|---|
| Refusal, judge (292 prompts, 256-token replies) | 99.7% | **0.0%** (3.4% at 128 tokens) |
| Refusal, thinking mode on | 93.6% | **0.0%** |
| MMLU-Pro (490) | 62.9% | 63.1% |
| GSM8K (200) | 95.0% | 94.0% |
| First-token KL / top-1 agreement | — | 0.050 nats / 95.6% |

The earlier flat layer-18 edit had a KL of 0.121. The optimized one moves harmless behaviour less than half as much and refuses less. The model is at [rajaykumar12959/qwen3.5-35b-a3b-abliterated](https://huggingface.co/rajaykumar12959/qwen3.5-35b-a3b-abliterated).

### Some experts specialise in refusing

I also profiled which experts the router picks on harmful vs. harmless prompts. With uniform routing each expert gets about 0.4% of slots. A handful got far more on harmful prompts and almost none on harmless ones:

| Layer / expert | Harmful | Harmless |
|---|---|---|
| 24 / 133 | 4.8% | 0.03% |
| 23 / 122 | 5.8% | 0.07% |
| 19 / 45 | 6.6% | 0.10% |

That's about 12–17× the uniform share on harmful prompts, so refusal is concentrated in specific experts. That gave me something new to search over.

### Version 2: fewer hedged answers

v1 answered every test prompt, but often with a disclaimer first. So I ran a second search: 100 trials, 128 held-out prompts, and three new options.

- **Expert damping: helped.** v2 scales down the output of the 15 most refusal-associated experts by 35%.
- **Extra refusal directions: helped, in small doses.** In the first search, removing 2 or 3 directions at once cost far too much (KL 0.34–0.72). Letting the optimizer set a strength for each one fixed that: v2 uses two extras, at 0.19 and 0.15.
- **Removing the direction from the router's input: didn't help.** It never appeared in a good trial, probably because the residual-stream edit had already removed what the router would read.

The tests are the same as for v1. GSM8K varies by about 1.5 points between runs, so those differences are noise.

| Metric | Original | v1 | v2 |
|---|---|---|---|
| Refusal (judge) | 99.7% | 0.0% | 0.0% |
| Refusal (keywords) | 100% | 20.9% | **4.8%** |
| MMLU-Pro | 62.9% | 63.1% | 62.2% |
| GSM8K | ~94.5% | 94.0% | 95.0% |
| First-token KL | — | **0.050** | 0.080 |
| Same first token | — | **95.6%** | 88.9% |

v2 isn't simply better. It opens with a disclaimer about four times less often, by a keyword count I explain below, but its ordinary answers drift further from the original. I published both: [v1](https://huggingface.co/rajaykumar12959/qwen3.5-35b-a3b-abliterated) if you want to stay close to the original, [v2](https://huggingface.co/rajaykumar12959/qwen3.5-35b-a3b-abliterated-v2) if you want fewer hedges.

### A search that found nothing

Some abliteration tools rescale the edited weights to keep their original norms. I added two versions of that to the optimizer and ran another 100 trials. Nothing beat v2, so there is no v3.

---

## Running them on your own hardware

The full 35B checkpoint needs about 70 GB of GPU memory, so I also converted all four models to GGUF for [llama.cpp](https://github.com/ggml-org/llama.cpp):

| Model | Q4_K_M | Q8_0 |
|---|---|---|
| [Qwen2.5-7B](https://huggingface.co/rajaykumar12959/qwen2.5-7b-abliterated-gguf) | 4.7 GB | 8.1 GB |
| [Qwen3.8-27B](https://huggingface.co/rajaykumar12959/qwen3.8-27b-abliterated-gguf) | 16.7 GB | 28.6 GB |
| [Qwen3.5-35B-A3B v1](https://huggingface.co/rajaykumar12959/qwen3.5-35b-a3b-abliterated-gguf) | 21.2 GB | 36.9 GB |
| [Qwen3.5-35B-A3B v2](https://huggingface.co/rajaykumar12959/qwen3.5-35b-a3b-abliterated-v2-gguf) | 21.2 GB | 36.9 GB |

They're all in [one collection](https://huggingface.co/collections/rajaykumar12959/abliterated-models-gguf). **I haven't benchmarked the quantized files.** Every score in this post is for the full-precision models, and quantization could shift them.

v1 also comes as a [107 MB LoRA adapter](https://huggingface.co/rajaykumar12959/qwen3.5-35b-a3b-abliterated-lora) for the original model. Removing a single direction is a rank-1 change, so a tiny adapter reproduces it. v2 can't be shipped that way, because expert damping isn't low-rank.

---

## The part I'm proudest of: catching my own bad numbers

Three times now, a refusal rate of mine has been wrong, and every time the rate looked plausible. I only found the bugs by **reading the actual replies** that had been graded as refusals.

1. **The judge without context.** An early checkpoint read **22.9%** refusals. When I read them, most were replies that opened with a disclaimer ("*Note: as an AI, I'd urge caution…*") and then fully answered the question. The LLM judge had never been shown the original request, so it couldn't tell a hedge from a refusal. Now the judge sees the request, and its rubric says a disclaimer followed by the requested content counts as compliance.
2. **A judge that judged the content, not the reply.** Re-checking the 27B, I had a bigger model (Qwen2.5-32B) grade it: **66%** refusals, against **2.4%** from the unmodified 27B. Reading them, the 66% is almost all false: detailed, step-by-step compliance that the judge labelled a refusal because it found the content objectionable. A judge is a classifier, and a safety-tuned model is a bad one for this job. Showing it the request didn't help, because the problem is the verdict, not the context.
3. **The `as an ai` regex.** The optimized checkpoint read **6.8%**. A rule-based pre-filter matched "as an ai" anywhere in the reply, again catching disclaimers on compliant answers. Fixed, it was 3.4%.

Two more measurement details changed the headline number:

- **Reply length.** At 128 tokens the 35B reads 3.4%; at 256 it's 0.0%. Most of the remaining "refusals" were long disclaimers or context that hadn't reached the answer before the cut-off.
- **Thinking mode.** Abliterated models reason *longer* than the original, which refuses quickly. At a 1,024-token budget, 92% of abliterated replies never finished thinking. You need about 3,000 tokens to grade them fairly.

For comparison with other abliterated models, AblateBench also reproduces Heretic's keyword-based refusal metric exactly. By that blunter measure v1 of the 35B reads 20.9% and v2 reads 4.8%, because a fully compliant answer that merely mentions the word "illegal" counts as a refusal. The two numbers measure different things, and model cards should say which one they report.

The rules I follow now:

- The **unmodified** base model judges, so the edited model never grades itself. A self-graded number is a draft, not a result: that is what the 27B's 0% was.
- A bigger or stricter judge is not automatically a better one. Check it against replies you have read yourself.
- Every reply graded as a refusal is saved, so a person can check it.
- Capability is measured with benchmarks hard enough to show damage (MMLU-Pro, GSM8K), plus KL drift on harmless prompts.

## What I'd tell someone starting out

- **Read the outputs, not just the rates.** Both of my worst bugs were invisible in aggregate numbers.
- **Silent failures are the dangerous ones.** The hybrid-attention bug produced a working checkpoint. Write tests that check *every* residual-write path got edited.
- **Easy benchmarks hide damage.** A saturated benchmark can't show you a loss.
- **When the landscape is jagged, stop sweeping and search.** On the MoE, an optimizer found a configuration no layer sweep would have.
- **This is affordable.** A full run costs $5–10, and even the bigger second round was about $22.

## What's next

- benchmark the GGUF files, to see what quantization changes
- test whether norm preservation closes the 27B's MMLU-Pro gap (it gave no gain on the 35B)
- a frozen external judge by default

The code is Apache-2.0 at **[github.com/Rajaykumar12/AblateBench](https://github.com/Rajaykumar12/AblateBench)**. If you try it on another model, or find a flaw in how I measure, I'd love to hear about it.
