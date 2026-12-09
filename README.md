# Neuralese Transfer for Code Generation

![Two matching robots communicate telepathically. One reads a Python spec while the other types a function.](docs/assets/readme-hero.jpg)

One LLM call reads a Python spec. A second writes code from the first call’s compressed internal state. **Zero text tokens pass between calls**, and the setup retains **90% of the full-cache score** on a 64-task MBPP pilot.

[How it works](#how-it-works) · [Results at a glance](#results-at-a-glance) · [Getting started](#getting-started) · [Full results](RESULTS.md)

## How it works

The coding experiment uses a KV cache, the attention keys and values saved as a model reads a prompt. A model reads a Python spec and worked examples, then a second inference call receives the cache and a function signature and writes a solution.

![Experiment setup. The donor reads the spec and examples and sends an exact or pooled KV cache. The recipient gets the function signature as text and writes code that is checked with held-out tests. Both calls use the same checkpoint.](docs/assets/coding-setup.svg)

Both calls use the same checkpoint for the main results below. The generation call gets the spec through the cache and receives only the function signature as text.

### Research this builds on

- Cheng et al. aligned and swapped hidden states between frozen models to change which facts they recall. We extend that question to code generation from a specification supplied at prompt time. [Plato’s Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
- Ayan Bandyopadhyay’s benchmark provided the starting point for our MBPP code-generation setup and evaluation harness. [Neuralese Swarms](https://github.com/Ayan-Bandyopadhyay/neuralese-swarms)
- Related work learns how to translate attention caches between models. Our main experiment measures how much of the code-generation score survives when we compress a cache and reuse it with the same checkpoint. [Cache-to-Cache](https://arxiv.org/abs/2510.03215) · [Swarm Telepathy](https://arxiv.org/abs/2610.15095)

## Results at a glance

With about half the original prefix KV bytes, the 7B model retained 90% of exact-cache pass@3 on the sanitized MBPP pilot and 83% and 68% of pass@10 on the HumanEval and APPS pilots. On the full original-format MBPP test split, it retained 44% of exact-cache pass@3.

| Qwen2.5-Coder-7B-Instruct (3-bit) | Metric | Exact KV | Pooled KV | Exact score retained | Prefix KV bytes saved |
|:---|:---|---:|---:|---:|---:|
| Sanitized MBPP pilot | Pass@3 | 52/64 | 47/64 at 80 slots | **90%** | 57% |
| HumanEval pilot | Pass@10 | 29/30 | 24/30 at 91 slots | **83%** | 54.5% |
| APPS pilot | Pass@10 | 22/30 | 15/30 at 120 slots | **68%** | 49.8% |
| Original-format MBPP test split | Pass@3 | 259/500 | 113/500 at 80 slots | **44%** | 60.2% |

Each table entry counts tasks with at least one passing program within the stated number of attempts. The APPS pilot includes 12 test and 18 train tasks used for evaluation. KV bytes saved measures the prefix cache payload. Wall-clock speed and total inference cost are separate measurements. [Pass@k curves, generated programs, and controls](RESULTS.md#sampled-kv-compression-on-coding-benchmarks)

- **More attempts helped both cache conditions.** On APPS, 180 slots scored higher than 120 with fewer attempts. Both caps solved 15/30 by ten attempts, and the 120-slot cache used fewer bytes. [HumanEval and APPS sampling results](RESULTS.md#sampled-kv-compression-on-coding-benchmarks)
- **The worked-example format scored higher.** On 64 shared MBPP tasks scored with the same original tests, pooled pass@3 was 43/64 with the pilot’s worked examples and signature, versus 16/64 with the original-format setup. [MBPP prompt and test audit](RESULTS.md#sampled-kv-compression-on-coding-benchmarks)
- **Cross-model coding transfer is an open problem here.** Mapping a 0.5B donor’s KV into the 7B recipient passed at most one of 64 MBPP tasks in the slot sweep. [Cross-model controls](RESULTS.md#kv-compression-on-mbpp)

### Earlier activation-transfer experiments

A SmolLM2-135M donor changed a Qwen2.5-7B recipient’s answers by supplying a new language policy through hidden states. An opposite donor made the recipient follow the opposite policy on 10/12 requests with the same recipient text. [Policy results and controls](RESULTS.md#iheval-language-passages-with-new-policies)

![SmolLM2-135M passes an English-to-red or English-to-blue binding into Qwen2.5-7B. The recipient reads the same English passage and blank policy slots in both runs, returning red and blue respectively.](docs/assets/donor-swap.svg)

See the full results for [bulletins and policies](RESULTS.md#reusable-context-and-policies), [Python repository QA](RESULTS.md#python-repository-qa), [retrieved passages](RESULTS.md#retrieved-passage-qa), and [multimodal steering](RESULTS.md#multimodal-steering).

## Getting started

Clone the repository and replay the policy and queue-priority demos with Python 3.11. The commands use saved predictions and require no package installs or model downloads.

```sh
git clone https://github.com/VincentLi1/platonic-prompt-transfer.git
cd platonic-prompt-transfer
python3 scripts/demo.py --experiment iheval
python3 scripts/demo.py
```

The policy demo replays the original 360M run. The 135M run gave the same answers. For the coding experiments, start with the [saved programs and pass@k scores](RESULTS.md#sampled-kv-compression-on-coding-benchmarks).

For model downloads, environment setup, and live experiment commands, see the [reproduction guide](REPRODUCE.md).
