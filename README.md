# Transfer prompt-time information between language models

![A small brass instrument sends an amber beam to a larger blue-and-brass instrument, which projects a different signal.](docs/assets/readme-hero.jpg)

**A 135M donor changes how a 7B model answers the same prompt.** The donor reads a new policy, then passes its activations into named slots in the recipient. Swap the donor policy and the answer can change, even though the recipient sees identical text.

[How it works](#how-it-works) · [Results at a glance](#results-at-a-glance) · [Getting started](#getting-started)

## How it works

In this example, the recipient gets an English passage and a policy table with blank values. The donor supplies the internal model state for the English code. Two donor policies lead to different answers to the same question.

![SmolLM2-135M passes an English-to-red or English-to-blue binding into Qwen2.5-7B. The recipient reads the same English passage and blank policy slots in both runs, returning red and blue respectively.](docs/assets/donor-swap.svg)

This project follows Cheng et al.’s activation alignment work and tests what crosses between models when the information first appears in a prompt. [Plato’s Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)

## Results at a glance

| Task with Qwen2.5-7B | Full text | Compact text | Activation transfer |
|---|---:|---:|---:|
| Language policy on six IHEval passages | 10/12 | 11/12 | **10/12** |
| Bulletin lookup and two-record joins | 61/96 | 77/96 | **76/96** |
| Queue priority comparison | 45/48 | 42/48 | **41/48** |

- **Smaller donor, longer input.** SmolLM2-135M gave the same 12 language-policy answers as the 360M donor, even when the three rules came after distractors in an 8,192-token input.
- **Across model families.** Qwen2.5, SmolLM2, and LFM3 donors produced identical bulletin answers with the 7B recipient.
- **What the controls tell us.** On the language-policy task, swapping in the opposite donor made answers follow that donor’s policy on 10/12 requests. Patching a single end-marker state with the named slots removed scored 0/12. Compact text remains the stronger serving baseline for these tasks.

The scores use greedy next-token answers on held-out cases. The language-policy test adapts six released IHEval passages and is separate from the official benchmark score. See [results and controls](RESULTS.md) for methods, paired scores, and the inference-cost estimates.

### Latest experiments

- **KV compression on MBPP.** Qwen2.5-Coder-7B passed 34/64 tasks with 64 slots of its own pooled KV cache and 42/64 with 128 slots, versus 45/64 with the exact cache. Mapping the 0.5B donor’s cache yielded at most one 7B pass at any budget. [Accuracy and cache sizes across recipients](RESULTS.md#kv-compression-on-mbpp)
- **Python repository QA.** Transfer recovered direct return values on 8/8 short Qwen3.5 cases. Cross-file lookup scored 1/8. On a fresh test, calibrating both models on the same function names improved constrained cross-file lookup from 1/8 to 5/8. [Code results and examples](RESULTS.md#python-repository-qa)
- **Retrieved passage QA.** Sharing the question and candidate room names left transfer at the 4/16 question-only baseline. The original multiple-choice full-text baseline scored 10/16. Asking for the room name directly gave 8/8 on distinct full-text inputs. [Calibration and prompt controls](RESULTS.md#retrieved-passage-qa)
- **Cross-modal steering.** A local Jacobian-space replication increased target-relative logits in both text–vision directions. The same line of experiments found zero exact answers in a pilot that transferred photo information from a classifier to a language model. [Multimodal report](outputs/jspace_replication_report.md)

## Getting started

Clone the repository and replay the two demos with Python 3.11. The commands use saved predictions and require no package installs or model downloads.

```sh
git clone https://github.com/VincentLi1/platonic-prompt-transfer.git
cd platonic-prompt-transfer
python3 scripts/demo.py --experiment iheval
python3 scripts/demo.py
```

The first demo replays the language-policy swap from the original 360M run. The 135M run gave the same answers. The second demo shows the recipient choosing between two queues using transferred priorities.

For model downloads, environment setup, and live experiment commands, see the [reproduction guide](REPRODUCE.md).
