# Can a donor send a coding spec through activations?

Bandyopadhyay's Neuralese Swarms evaluates two different skills. In identifier-stripped MBPP-8 retrieval, a receiver ranks eight implementations by the likelihood of the task description given each candidate's message. The authors report 69.26% with the anchor donor's translated cache, 77.43% with its English summary, and 11.67% with shuffled caches. In their sanitized MBPP synthesis run, a recipient generates a body from a stripped Python signature and a latent cache. The anchor donor reads the description and one example. It gets 5/100 by executable tests, compared with 0/100 shuffled, 28/100 for a donor-written English summary, and 53/100 for the verbatim spec. Two latent donors splitting description and example get 6/100. [Upstream repository and results](https://github.com/Ayan-Bandyopadhyay/neuralese-swarms/tree/66fbbd6e629ba5e341664d3b6f7a9a6f9a109590)

The upstream evaluation loads separately trained translator checkpoints. They are absent from the pinned source tree and the repository has no GitHub releases. The published training run uses an A100. We independently rescored all 20 generated programs visible in the authors' qualitative samples with the corresponding MBPP unit tests and recovered all 20 recorded verdicts. [Saved-output replay](results_neuralese_upstream_replay.json)

## Local experiment

The locally cached checkpoints were 4-bit Qwen2.5-Coder-0.5B-Instruct and 4-bit Qwen2.5-Coder-1.5B-Instruct. Both language models stayed frozen. We used 96 sanitized MBPP training records to form 192 standalone calibration texts, one description and one code snippet per record. For each model and layer, we inverted RoPE on the native keys, adaptively pooled keys and values to 64 slots, then fitted a separate regularized linear map for keys and values by relative layer depth. We reapplied recipient RoPE at positions 0–63. The upstream translator instead maps pooled hidden states to KV and is trained against continuation likelihood. The local experiment tests the same endpoints with a different bridge and model pair.

- **Retrieval.** We used the first 16 held-out sets from the upstream seed-42 MBPP-8 construction and reused its identifier stripping. The receiver independently scores each of the eight messages by average next-token loss on the task description. The control permutes the same eight messages.
- **Public code synthesis.** We used the first 16 sanitized MBPP test problems from the authors' generation order, with their signature extraction and generated-body cleanup. The donor reads the description and one example assertion. The receiver is given the stripped function signature and one frozen-model cache, then has up to 128 greedy tokens to generate a function body. Tests use the full assertion set.
- **Spec-only synthesis.** Six synthetic task pairs have the identical receiver signature `def f0(v0):`. The donor sees an English spec without example code or assertions. Both variants have three shared ordinary-behavior tests and an edge-case test whose expected result differs. The opposite-donor control swaps caches within each pair.
- **Channel and evaluation.** Mapped conditions supply only a fixed-shape floating-point tensor plus the neutral receiver-owned header. There are no donor token IDs, text, generated summaries, or test inputs on that channel. Code runs in isolated child processes with file-write, network, and fork restrictions and a time limit. Full text, header-only, and the recipient's own pooled cache are local controls.

[Experiment source](neuralese_kv_pilot.py)

## Results

| Recipient context | Stripped MBPP-8 retrieval | MBPP full tests | Spec-only ordinary behavior | Spec-only edge case | Spec-only full tests |
|---|---:|---:|---:|---:|---:|
| Full text | 15/16 | 8/16 | 11/12 | 11/12 | 11/12 |
| Recipient-native 64-slot cache | 12/16 | 5/16 | 10/12 | 10/12 | 10/12 |
| Mapped donor 64-slot cache | 8/16 | 0/16 | 3/12 | 0/12 | 0/12 |
| Shuffled or opposite-donor cache | 4/16 | 0/16 | 3/12 | 0/12 | 0/12 |
| Signature only | — | 0/16 | 0/12 | 0/12 | 0/12 |

Retrieval has eight choices. The mean reciprocal ranks for full text, native pooling, the mapped cache, and the shuffled cache were 0.958, 0.818, 0.663, and 0.433. The synthetic opposite-donor control preserves the general task and only changes the edge-case requirement. The mapped programs differed on one of six pairs, and neither program in that pair passed its full test suite. The full-text and pooled native controls each passed both versions on five of six pairs. On four examples where separately tokenizing the spec and header preserved the exact joint tokenization, reconstructing the unpooled native cache preserved the top first token in all four. The highest mean absolute difference across vocabulary logits in those checks was 0.0046. [Raw predictions and tests](results_neuralese_kv_pilot.json)

### Worked example

The recipient always gets `def f0(v0):`. The donor specification is one of the following:

- Return the input string with its characters reversed. For the empty string return the string `teal`.
- Return the input string with its characters reversed. For the empty string return the string `ivory`.

The cross-model cache produced this for both specs:

```python
def f0(v0):
    return v0[::-1]
```

This passed all three ordinary input tests, including `f0("lamp") == "pmal"`. Both variants returned `""` for empty input. Full text and the recipient-native pooled cache each produced a program with the correct fallback in both variants. Swapping the two caches preserves the aggregate ordinary-behavior score because each pair uses identical ordinary tests. The edge-case tests distinguish the two specifications. The retrieval improvement and this example support partial transfer of task information.

## Interpretation

Retrieval ranks existing complete implementations, so a signal about the broad operation can be enough. Synthesis requires the receiver to invent an implementation and preserve each behavioral constraint as it generates. The native 64-slot cache handles most of the synthetic tasks. That makes cross-model translation a plausible bottleneck in this setup, alongside the accuracy drop from pooling on MBPP. How much a stronger translator could carry remains open.

These are small pilots using one quantized, same-family pair. Exact upstream model-pair scores and hardware timing remain unverified. The mapped cache is 1.75 MiB in fp16 at the recipient. The donor-side packed representation is 0.75 MiB. Serving costs remain unmeasured.

A continuation-trained bridge is a direct follow-up. Keep the paired edge-case test fixed, train on unrelated code and prose, then compare retrieval, ordinary behavior, and both counterfactual arms. Fit selection and decoding settings should use a separate development split. This can distinguish a problem with the lightweight KV regression from a failure shared by the stronger bridge.

## Local reproduction

Run from the workspace root with the pinned upstream checkout under `work/neuralese-swarms`, the MLX checkpoints under `work/codebase_transfer/{0.5B,1.5B}`, and the sanitized MBPP train and test Parquet files under `work/neuralese_kv/{train,test}.parquet`. The [saved result](results_neuralese_kv_pilot.json) records model revisions and both dataset hashes. This run used Apple silicon, MLX 0.32.5, MLX-LM 0.32.2, and the existing macOS memory guard. The receiver peaked at 2.30 GiB child RSS.

```sh
PYTHONPATH=outputs:work/tf524:work/mlx_full:work/jspace/deps OPENBLAS_NUM_THREADS=3 \
  work/venv/bin/python - <<'PY'
from pathlib import Path
import run_published_qwen_pair as guard

guard.WORKER = Path("outputs/neuralese_kv_pilot.py").resolve()
for stage in ("source", "target"):
    error = guard.run_stage(stage, Path("work/neuralese_kv"), 60,
                            bounded_prefix=True, rss_limit_mib=4096)
    if error:
        raise SystemExit(error)
PY
```

## Donor examples and one repair round

The original MBPP donor received one input–output example. The original synthetic donor received a description alone. The follow-up uses the same 12 synthetic specs and the same fitted KV bridge. In the donor-example conditions, a task is accompanied by two assertions, one for an ordinary input and one for the exceptional input. Both assertions stay on the donor side.

For repair, the recipient gets its prior program and the specific call that failed, with the expected result withheld. A scripted query asks the donor what that call should return. In one condition the donor encodes the spec and query, and in another it also encodes the examples. The recipient generates a new function body from the fresh cache. We also give the same repair prompt to recipients with no cache, the original cache, an examples cache with no donor-side query, the other version's targeted cache, or the whole spec as text. Exact scoring requires all ordinary and exceptional tests to pass together. The exceptional input is visible during repair and its expected result is used for scoring.

[Follow-up experiment source](neuralese_kv_repair.py)

| Condition | Ordinary tests / 12 | Edge case / 12 | All tests / 12 |
|---|---:|---:|---:|
| First attempt, spec-only donor | 3 | 0 | 0 |
| First attempt, donor sees examples | 2 | 0 | 0 |
| Repair from failure feedback alone | 3 | 0 | 0 |
| Repair with original donor cache | 6 | 0 | 0 |
| Repair with examples cache | 5 | 0 | 0 |
| Repair with targeted donor query | 4 | 0 | 0 |
| Repair with targeted donor query and examples | 3 | 0 | 0 |
| Repair with opposite donor's query and examples | 3 | 0 | 0 |
| Repair with full spec in text | 10 | 10 | 10 |

For positive-integer summation with a `-13` fallback, the targeted repair went from `pass` to summing positive values. It returned zero on the failed input. Replaying the original cache with the same feedback produced the same revised program. For string reversal with a `teal` fallback, the targeted repair added a branch for empty input and returned that input unchanged. Adding donor-only examples left the original reversal body in place. The full-text repair produced the correct fallback in both examples.

The pilot used a scripted question and one fresh donor prefill. The donor did not generate a separate private answer. A stronger repair interface could encode an explicit answer in the donor cache and test its accuracy separately. [Prompts, programs, and scores](results_neuralese_kv_repair.json)

## Larger MBPP sample

We used the first 64 eligible sanitized MBPP items in the same seed-42 order, including 16 from the earlier pilot and 48 additional items. The 0.5B donor either read the problem description or read the description and the first assertion. In both cases the recipient's written prompt contained just the stripped function signature. The same 192 calibration texts, 64-slot maps, and 1.5B receiver were used. Full text contains the description and first assertion. The native-cache control pools the 1.5B model's own cache of that same text. A fixed permutation assigns a different donor document to every matched evaluation prompt in the shuffled control.

We scored every assertion individually and checked joint execution for programs that passed all individual checks. We report the first assertion separately from the later assertions. The later assertions are held-out examples under the donor-example condition and often exercise ordinary inputs. A small manual audit tagged clearly degenerate or boundary inputs, and grouped tasks by their main operation to inspect where the problem type matters. The topic groups and boundary tags are descriptive pilot annotations.

[Scale experiment source](neuralese_mbpp_scale.py)

| Condition | First assertion / 64 | All later assertions / 64 | All tests / 64 |
|---|---:|---:|---:|
| Full text | 37 | 38 | 36 |
| Recipient's own pooled cache | 22 | 24 | 22 |
| Mapped donor, description only | 1 | 1 | 1 |
| Mapped donor, description and example | 2 | 3 | 2 |
| Shuffled donor | 0 | 0 | 0 |

With the example available to the donor, 62/64 programs failed the first assertion and 56/64 passed zero assertions. Both programs that passed the first assertion passed the whole suite. On the small manual boundary audit, this condition passed 3/13 tagged assertions and 10/180 other assertions. The first-assertion results are stronger evidence for a broad failure to convey or use the task procedure than the sparse boundary counts are for a difference in difficulty. Some boundary hits are incidental. Returning the input unchanged passes the all-bits-set case of the unset-bit problem and fails both ordinary cases.

Mapped successes were `v0.count(v1)` on tuple counting with the description alone, and `v0.split()` or `v0.replace(' ', '')` on the two whitespace tasks with an example. Counting passed the absent-element test by using Python's built-in operation. The description-only and example conditions solved different tasks.

With full text, the hand-labeled collection, string, and numeric groups scored 14/20, 11/17, and 11/27. These are descriptive results for this checkpoint and grouping. Some task wording contributes to failure. For the “largest negative number” question, the text recipient used `max` over negative values. The assertion with negatives `-4` and `-6` expects `-6`. The next larger digit permutation and the integer-equation task also failed with full text.

[Saved tests, generated code, and manual labels](results_neuralese_mbpp_scale.json)

## One, three, and five worked examples

We selected 16 tasks from the 64-item pilot to cover string operations, collection operations, and arithmetic. This purposive subset includes the three earlier mapped successes. For each task, we wrote five independent demonstrations and verified them against the benchmark reference function. Their input tuples are disjoint from all official assertions. Counts one, three, and five use nested prefixes of those demonstrations. Every official assertion is held out. The no-example mapped result is carried over from the larger run.

| Recipient condition | No examples | 1 example | 3 examples | 5 examples |
|---|---:|---:|---:|---:|
| Full text | — | 14/16 | 14/16 | 14/16 |
| Exact native cache | — | — | — | 14/16 |
| Recipient's own cache pooled to 64 slots | — | 14/16 | 7/16 | 8/16 |
| Mapped donor cache, 64 slots | 1/16 | 2/16 | 0/16 | 2/16 |
| Wrong-task donor cache | — | — | — | 0/16 |

The exact native cache and the full-text run at five demonstrations produced identical code on 16/16 tasks. Both used the same token sequence and cache positions. Sending the uncompressed native cache gives the recipient the attention state produced by reading that token sequence. The 64-slot conditions separately test pooling and cross-model translation. More examples extend the input while leaving the capacity fixed at 64 slots. The accuracy drop in the native pooled control indicates that pooling alone can lose useful information under that change.

The mapped condition at one and five examples solved the same two whitespace tasks. With no examples it solved tuple counting. These counts describe this selected set. [Experiment script](neuralese_mbpp_examples.py) · [Prompts, demonstrations, and generated code](results_neuralese_mbpp_examples.json)

## Donor-selected calibration words

We prepared eight groups of six shared programming anchor phrases. Both checkpoints encoded the phrases offline. A selected map adds that group's 48 weighted anchor instances to the original 192 calibration texts. Anchor phrases are tailored to broad task categories in this study. The bank contains neither the demonstration inputs nor the held-out expected outputs.

The donor privately selects a group, uses its map to translate the 64-slot cache for the task and five examples, and sends only the resulting cache. The recipient sees the same stripped signature in all mapped conditions. It receives neither the selected phrase nor its group ID. The two controls use a different group's equally sized fit or only a pooled vector for the selected public anchors with the task context omitted. The latter tests what the anchor category alone can supply. [Anchor selection and transfer script](neuralese_mbpp_anchor_calibration.py)

The first selector scored letter responses from an eight-choice menu and used only two groups. A second selector scored the full category phrases by their likelihood gain over a task-free prompt and used six groups. It selected the splitting anchor for string splitting and the counting anchor for tuple counting. Across both selectors, the generic map, the privately selected map, and the other-group map each solved the same two whitespace tasks out of 16. The anchor-only condition solved zero. Topic selection worked on some examples. The tested change to the ridge calibration did not improve code execution accuracy. [Menu-selector results](results_neuralese_mbpp_anchors.json) · [Phrase-likelihood results](results_neuralese_mbpp_anchors_scored.json)

## 64-task demonstration sweep and native-length transfer

The linked Neuralese Swarms system pools the donor's per-layer hidden-state sequence to 64 positions, then uses a trained nonlinear bridge to build new K/V tensors in the recipient's space. The anchor maps SmolLM2-1.7B to Qwen2.5-1.5B and is trained against the frozen receiver's continuation likelihood. Its TinyLlama and OLMo integrations are additional family alignments. The study also evaluates Qwen's own full-text context as a control. The strongest reported endpoint is eight-way implementation retrieval, which differs from independently generating executable code. A 64-slot packet reduces cache positions when the source sequence exceeds 64 positions. The reported fp16 recipient packet is about 1.83 MB per document. [Upstream implementation](https://github.com/Ayan-Bandyopadhyay/neuralese-swarms/blob/66fbbd6e629ba5e341664d3b6f7a9a6f9a109590/scripts/run_kv_cache_mbpp.py#L49-L132) · [Upstream benchmarks](https://github.com/Ayan-Bandyopadhyay/neuralese-swarms/tree/66fbbd6e629ba5e341664d3b6f7a9a6f9a109590)

This follow-up extends the one-, three-, and five-demonstration sweep to all 64 previously evaluated MBPP tasks. It preserves the original 16 demonstration sets. For the remaining 48 tasks, a deterministic input transformation proposes variations of the first official example's input, preserving the argument structure. The released reference solution supplies the demonstration outputs. All demonstration input tuples are checked against all official input tuples for exact disjointness. The new inputs may remain close to the original examples because they derive from those inputs. All official assertions are used to score the generated programs.

The uncompressed cross-model conditions use one cache entry per donor token. Both retain the same receiver header and donor source material as the pooled condition. One reuses the ridge map fitted on pooled calibration slots. The other fits new ridge maps on unpooled pairs from the same 192 calibration texts. The calibration token sequences match across the two tokenizers. There is no learned continuation objective in either local map. We also compare receiver-native exact and self-pooled caches to measure the cost of pooling without model translation. [Experiment script](neuralese_mbpp_examples64.py)

| Recipient condition | One demonstration | Three demonstrations | Five demonstrations |
|---|---:|---:|---:|
| Full text or exact native prefill | 35/64 | 36/64 | 37/64 |
| Recipient's own cache pooled to 64 slots | 21/64 | 13/64 | 14/64 |
| Mapped donor cache pooled to 64 slots | 2/64 | 0/64 | 2/64 |
| Unpooled donor cache, map fitted on pooled states | — | — | 2/64 |
| Unpooled donor cache, map fitted on unpooled states | — | — | 0/64 |
| Wrong-task donor cache | — | — | 0/64 |

The exact native cache and a fresh full-text forward produced identical function bodies on all 64 five-demonstration inputs. The donor's five-demonstration prompts ranged from 84 to 670 tokens, with a median of 144. Pooling to 64 slots represents a 2.25× reduction from the median native-length cache, or about 3.94 MiB to 1.75 MiB in the receiver's fp16 KV layout. At one demonstration, the median donor length was 45, so the 64-slot representation expanded most short sequences. These are cache-size figures and measure neither network latency nor text compression.

The two cross-model successes with the pooled fit were the same whitespace tasks before and after removing pooling. A ridge fit specifically on raw token positions solved zero tasks. These results distinguish the two bottlenecks in this setup. Pooling loses some useful information even within one checkpoint. Cross-model translation remains weak with every token position retained. The 16 overlapping tasks reuse their original fixed-size cache results; the remaining pooled results use batched greedy decoding. [Per-task prompts, code, and scores](results_neuralese_mbpp_examples64.json)

A learned same-model compressor can target the compression loss without fitting an inter-model alignment. One design uses trainable attention queries to construct a fixed number of summary slots from the native cache. Train the compressor with model weights frozen, minimizing the difference between full-cache and compressed-cache continuation predictions across several downstream queries. Evaluate with the same slot budget and unseen unit tests, and compare with uniform pooling and exact cache use.

## 2026 full-text recipient

The Qwen3.5-2B follow-up uses the cached 4-bit MLX export and the exact same 64 tasks, five demonstrations, and official assertions. The matched condition keeps the Qwen2.5 run's plain completion prompt, stripped function signature, greedy decoding, and 128-token limit. A second condition uses Qwen3.5's chat template with thinking disabled and requests a Python function, while keeping the signature and decoding limit fixed. This is a text-baseline experiment. Qwen3.5's hybrid cache would require a separate intervention design to evaluate compressed transfer. [Model card](https://huggingface.co/Qwen/Qwen3.5-2B) · [Experiment script](neuralese_mbpp_qwen35.py)

The earlier Qwen2.5-Coder-1.5B scored 37/64 under the plain prompt. Qwen3.5-2B scored 28/64 under that same prompt, or 75.7% of the earlier score, and 31/64 under the chat prompt. In the plain condition, seven Qwen3.5 failures reached the token cap. Only one chat failure did. [Greedy outputs](results_neuralese_mbpp_qwen35.json)

For pass@k, we sample ten complete function bodies for each task from the native chat template with temperature 0.7, top-40 sampling, and a 128-token budget per draw. Each body is scored on all official assertions in one sandboxed process. We use the standard finite-sample estimate from the number of successful draws and report the raw result and its percentage of a named baseline. Comparisons between pass@k and greedy pass@1 are marked as different attempt budgets. Qwen3.5-2B obtained 39.1% pass@1, 54.9% pass@3, 61.4% pass@5, and 70.3% pass@10 (45 of 64 tasks). The pass@10 result is 145.2% of its greedy chat score. [Qwen3.5 sampled programs](results_neuralese_mbpp_qwen35_passk.json) · [Sampling script](neuralese_mbpp_qwen35_passk.py)

The same sampler on Qwen2.5-Coder-1.5B gave 40/64 greedy with its chat template, and 58.8% pass@1, 72.7% pass@3, 77.5% pass@5, and 82.8% pass@10 (53/64). At the matched attempt budgets, Qwen3.5-2B reached 66.5%, 75.4%, 79.2%, and 84.9% of the older code-specialized checkpoint's score. The same-subset sampler uses greedy-independent random draws and tests each returned program. [Qwen2.5-Coder sampled programs](results_neuralese_mbpp_qwen25_passk.json)

## 7B full-text recipient

Qwen2.5-Coder-7B-Instruct completed the same 64-task, five-demonstration, plain-prompt benchmark with a 3-bit MLX checkpoint. It passed 45/64 (70.3%), against 37/64 (57.8%) for the 4-bit 1.5B Coder, or 121.6% of the smaller model's score. On paired tasks, the 7B solved 15 that the 1.5B missed and missed seven that the 1.5B solved. Relative to the 4-bit Qwen3.5-2B's 28/64 under the matched prompt, 7B reached 160.7%. The quantization differs. The memory guard stopped the initial 4-bit 7B attempt before it recorded scores. With 3-bit weights and batches of four, the 7B greedy stage peaked at 3.49 GiB process RSS. [7B outputs](results_neuralese_mbpp_qwen25_7b.json) · [7B script](neuralese_mbpp_qwen25_7b.py)

For sampled 7B decoding, the first 16 tasks had ten draws each with the same chat prompt style, temperature, top-k, and generation limit as the smaller models. The guard checkpointed and resumed decoding with smaller batches while preserving the draw budget. The 7B matched batch and single greedy output on both spot checks.

| Model on the same first 16 tasks | Greedy chat | Sampled pass@1 | Pass@3 | Pass@5 | Pass@10 |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-Coder-1.5B, 4-bit | 12/16 | 66.9% | 81.6% | 87.3% | 93.8% |
| Qwen3.5-2B, 4-bit | 7/16 | 31.3% | 48.0% | 56.8% | 68.8% |
| Qwen2.5-Coder-7B, 3-bit | 13/16 | 68.1% | 84.2% | 89.7% | 93.8% |

Relative to Qwen2.5-Coder-1.5B on those same 16 tasks, the 7B reached 101.9% at sampled pass@1, 103.2% at pass@3, 102.7% at pass@5, and 100% at pass@10. Both Coder models found a passing program for 15/16 tasks within ten draws. Qwen3.5-2B found one for 11/16. This is a small subset of the 64-task greedy evaluation. [7B sampled programs](results_neuralese_mbpp_qwen25_7b_passk.json)

## KV and named-slot transfer into the 7B recipient

We used the same 3-bit Qwen2.5-Coder-7B-Instruct and the same first 16 MBPP tasks with five demonstrations as the preceding study. The external donor is the 4-bit Qwen2.5-Coder-0.5B checkpoint. Both bridges fit the original 192 disjoint calibration texts. The raw-position fit verified the exact same token IDs on those texts. The mapped recipient saw only the neutral function signature and the injected cache. Native controls encoded the complete specification and demos in the 7B checkpoint, then either used those exact states or pooled them to 64 slots. Correct, wrong-task, and unpooled donor inputs shared the same evaluation protocol.

For repository QA, we reused the short two-file synthetic snapshots and first-block named-slot protocol from the earlier 0.5B → 1.5B experiment. The 7B fit uses the same six calibration snapshots. The recipient scaffold names functions and modes but blanks their return values and registry targets. Direct questions ask for one return value. Cross-file questions ask the model to first resolve a registry binding and then find that function's return value. The gold excerpt supplies the relevant code as a textual control.

[Experiment source](neuralese_mbpp_qwen25_7b_kv.py)

| MBPP prompt or cache, same 16 tasks | Coder-1.5B | Coder-7B |
|---|---:|---:|
| Full text | 9/16 | 10/16 |
| Exact self-cache | 9/16 | 10/16 |
| Self-cache pooled to 64 slots | 3/16 (33% of full text) | 9/16 (90%) |
| Mapped 0.5B donor, 64 slots | 0/16 | 0/16 |
| Mapped 0.5B donor, unpooled, raw-position fit | 0/16 | 0/16 |
| Mapped 0.5B donor, unpooled, pooled-position fit | 0/16 | 0/16 |

The 7B's exact cache matched the full-text pass decisions on all 16 items. One generated comment was different. The 7B pooled native cache retained six of the ten full-text successes and solved three tasks the full-text condition missed. The 90% retention figure compares aggregate scores. The wrong-task mapped cache also scored zero. [MBPP programs and scores](results_neuralese_mbpp_qwen25_7b_kv.json)

| Named-slot repository QA, eight short cases each | 1.5B recipient | 7B recipient |
|---|---:|---:|
| Direct value, full source | 7/8 | 8/8 |
| Direct value, mapped slots | 8/8 | 8/8 |
| Cross-file lookup, full source | 8/8 | 8/8 |
| Cross-file lookup, mapped slots | 1/8 | 2/8 |
| Cross-file lookup, wrong donor slots | 1/8 | 2/8 |
| Cross-file lookup, shuffled slots | 0/8 | 2/8 |

Both 7B self-patched groups score 8/8 and both unpatched scaffold groups score 0/8. The mapped intervention supplies individual values reliably on these cases. The cross-file score matches both donor controls. [7B repository QA outputs](results_codebase_latent_transfer_qwen25_7b.json)

Use the fixed seed-42 64-task MBPP evaluation set for future headline comparisons in this project. Label smaller debugging or sampling runs with their own denominator and compare each measured arm against a baseline on the same tasks and decoding budget.

A separately labeled eight-task sampler pilot used three independent top-40 draws at temperature 0.7 and kept the same plain function header and cache intervention as the greedy test. Contract tests were applied to every program. The exact native cache scored 79.2% sampled pass@1 and 7/8 pass@3. The pooled native cache scored 33.3% sampled pass@1 and 5/8 pass@3. Those are 42.1% and 71.4% of their respective exact-cache baselines. Both the mapped 64-slot cache and the mapped unpooled cache using the pooled fit scored zero at both budgets. [Eight-task pass@3 pilot](results_neuralese_mbpp_qwen25_7b_kv_pass3.json)

### Fixed 64-task KV comparison

The extended result uses the same 64 MBPP tasks and five demonstrations per task for both recipients. The first 16 7B outputs carry over from the initial run. The remaining 48 use the same interventions and three-way decoding batches. The guard stopped the larger initial batch and the smaller-batch run completed.

| Condition | Coder-1.5B | % of 1.5B full text | Coder-7B | % of 7B full text |
|---|---:|---:|---:|---:|
| Full text | 37/64 | 100% | 45/64 | 100% |
| Exact self-cache | 37/64 | 100% | 45/64 | 100% |
| Self-cache pooled to 64 slots | 14/64 | 37.8% | 34/64 | 75.6% |
| Mapped 0.5B donor, 64 slots | 2/64 | 5.4% | 0/64 | 0% |
| Mapped 0.5B donor, unpooled, pooled-position fit | 2/64 | 5.4% | 0/64 | 0% |
| Mapped 0.5B donor, unpooled, raw-position fit | 0/64 | 0% | 0/64 | 0% |
| Wrong-task mapped donor, 64 slots | 0/64 | 0% | 0/64 | 0% |

The 7B exact-cache run agreed with full text on all pass decisions and produced byte-identical cleaned code in 61/64 cases. The pooled 7B self-cache retained 29 of 45 full-text successes and solved five additional tasks. The larger benchmark lowered the pooled-cache score relative to its baseline from 90% in the initial 16 to 75.6% over all 64. The 7B mapping bridge still yielded zero passing programs after removing pooling. The 1.5B and 7B quantization levels are 4-bit and 3-bit, respectively.

The script's normal `evaluate` and `sample` stages now use the 64-task set. The smaller measurements use the explicit `evaluate16` and `sample_pilot` stages. [Per-task 64-case outputs](results_neuralese_mbpp_qwen25_7b_kv64.json)

## Recipient size and KV slot budget

The sweep keeps the same 64 MBPP tasks, five demonstrations, plain signature, greedy decoding, and held-out execution tests. Each receiver has an exact native-cache baseline and three fixed-size caches at 32, 64, and 128 slots. The native arm pools that receiver's own keys and values. The cross-model arm pools states from the same 0.5B Qwen2.5-Coder donor, maps them to the recipient, and passes the fixed cache into the receiver. The mapping is fitted once per receiver on 192 independent calibration texts pooled to 64 slots. The same map is applied at all three budgets. The original 64-slot scores for the 1.5B and 7B receivers use the same checkpoints, prompts, and maps and carry over from the previous run.

The pooling operator averages bins in the unrotated key and value sequence, then reapplies the receiver's rotary positions to the shorter or longer sequence. The resulting accuracy reflects that specific pooling and position scheme. A smaller slot budget can therefore change both the amount of smoothing and the positions the receiver attends to.

A slot contains one key and one value per KV head per layer. Its fp16 byte size is `2 × layers × 2 × KV heads × head dimension`. Slot count and bytes per slot both matter. The table measures prompt bytes before adding the neutral function signature, which is local to the recipient. This is a cache-size comparison with the receiver's exact prefill. The text byte count measures the original prompt as UTF-8, a different format with much smaller wire payloads.

The specification alone has a median length of about 20 tokens. With five worked examples, the prefix has a median of 142 tokens and ranges from 82 to 668. The local signature adds a median of seven tokens. The split prompt as used by the benchmark has a median of 149 tokens and ranges from 89 to 681. As one tokenized string it has a median of 148.5 tokens and ranges from 89 to 680. The median UTF-8 sizes are about 336 bytes for the prefix and 352 bytes including the signature.

For example, MBPP task 17 uses this combined prompt. The donor gets the first six lines, with an additional `Code:` prefix. In the mapped-cache conditions the recipient gets only the function signature and the injected cache.

```python
# Task: Write a function that returns the perimeter of a square given its side length as input.
# Example: assert f0(3) == 12
# Example: assert f0(7) == 28
# Example: assert f0(2) == 8
# Example: assert f0(8) == 32
# Example: assert f0(12) == 48
def f0(v0):
```

[Slot-budget sweep source](neuralese_mbpp_kv_sizes.py)

Ratios in parentheses divide each arm's aggregate pass count by that recipient's exact-cache pass count. A pooled cache can solve a task that the exact cache missed, so this ratio measures score rather than agreement. The exact cache reads the original prefix at its full length and then consumes the same local signature as the other arms. Earlier fresh-prefill controls agreed with this baseline on all pass decisions for the 1.5B and 7B Coder checkpoints.

On MBPP task 399, the prompt asks for elementwise XOR across two tuples and demonstrates tuple outputs. The 7B's 32-slot native cache led it to compute the right XOR values and return a list, failing all three assertions. With 64 slots it generated `return tuple(v0[i] ^ v1[i] for i in range(len(v0)))` and passed. This is one example where pooling preserved the operation and lost the output type. [Per-task 7B outputs](results_neuralese_mbpp_kv_sizes_coder7.json)

### Native caches

| Recipient | Exact baseline | 32 slots | 64 slots | 128 slots |
|---|---:|---:|---:|---:|
| Qwen2.5-Coder-1.5B-Instruct (4-bit) | 37/64 | 9/64 (24%) | 14/64 (38%) | 21/64 (57%) |
| Qwen2.5-Coder-3B-Instruct (4-bit) | 42/64 | 2/64 (5%) | 13/64 (31%) | 28/64 (67%) |
| Qwen3-4B-Instruct-2507 (4-bit) | 41/64 | 0/64 (0%) | 0/64 (0%) | 19/64 (46%) |
| Qwen2.5-Coder-7B-Instruct (3-bit) | 45/64 | 17/64 (38%) | 34/64 (76%) | 42/64 (93%) |

### Mapped 0.5B donor caches

| Recipient | 32 slots | 64 slots | 128 slots |
|---|---:|---:|---:|
| Qwen2.5-Coder-1.5B-Instruct (4-bit) | 2/64 (5%) | 2/64 (5%) | 1/64 (3%) |
| Qwen2.5-Coder-3B-Instruct (4-bit) | 3/64 (7%) | 1/64 (2%) | 2/64 (5%) |
| Qwen3-4B-Instruct-2507 (4-bit) | 0/64 (0%) | 0/64 (0%) | 0/64 (0%) |
| Qwen2.5-Coder-7B-Instruct (3-bit) | 1/64 (2%) | 0/64 (0%) | 0/64 (0%) |

### KV payload per example

| Recipient | Median prefix tokens | Exact native, median | 32 slots | 64 slots | 128 slots |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-Coder-1.5B-Instruct (4-bit) | 142 | 3.88 MiB | 0.88 MiB | 1.75 MiB | 3.50 MiB |
| Qwen2.5-Coder-3B-Instruct (4-bit) | 142 | 4.99 MiB | 1.12 MiB | 2.25 MiB | 4.50 MiB |
| Qwen3-4B-Instruct-2507 (4-bit) | 142 | 19.97 MiB | 4.50 MiB | 9.00 MiB | 18.00 MiB |
| Qwen2.5-Coder-7B-Instruct (3-bit) | 142 | 7.77 MiB | 1.75 MiB | 3.50 MiB | 7.00 MiB |

### Native caches capped at 128 slots

| Recipient | Prefixes above 128 | Exact on longer prefixes | Pooled on longer prefixes | Capped across all | Native KV bytes used |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-Coder-1.5B-Instruct (4-bit) | 34/64 | 21/34 | 6/34 | 22/64 (59%) | 63% |
| Qwen2.5-Coder-3B-Instruct (4-bit) | 34/64 | 21/34 | 10/34 | 31/64 (74%) | 63% |
| Qwen3-4B-Instruct-2507 (4-bit) | 34/64 | 21/34 | 0/34 | 20/64 (49%) | 63% |
| Qwen2.5-Coder-7B-Instruct (3-bit) | 34/64 | 23/34 | 21/34 | 43/64 (96%) | 63% |

A fixed 128-slot cache shortens 34 of the 64 inputs and expands the other 30. The capped column combines the already measured exact-cache results on inputs of at most 128 tokens with the pooled results on longer inputs. The byte ratio sums prefix payloads over the whole dataset. At 128 slots, all 19 Qwen3-4B passes came from expanding short inputs. On the genuinely compressed inputs the Coder-7B pooled cache solved 21/34, versus 23/34 with the exact cache.

The 32, 64, and 128 fixed slots represent 23%, 45%, and 90% of the median 142-token native prefix. The 4B uses 144 KiB per slot, compared with 56 KiB for the 7B. These are fp16 KV payload sizes that exclude allocator overhead, transport, and decoding runtime. The 7B uses 3-bit weights, and the other recipients use 4-bit weights. The 4B is a general-purpose Qwen3 checkpoint. The results therefore describe these specific models and this pooling operator. The 4B resumed from saved rows with smaller batches after the memory guard intervened.

### Controls for successful mapped runs

Each row below counts only successful task–budget combinations from the mapped-cache arm. The wrong-donor rerun picks a different task with the closest donor prompt length, preferring the same function signature. The header-only rerun sees the same stripped signature with an empty prefix. These conditional checks show that the sparse wins depended on the tested cache in these controls. They also show that even the best mapped budget solved only 3/64 tasks, about 7% of its recipient's exact baseline.

| Recipient | Mapped successes audited | Wrong donor passed | Signature alone passed |
|---|---:|---:|---:|
| Coder-1.5B | [5](results_neuralese_mbpp_kv_sizes_controls_coder15.json) | 0 | 0 |
| Coder-3B | [6](results_neuralese_mbpp_kv_sizes_controls_coder3.json) | 0 | 0 |
| Qwen3-4B | [0](results_neuralese_mbpp_kv_sizes_controls_qwen34.json) | 0 | 0 |
| Coder-7B | [1](results_neuralese_mbpp_kv_sizes_controls_coder7.json) | 0 | 0 |

Per-task outputs include generated code, assertion results, and prompt lengths. [1.5B](results_neuralese_mbpp_kv_sizes_coder15.json) · [3B](results_neuralese_mbpp_kv_sizes_coder3.json) · [4B](results_neuralese_mbpp_kv_sizes_qwen34.json) · [7B](results_neuralese_mbpp_kv_sizes_coder7.json)
