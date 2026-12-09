# What crosses between models at prompt time?

The strongest result is that a recipient can use newly assigned values after a small donor reads them once. The recipient can apply those values to multiple later queries. The effect holds across model families when the intervention supplies states to named slots in a fixed template. The experiments also test what happens when those slots are removed.

[Reusable context and policies](#reusable-context-and-policies) · [Python repository QA](#python-repository-qa) · [Retrieved passage QA](#retrieved-passage-qa) · [Multimodal steering](#multimodal-steering)

## Factual transfer and intervention location

On CounterFact, Qwen2.5-7B → Qwen2.5-1.5B achieved 118/332 aligned transfers (35.5%) and 127/332 recipient self-swaps (38.3%). Cheng et al.’s plotted rates for those model sizes were about 39% and 63%. This is a matched model direction using a substitute dataset and a quantized local donor. On 62 matched multi-token swaps, replacing the whole subject improved aligned transfer from 31 to 54 hits and self-swap from 28 to 58. Replacing the subject span also increased transfer in both MORENA ↔ LFM3 directions. The whole-span numbers describe matched subsets. [Original study](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)

## Reusable context and policies

In the clarified bulletin test, three donors spanning Qwen2.5, SmolLM2 and LFM3 produced identical outputs with a Qwen2.5-7B recipient. Each donor read the full bulletin before receiving any questions. The receiver got 76/96 correct, compared with 61/96 for the full written bulletin and 77/96 for the compact written table. Its prompt averaged 180 tokens, versus 648 for full text. Prefix-aware dense prefill estimates were about 60–68% lower than full text for the cross-family pairs. Compact text supplies the same recipient context reduction.

In support routing, SmolLM2 → Qwen2.5-1.5B got 45/48, matching compact text. The one-state intervention at the policy end marker got zero paired hits when the named fields were absent. In priority comparison, SmolLM2 → Qwen2.5-7B got 41/48, compared with 42/48 for compact text and 45/48 for full text. The published replay in this repository shows a change from blue to red on identical recipient text after changing the donor's numerical priorities.

Earlier command experiments also separated redirecting the recipient's existing lookup from supplying a new definition. Replacing the value in a named slot tracked the written-definition baseline closely. Generic carryover before the question was weaker. On a tested three-model route, composing the maps matched direct transfer on the missing-definition prompts. A full forward relay retained 25/72 paired hits versus 28/72 for the corresponding direct patch. [Detailed controlled experiments and cost assumptions](outputs/activation_transfer_efficiency_report.md) · [Per-case bulletin and policy results](outputs/results_transfer_generalization.json)

## IHEval language passages with new policies

We inspected six unchanged English, Chinese, and Spanish passages from the released language-detection task. We set aside the original JSON answer format and added two artificial language-to-color policies. This adaptation tests whether a previously unseen policy controls answers on real inputs. The prompts use causal prefixes in base checkpoints and do not test instruction precedence under chat roles. SmolLM2-360M reads the policy before any of the six requests arrives. A fitted map turns its three value states into patches for the Qwen2.5-7B recipient. The one-state condition uses the end marker after decoder block eight with all three rows removed.

| Condition | Individual / 12 | Pairs / 6 | Mean recipient tokens |
|---|---:|---:|---:|
| Full written policy | 10 | 5 | 244.3 |
| Compact written policy | 11 | 5 | 194.3 |
| Named activation slots | 10 | 4 | 194.3 |
| Same slots with the opposite donor | 1 | 0 | 194.3 |
| Unpatched slots | 0 | 0 | 194.3 |
| End-marker state with no slots | 0 | 0 | 179.3 |
| No slots or patch | 0 | 0 | 179.3 |

For passage 114 about English fire service plans, the identical blank-slot prompt gives `red` with the donor that maps English to red and `blue` with the donor that maps English to blue. Using the opposite donor reverses both responses. Across the pilot the wrong-donor condition follows the policy it actually receives on 10/12 requests. All results score one greedy continuation. The two policies assign different targets to every passage. A paired hit requires both versions to be correct.

The policy prefixes use 73 recipient tokens in full and 23 in compact or patched form. Across six calls, with an ideal cache through the policy boundary and a full 80-token SmolLM2 donor read charged once, the patched condition uses about 4% less estimated dense prefill work than full text. The unchanged passage dominates the recipient input. Compact text uses the same 23-token prefix and skips donor work. [IHEval source and task](https://github.com/ytyz1307zzh/IHEval) · [Per-case pilot results](outputs/results_iheval_policy_pilot.json)

## RULER-inspired variable tracing

RULER variable tracking asks for the set of variables sharing a value in a long context. This smaller adaptation asks for the terminal color reached by following two links through nine assignments. It changes both the link structure and the root color bindings between versions. SmolLM2 reads the graph with interleaved distractors before any question. Qwen2.5-7B receives either written assignments or nine named slots patched with the mapped donor value states. Eight pairs fit the maps and six different pairs supply 24 scored prompts. [RULER paper and worked examples](https://arxiv.org/html/2404.06654)

| Condition | Individual / 24 | Pairs / 12 | Mean recipient tokens |
|---|---:|---:|---:|
| Full written graph with distractors | 9 | 2 | 254 |
| Compact written graph | 9 | 3 | 94 |
| Named activation slots | 9 | 3 | 92 |
| Same slots with the opposite donor | 8 | 1 | 92 |
| Unpatched slots | 0 | 0 | 92 |

For one held-out graph pair, the query about Lima follows `Lima → Delta → Gamma → blue` with one donor and `Lima → Delta → Alpha → red` with the other. Both answers follow their respective donors. Across the pilot, the text recipient was only correct on 9/24, and the opposite-donor control scores nearly as well as the intended donor on individual answers. The aggregate is inconclusive as evidence for reliable two-link transfer. It motivates screening the text recipient for this chain task before scaling context length. [Per-case pilot results](outputs/results_ruler_chain_pilot.json)

## Serving conclusion

The clearest positive evidence is for structured prompt-time values carried between frozen models. The named-slot interventions approach the corresponding written prompts, while the early or mid-layer end-marker interventions have yet to demonstrate template-free policy loading. Recipient token counts and estimated prefill work show headroom against padded full text. An inference tool needs an accuracy and runtime comparison against compact text with prefix caching, including effects of a warm policy cache and a workload with policy churn.

## Smaller and longer donors

We reused the six IHEval passages and the two held-out policies, keeping the 7B recipient and patch positions fixed. The 135M and 360M donors read three explicit language-to-color rules. The 2,048- and 8,192-token tests add irrelevant text before those rules so the selected first-layer queries attend over the long prefix. Each map is still fitted on the original short policies. This tests robustness to a long donor input with a fixed amount of relevant information. [SmolLM2-135M model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) · [SmolLM2-360M model card](https://huggingface.co/HuggingFaceTB/SmolLM2-360M)

The selective first-block implementation evaluates queries and the output feed-forward network only at the three value positions. It computes keys and values across the prefix and uses the ordinary causal mask. On short inputs the captured values agree with a standard model forward within floating-point tolerance. The embedding control simply looks up the donor's three token embeddings at the known value slots before mapping them into the recipient. It performs no donor attention.

| Donor input and capture | Individual / 12 | Pairs / 6 |
|---|---:|---:|
| SmolLM2-360M, 80 tokens (original pilot) | 10 | 4 |
| SmolLM2-135M, 80 tokens | 10 | 4 |
| SmolLM2-135M, 2,048 tokens | 10 | 4 |
| SmolLM2-135M, 8,192 tokens | 10 | 4 |
| SmolLM2-360M, 8,192 tokens | 10 | 4 |
| SmolLM2-135M embeddings, zero decoder blocks | 10 | 4 |

Every row gives the same 12 answers. The 8,192-token runs reach the configured context length of these checkpoints. The result shows that early states can carry the three matched values despite the long preceding input. The embedding-only control also preserves every answer. This task exercises transport of explicit values at known positions, and a parser can obtain those values without running attention. The amount of information successfully retained did not increase with length.

In an illustrative cold-start comparison with an 8,192-token policy in both tokenizers, charging a full 135M donor read and a 23-token recipient policy prefix is about 98% less dense work for policy ingestion than prefill on the 7B. Across six calls with the measured passage lengths and each policy prefix cached once, the estimated saving is about 87%. These comparisons assume equal accuracy and exclude attention, output generation, transport, and implementation overhead. We have no measured 7B accuracy or runtime at 8,192 tokens in this test. A warm full-text cache already amortizes policy ingestion, and the 23-token compact text prefix has the same recipient context as the activation bank. [Per-case length and size results](outputs/results_donor_limits.json)

## Python repository QA

On synthetic Python repos, a Qwen3.5-0.8B donor read the source before seeing the question. Qwen3.5-2B received a scaffold that named functions and modes, with placeholders for return values and registry targets. Across eight short snapshots, mapped activations answered 8/8 direct questions and 1/8 cross-file questions. The recipient's own captured states answered 8/8 and 6/8. Gold-retrieved code excerpts scored 8/8 on both. [Exact prompts and model comparisons](outputs/activation_transfer_efficiency_report.md#qwen35-follow-up-on-the-identical-repositories)

In a fresh registry test, both models calibrated on the same isolated function names. The calibration prompts contained zero test bindings. Using the original query and restricting scoring to valid answer tokens, shared names raised route identification from 3/8 to 5/8 and end-to-end answers from 1/8 to 5/8. The wrong-roster and shuffled maps each scored 2/8 end to end. With explicit A–F choices, the end-to-end result improved from 2/16 to 5/16, with full text at 6/16. A separate one-step J-Comm-inspired pilot gave identical answers with the soft output distribution alone and with the mapped Jacobian component added. [Fresh registry test](outputs/activation_transfer_efficiency_report.md#new-registries-after-a-name-only-exchange) · [J-Comm pilot](outputs/activation_transfer_efficiency_report.md#name-list-calibration-and-query-conditioned-j-comm-pilot)

## Retrieved passage QA

Qwen3.5-0.8B read a fictional exhibit update and the question. The 2B recipient got the same question and six candidate rooms, with the passage reserved for the full-text control. Each map used six separately written calibration examples. Sharing neither the query nor the room names, sharing either one, and sharing both all yielded 4/16 at unit strength, with identical predictions to the question-only baseline. The unit-strength recipient-native patch also scored 4/16. An exploratory generic map scored 7/16 at four times strength, compared with 2/16 each for the shuffled map and the other passage. A soft answer-distribution relay scored 8/16 in its own prompt format, with 2/16 for a blank hint and 9/16 for the donor's hard answer letter. [Calibration, gain, and relay controls](outputs/activation_transfer_efficiency_report.md#query-and-keyword-calibration-for-retrieved-prose)

| Recipient prompt | Full passage | Question only | Mapped patch, unit strength |
|---|---:|---:|---:|
| Original letter choices, two orders | 10/16 | 4/16 | 4/16 |
| Direct room name, distinct passages | 8/8 | 0/8 | Untested |

The direct-answer run used the original passages and greedy decoding without answer choices. The 16 original rows repeat eight identical direct-answer inputs once each. [Prompt audit and saved predictions](outputs/activation_transfer_efficiency_report.md#full-text-prompt-audit)

## KV compression on MBPP

The donor sees a Python function specification and five worked examples. The recipient gets the function signature and generates one body, which must pass every held-out assertion. On the 64 matched tasks, Qwen2.5-Coder-7B passed 45 with its exact cache and 17, 34, and 42 with its own cache pooled to 32, 64, and 128 slots. The 64-slot budget retained 76% of baseline performance with 45% of the median native positions. Mapping the 0.5B donor cache into 7B passed at most one task at any of the tested budgets. [Full comparison, controls, and saved programs](outputs/neuralese_kv_pilot_report.md#recipient-size-and-kv-slot-budget)

The spec and examples have a median length of 142 tokens and range from 82 to 668. With the signature, the split prompt has a median of 149 tokens. The 7B’s 64-slot cache occupies 3.50 MiB in fp16, compared with 7.77 MiB for its median exact prefix. The same complete prompt takes around 352 bytes as UTF-8 text. [Reproduce the sweep](REPRODUCE.md#mbpp-cache-budget-sweep)

On the 34 prompts longer than 128 tokens, the 7B’s pooled native cache passed 21 tasks, compared with 23 for its exact cache. The 4B’s pooled cache passed 0 of those 34, compared with 21 for its exact cache. The four checkpoints differ in architecture, training, or weight precision, so this comparison measures the tested checkpoints. [Length-filtered results and storage](outputs/neuralese_kv_pilot_report.md#native-caches-capped-at-128-slots)

## Sampled KV compression on coding benchmarks

Qwen2.5-Coder-7B-Instruct (3-bit MLX) prefills the task prefix and generates code from the exact or pooled cache plus a short text suffix. Sampling uses temperature 0.7, top-k 40, and a 128-token continuation limit. HumanEval and APPS use the sanitized MBPP pilot layout with a task description, five task-specific input/output examples, and a function signature. The unit tests check the generated function on held-out cases.

| Benchmark | Cache | Pass@1 | Pass@3 | Pass@5 | Pass@10 |
|:---|:---|---:|---:|---:|---:|
| Sanitized MBPP pilot | Exact | 64.6% | 52/64 (81.3%) | — | — |
| Sanitized MBPP pilot | 80 slots | 51.0% | 47/64 (73.4%) | — | — |
| Original-format MBPP test split | Exact | 36.7% | 259/500 (51.8%) | — | — |
| Original-format MBPP test split | 80 slots | 12.7% | 113/500 (22.6%) | — | — |
| HumanEval pilot | Exact | 63.7% | 82.9% | 89.9% | 29/30 (96.7%) |
| HumanEval pilot | 91 slots | 40.7% | 64.2% | 73.1% | 24/30 (80.0%) |
| APPS pilot | Exact | 31.7% | 50.4% | 59.5% | 22/30 (73.3%) |
| APPS pilot | 120 slots | 19.0% | 33.6% | 40.2% | 15/30 (50.0%) |
| APPS pilot | 180 slots | 22.7% | 37.8% | 44.2% | 15/30 (50.0%) |

Pass@k estimates the chance of at least one passing program in k attempts from the saved draws for each task. At the full attempt count it is the fraction of tasks solved. Each artifact contains the per-task programs, pass decisions, and prefix length. [Sanitized MBPP pilot](outputs/results_neuralese_mbpp_kv_passn_pilot.json) · [Original-format MBPP](outputs/results_neuralese_mbpp_kv_passn_mbpp.json) · [HumanEval](outputs/results_neuralese_mbpp_kv_passn_mbppstyle_humaneval_pass10.json) · [APPS](outputs/results_neuralese_mbpp_kv_passn_mbppstyle_apps_pass10.json)

The two MBPP runs differ in task mix, examples, output format, and test version. On the 64 shared tasks, rescoring the pilot programs on the original tests gave 46/64 with exact KV and 43/64 at 80 slots. Programs generated with the original-format setup scored 39/64 and 16/64 on those same tests. This comparison captures the combined effect of the generation setup changes. [Paired rescore](outputs/results_neuralese_mbpp_kv_diagnose.json)

The APPS sample contains 12 test and 18 train tasks, all used for evaluation. Six prefixes already fit in 180 slots and reuse the exact cache. On the 24 longer prefixes, exact KV solved 18, 120 slots solved 10, and 180 slots solved 11 at pass@10. Across all 30 tasks, the caps saved 49.8% and 28.1% of exact prefix KV bytes, respectively.

## Multimodal steering

The laptop replication of Murphy and Brostow's Jacobian-space result used Pythia-160M and DeiT-Tiny. Matched text → vision and vision → text rotations gave +2.53 and +2.44 nats of mean target-relative logit lift, versus +0.16 and +0.13 with shuffled maps. Within-modality steering was stronger in the matched comparisons. The grounded vision-to-text pilot recovered zero exact answers through mapped activations. Audio results are exploratory. [Replication, photo QA, and audio results](outputs/jspace_replication_report.md)
