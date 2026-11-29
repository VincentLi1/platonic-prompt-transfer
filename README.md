# Platonic prompt transfer

These experiments ask whether a small language model can read context once and hand reusable information to another model as activations. The bulletin task tests facts and two-record joins. The support-policy task assigns actions to ticket categories. The priority task asks the recipient to compare two transferred numbers and output a queue name. Use the saved scores to compare full text, short text, and activation transfer before running any models.

On the bulletin test, three donor families reproduce the same 76/96 result with a Qwen2.5-7B recipient. Compact text scores 77/96 and the full bulletin scores 61/96. Named slots carry the prompt-time bindings. A single state at the end of a policy fails without those slots.

## Quickstart

Clone the repository and run this from its root with Python 3.11. It replays saved outputs using only the standard library and shows how changing the donor's priorities changes the 7B answer to an otherwise identical request.

```sh
python3 scripts/demo.py
python3 scripts/demo.py --experiment iheval
```

The first replay returns blue under one donor and red under the other on the priority task. The second changes the answer to the same IHEval passage by swapping the donor's language policy. Both print aggregate scores below the example.

See [project results](RESULTS.md) for the factual replication, cross-family transfer, public-data pilots, and the limits of the serving-cost comparison.

## Local model runs

Use Apple silicon macOS, Python 3.11, and a machine with at least the 16 GB of unified memory used for the original runs. Allow roughly 13 GB of disk space for models and dependencies. Run commands from the repository root. Public Hugging Face model snapshots require network access on the first download. The pinned repository IDs and revisions are in the Python model definitions referenced by the download script.

```sh
python3.11 -m venv .venv
.venv/bin/pip install torch==2.15.0 transformers==4.57.6 numpy==2.4.6 scipy==1.17.1 safetensors==0.8.0
.venv/bin/pip install --target .mlx --no-deps mlx==0.32.5 mlx-metal==0.32.5 mlx-lm==0.32.2 sentencepiece==0.2.3 protobuf==7.36.2
.venv/bin/pip install --target .lfm transformers==5.24.1
export PYTHONPATH=outputs:.mlx
.venv/bin/python scripts/fetch_checkpoints.py qwen15 qwen7_mlx smol lfm
```

The Qwen streamer uses Transformers 4.57.6 from the virtual environment. The two bulletin donor captures use 5.24.1. The LFM loader imports the custom architecture code from the pinned LFM model snapshot. Install MLX with the explicit dependencies shown above so its Transformers dependency does not replace 4.57.6.

To reproduce the bulletin data and the full score file, run the base stages followed by the additional comparison stages. These sequential jobs use the macOS memory guard. Expect each stage to print its name and exit status. Long full-bulletin batches on the original laptop took several minutes.

```sh
.venv/bin/python scripts/launch_reusable_context_bank.py \
  capture_qwen15 capture_qwen7 fit qwen7_controls qwen7_bank qwen7_full \
  qwen15_reasoning qwen15_excerpt capture_large_source_qwen7 capture_small_target_qwen15 \
  fit_size qwen15_size_bank qwen7_size_bank qwen15_direct_baselines qwen7_direct_baseline \
  qwen15_join_baselines qwen7_join_baseline qwen15_clarified qwen7_clarified summarize
PYTHONPATH=outputs:.lfm:.mlx .venv/bin/python outputs/transfer_generalization.py capture_smol capture_lfm
.venv/bin/python outputs/transfer_generalization.py \
  policy_capture policy_score priority_capture priority_score \
  priority_capture_qwen7 priority_score_qwen7 bulletins summarize
```

The cross-family bulletin stages need `work/reusable_context_bank_checkpoints/qwen7.npz` from `capture_qwen7`. To run just those additional experiments, run that capture first and then the last two commands. Each command accepts a subset of stages, so a failed stage can be retried with the earlier successful checkpoint files in place.

With the same Qwen and SmolLM2 checkpoints and `PYTHONPATH=outputs:.mlx`, run the smaller benchmark pilots as follows:

```sh
.venv/bin/python outputs/iheval_policy_pilot.py
.venv/bin/python outputs/ruler_chain_pilot.py
```

The IHEval pilot downloads the pinned upstream file on its first run and validates its SHA-256 checksum. It uses six unchanged passages with new output policies. The RULER-inspired pilot generates and checks its own short variable chains. Both return counterfactual scores for the same request under two different sources. These are adapted tests with one-token answers. Their scores cannot be compared directly with the official benchmark leaderboards.

To test donor size and length, fetch the 135M checkpoint and run the limits experiment after the IHEval capture. It reuses the same six requests and Qwen target alignment capture.

```sh
.venv/bin/python scripts/fetch_checkpoints.py smol135
.venv/bin/python outputs/donor_limits.py
```

The script checks first-block captures at three selected positions against an ordinary model forward on the short policies. The long inputs use causal attention from those positions over the complete preceding prefix. Results include the embedding-only control and both model sizes at 8,192 donor tokens.

## Inputs and measurements

- **Bulletins** contain six town-to-director records, six route-to-town records, and unrelated notes. A direct lookup asks for a town's director. A join first finds a route's destination and then its director.
- **Policies** assign four fictional ticket categories to four outcomes. Each pair changes the assignments, and the captured states are reused for four requests without access to those requests during capture.
- **Priorities** assign four queues numerical priorities. A request names two queues and the recipient chooses the one with the smaller number. Both policies and priorities use six pairs for map fitting and six different pairs for testing.
- **Activation bank** means the hidden states read at the donor's value tokens after its first decoder block. A fitted map transforms the states into the recipient's space. The patched prompt can provide named slots, or the policy pilot can try one state at an end marker with all policy rows omitted.
- **Greedy** evaluates the unrestricted next token. **Candidate** ranks only the expected vocabulary. **Paired** counts a hit only when the model answers correctly for both versions with different gold answers. The counts share questions and documents, so individual prompts are not independent experimental replicates.
- **Serving cost** estimates use token counts and parameter sizes. Use a full-text baseline with prefix caching for a shared system prefix, and check short text at the same accuracy. One-token answers from these disk-streamed local runs do not measure production throughput.

## Outputs

- [Experiment report](outputs/activation_transfer_efficiency_report.md) describes the Qwen experiments, controls, examples, and theoretical serving costs.
- [Bulletin scores](outputs/results_reusable_context_bank.json), generated by the bulletin `summarize` stage, contain `summary`, `token_costs`, `documents`, and `questions`. Each question includes its targets and per-method predictions. Token cost fields refer to the original setup, while names containing `clear` refer to the revised instructions.
- [Generalization scores](outputs/results_transfer_generalization.json), generated by the second `summarize` stage, contain results for the two additional donor families and the policy and priority conditions. `predictions` lists answer, greedy continuation, candidate choice, and prompt tokens. `policy_pairs` and `priority_pairs` list the underlying assignments in score order. The first six pairs in each list fit the map and the last six pairs produce scored requests.
- [IHEval pilot scores](outputs/results_iheval_policy_pilot.json) and [RULER-inspired pilot scores](outputs/results_ruler_chain_pilot.json) include per-condition `summary` and individual `predictions`. An individual hit requires one correct answer. A paired hit requires both correct counterfactual answers to unchanged recipient text. The wrong-donor control reports correctness against the original target even though it receives the opposite donor.
- [Donor size and length scores](outputs/results_donor_limits.json) list the same IHEval requests with smaller and longer donor captures. `donor_tokens` reports the actual input lengths.

## Troubleshooting and reproducibility

- If the guard declines a stage, free memory and retry that stage. It checks system memory pressure even when model files are present.
- If a model file is missing, run the fetch script for that model. The 7B is the pinned 4-bit MLX checkpoint. The 1.5B is the FP16 Qwen base checkpoint.
- A Qwen rotary-embedding signature error usually means that the LFM-only Transformers version is on the Qwen import path. Run Qwen stages with `PYTHONPATH=outputs:.mlx`.
- A missing Qwen alignment capture in the cross-family run means the `capture_qwen7` stage has not written the checkpoint used as the alignment target.
- Scores and paired splits use fixed synthetic datasets. Differences in device kernels, quantization, or library versions can change near-tied predictions. Keep the pinned checkpoints and report both greedy and candidate scores when comparing runs.

The related work includes activation alignment in Plato’s Key and trained instruction compression with gist tokens. [Plato’s Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) · [Learning to Compress Prompts with Gist Tokens](https://arxiv.org/abs/2304.08467)
