# Reproduce the experiments

For an overview and a replay from saved predictions, see the [README](README.md).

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

### Code and retrieved-passage pilots

The follow-up scripts use 4-bit MLX checkpoints. The retrieved-passage pilot expects Qwen3.5-0.8B and Qwen3.5-2B under `work/codebase_transfer_qwen35/{0.8B,2B}`, with pinned revisions recorded in [the code pilot results](outputs/results_codebase_latent_transfer_qwen35.json). Use MLX 0.32.5, MLX-LM 0.32.2, Transformers 5.24.1, NumPy, and Pillow in the follow-up environment. With the weights in place, run these stages sequentially from the repo root.

```sh
for stage in source target diagnose strength; do
  python outputs/retrieved_text_calibration.py --stage "$stage" || break
done
python outputs/retrieved_full_text_check.py
```

The audit reads the saved multiple-choice results and runs the direct-name and fact-only full-text controls. The [technical report](outputs/activation_transfer_efficiency_report.md#pilot-on-two-file-code-questions) links the code and prose scripts and per-case artifacts. The [Jacobian-space report](outputs/jspace_replication_report.md#run-order) has its own setup and run order.

### MBPP cache-budget sweep

The [MBPP report](outputs/neuralese_kv_pilot_report.md) includes the published comparison and saved programs. The sweep uses the same 64 sanitized MBPP tasks for all recipients, with five demonstrations and a 128-token greedy continuation. The scorer uses the Apple Command Line Tools Python inside a macOS sandbox. Install PyArrow 26.0.1 and Pillow in the environment and put the MLX packages and Transformers 5.24.1 on `PYTHONPATH` as in the code pilots. The five snapshots and sweep intermediates take roughly 13 GiB combined, in addition to the Python environment.

Clone the [Neuralese Swarms repository](https://github.com/Ayan-Bandyopadhyay/neuralese-swarms) to `work/neuralese-swarms` and check out `66fbbd6e629ba5e341664d3b6f7a9a6f9a109590`. The harness reads the pinned upstream signature extraction and function-body cleanup routines. From [sanitized MBPP at the pinned revision](https://huggingface.co/datasets/google-research-datasets/mbpp/tree/4bb6404fdc6cacfda99d4ac4205087b89d32030c/sanitized), save the train and test Parquet files as `work/neuralese_kv/train.parquet` and `work/neuralese_kv/test.parquet`.

| Checkpoint on Hugging Face | Revision | Local path |
|---|---|---|
| mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit | `6b16732e5af5cd9bd600186ad59fa618867ef7a4` | `work/codebase_transfer/0.5B` |
| mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit | `b3252a2f97102b1fb1571fec2c9b27219a8536be` | `work/codebase_transfer/1.5B` |
| mlx-community/Qwen2.5-Coder-3B-Instruct-4bit | `3dd939c621c08e5753d5b89f35a2642cd83b98ca` | `work/qwen25_coder_3b_4bit` |
| mlx-community/Qwen3-4B-Instruct-2507-4bit | `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b` | `work/qwen3_4b_2507_4bit` |
| mlx-community/Qwen2.5-Coder-7B-Instruct-3bit | `a5ed5c3fb82a68cfd1682b910ac8a492249bbe3e` | `work/qwen25_coder_7b_3bit` |

With the checkpoints and data installed, prepare the shared donor captures. These commands assume the MLX dependencies are on `PYTHONPATH` and the chosen Python environment is active.

```sh
export PYTHONPATH="outputs:${PYTHONPATH:-}"
export MBPP_CODER_7B_DIRECTORY=work/qwen25_coder_7b_3bit
python outputs/neuralese_kv_pilot.py --stage source --checkpoint-dir work/neuralese_kv
python outputs/neuralese_mbpp_examples64.py --stage prepare --checkpoint-dir work/neuralese_kv
python outputs/neuralese_mbpp_examples64.py --stage source --checkpoint-dir work/neuralese_kv
```

Run the capture, alignment, and evaluation stages sequentially with the memory guard. The 7B uses its original pooled map so the sweep can vary only the slot count. Generate that map first with the `capture` and `fit` stages of `neuralese_mbpp_qwen25_7b_kv.py`. Archived 64-slot predictions are reused for the 1.5B and 7B checkpoints where the prompt and model are identical.

```sh
python - <<'PY'
from pathlib import Path
import run_published_qwen_pair as guard

root = Path("work/neuralese_kv")

def run(script, stages, rss):
    guard.WORKER = Path("outputs", script).resolve()
    for stage in stages:
        error = guard.run_stage(stage, root, 60, bounded_prefix=True, rss_limit_mib=rss)
        if error:
            raise SystemExit(error)

run("neuralese_mbpp_qwen25_7b_kv.py", ("capture", "fit"), 4600)
for model, rss in (("coder15", 3300), ("coder3", 3800), ("qwen34", 4400), ("coder7", 4600)):
    styles = ("evaluate",) if model == "coder7" else ("capture", "align", "evaluate")
    run("neuralese_mbpp_kv_sizes.py", tuple(f"{style}_{model}" for style in styles), rss)
    run("neuralese_mbpp_kv_sizes.py", (f"audit_{model}",), rss)
PY
```

The per-model JSON files report per-task predictions, lengths, and bytes per slot. A stop from the memory guard leaves completed evaluation rows in `work/neuralese_kv` for the next invocation. The 4B model defaults to one task and one continuation at a time after larger batches triggered the guard. The slot sweep uses greedy unit-test pass rates. The sampled experiments are reported with their own attempt counts and task denominators. To regenerate the comparison tables from the saved predictions, run `python scripts/kv_sweep_summary.py`.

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
