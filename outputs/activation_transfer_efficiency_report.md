# Can a smaller donor carry context for a larger recipient?

## What we tested

The donor and recipient use the same underlying Qwen2.5 family. The local primary comparison uses Qwen2.5-1.5B to read the document and transfers to Qwen2.5-7B, using the streamed 4-bit 7B checkpoint. The two donor documents for each trial imply different correct answers to two recipient questions. The short recipient prompt is byte-identical across those two trials. A paired question succeeds only when the recipient produces both corresponding answers.

- **Paraphrased command definitions.** Random aliases map to six file operations. The reference describes creating a new file as putting an empty item at a previously unused pathname. It also uses a different phrasing for every other operation. The recipient is asked which alias to use. The assignment varies between documents.
- **A newer fact that conflicts with an old record.** The shorter prompt includes a fictional 2030 director assignment. The donor document lists appointments in 2040. The two versions of the document identify different new directors. This controls the availability of the update and the competing older answer. It approximates an update after training, while using synthetic facts and an explicit older record.
- **A procedure learned from demonstrations.** The donor sees examples that imply a permutation rule for three button presses. The recipient is asked about the first and second actions for a new input that never appeared in the demonstrations. The score measures rule use on the first two steps. A single model forward pass produces each answer and no action executes.

The primary intervention patches four states taken from the end of the donor context, before the donor sees either question. Those same states are reused for the two questions. We test this at blocks 8 and 16. The question-conditioned comparison lets the donor see the question and transfers one state from the final prompt token at block 23. We compare with ordinary donor answers, the 7B recipient reading all of the text, the short recipient without a patch, and an oracle excerpt. The excerpt includes only the relevant dictionary or bulletin line, or two demonstrations for the ordering task. Its selection uses the gold experimental metadata. [Implementation](command_context_bottleneck.py)

## What counts as post-training

The 2040 appointments are fictional. “Newer” refers to the contrast between the 2030 record and the 2040 bulletin inside the test. Both original Qwen2.5 model sizes were released on September 19, 2024, so genuinely new public results from 2026 would postdate these checkpoints. The benchmark retains fictional events to hold the wording, prior answer, and answer difficulty fixed across alternative bulletins. [Qwen release announcement](https://qwenlm.github.io/blog/qwen2.5/)


## Initial run

Each cell is the number of paired questions answered correctly under both donor documents, out of 24 per task. The first count uses unrestricted greedy decoding and the second ranks the allowed answers.

| Condition | Paraphrased commands | Newer facts | Demonstrated order |
|---|---:|---:|---:|
| Small donor reads full text | 2 / 2 | 8 / 15 | 1 / 1 |
| Large recipient reads full text | 12 / 12 | 23 / 24 | 3 / 3 |
| Large recipient reads oracle excerpt | 0 / 24 | 23 / 23 | 3 / 3 |
| Short recipient, unpatched | 0 / 0 | 0 / 0 | 0 / 0 |
| Four states, captured before the question, block 8 | 0 / 0 | 0 / 0 | 0 / 0 |
| Four states, captured before the question, block 16 | 0 / 0 | 0 / 0 | 0 / 0 |
| One final state, after the question, block 23 | 0 / 0 | 0 / 0 | 1 / 1 |

All 72 identity interventions preserved the exact next token. In the newer-fact condition, both models gave both updated answers on eight questions when they read the full text. All three transfer conditions still returned zero paired hits on those eight. For instance, the short prompt said that Elm's director in 2030 was Fox. The two bulletins named Shaw and Wells as the 2040 director. Both models read those updates with the full text, and the patched recipient answered Fox under both donors.

The measured average large-model input lengths for full text, oracle excerpt, and short prompt were **92.9, 30.6, 19.9** tokens for the command task, **122, 59, 38** for newer facts, and **121, 49, 27** for order prediction. The excerpt preserved the temporal greedy score. On command selection, the relevant excerpt ranked the right alias first on both arms of all 24 cases, while unrestricted decoding usually started with other words. In a constrained tool-choice interface, the candidate result is the relevant comparison. The low full-text ordering score limits the first run as a test of procedural transfer. [Initial per-case results](results_command_context_bottleneck.json)

## Structured follow-up on fresh cases

The follow-up added solved command examples for unrelated actions and consistent first-press and second-press fields in the procedural demonstrations. The donor's definitions for queried actions remained paraphrased. The temporal prompt format stayed the same. The late transfer compared full-state replacement at blocks 23 and 28 and an additive block-28 intervention, which mapped the difference between the donor's full-context and short-context states onto the recipient's short-context state.

| Condition | Paraphrased commands | Newer facts | Demonstrated order |
|---|---:|---:|---:|
| Small donor reads full text | 9 / 9 | 6 / 9 | 7 / 7 |
| Large recipient reads full text | 13 / 13 | 14 / 15 | 9 / 9 |
| Large recipient reads oracle excerpt | 0 / 1 | 16 / 16 | 3 / 3 |
| Short recipient, unpatched | 0 / 0 | 0 / 0 | 0 / 0 |
| Four states, captured before the question, block 8 | 0 / 0 | 0 / 0 | 0 / 0 |
| Four states, captured before the question, block 16 | 0 / 0 | 0 / 0 | 0 / 0 |
| One final state, after the question, block 23 | 0 / 0 | 0 / 0 | 4 / 4 |
| One final state, after the question, block 28 | 4 / 4 | 0 / 5 | 1 / 2 |
| Add mapped full-minus-short difference, block 28 | 2 / 2 | 1 / 6 | 0 / 0 |

Each cell gives greedy / candidate paired hits out of 16. All 48 identity interventions passed. The direct late patch got both questions right under both donor documents on one command reference and one ordering rule out of eight each. The donor saw each question before capture, so those hits show question-specific transfer. The pre-question state produced zero paired hits even on the eight command, five temporal, and four ordering questions that both models answered correctly with full context. The results do not establish a reusable context state or quality-matched inference savings.

Average full, excerpt, and short prompt lengths were **116.4, 36.4, 14.1** tokens for commands, **122, 59, 38** for newer facts, and **105, 48, 14** for ordering. In both runs, a selected textual bulletin line was the strongest tested way to convey the update at reduced context length, cutting large-model input by about **52%**. The excerpts were less successful at command selection in the structured format and at rule inference. This makes evidence selection and recipient prompt design important baselines for latency or cost comparisons. Both runs completed with streamed local 7B inference under the memory guard. [Follow-up per-case results](results_command_context_bottleneck_structured.json)

## What went wrong in the short recipient

The small donor sometimes gave the wrong answer even with the full document. That cannot explain every miss. On the structured cases that both models answered correctly from the full text, the pre-question patch still failed on all eight command, five newer-fact, and four order questions. Changing the donor document left the recipient's greedy prediction unchanged on all 16 command questions and all 16 newer-fact questions at both early patch sites.

For the newer facts, the short unpatched prompt gave the old officeholder on all 32 individual prompts. The block-8 and block-16 pre-question patches still gave the old name on 30 and 26, respectively. The last-block replacement displaced the old prediction but produced a token outside the list of officeholders on 28/32 prompts. Ranking only the allowed names rescued 5/16 paired updates at that site. A task-specific supervised linear readout trained on the existing training split decoded the correct updates on 8/16 paired questions from the donor's final full-minus-short states. It decoded 0/16 command and 3/16 order questions. This readout uses a fixed answer vocabulary. It measures the information an external decoder can recover from the donor, outside of recipient generation.

Two follow-ups distinguish a patch-site problem from a cross-model alignment problem. A native 7B control moves the full-context state into the same 7B short context, using the original patch sites. The matched command-lookup benchmark reruns the earlier shared-dictionary experiment in the same 1.5B → 7B direction. A fresh factual test uses a short record whose new officeholder is `unknown`. It locates the donor's entry by the town named in the query, then maps either the name's hidden state or the immediately following token into the corresponding slot. The written-record control shows what happens when the target officeholder is supplied in text. [Diagnostic implementation](diagnose_context_transfer.py)

### Matched command-lookup control

| Condition at the last command-name token | Earlier 7B → 1.5B | Matched 1.5B → 7B |
|---|---:|---:|
| Shared dictionary, expected operation | 42/48 | 47/48 |
| Conflicting dictionary, recipient's revised operation | 39/48 | 43/48 |
| Conflicting dictionary, donor operation | 0/48 | 0/48 |

The matched direction patched block 8 in both models. The recipient output matched literal substitution of the command name on all 48 cases in each dictionary condition. With the shared dictionary the unpatched model gave the donor's operation on 1/48 cases. The earlier benchmark supplies the desired binding in the recipient's text. The short-context benchmark requires the intervention to supply the binding as well as direct the lookup.

### Within-model control

| Structured short-context condition | Paraphrased commands | Newer facts | Demonstrated order |
|---|---:|---:|---:|
| 7B reads the full text | 13/16 | 14/16 | 9/16 |
| 7B self-patch before the question, block 16 | 0/16 | 0/16 | 0/16 |
| 7B self-patch at the final token, block 23 | 3/16 | 0/16 | 9/16 |
| 1.5B → 7B final-token patch, block 23 | 0/16 | 0/16 | 4/16 |

All cells are paired greedy hits. The native pre-question state failed without any cross-model map. On factual updates the native final-token patch also failed, and the old officeholder still appeared on 16/32 individual prompts. This puts part of the problem at the patch site and the receiving context. For order prediction, the native final-token patch matched the full-text paired score, while the cross-model version retained only four hits. That gap implicates the cross-model step or weaker donor task performance for that intervention.

### Targeted factual record

The fresh evaluation used 24 questions and two replacement bulletins per question. The unpatched short prompt for both bulletins had a real slot for the new officeholder, for example `In Oak, unknown took office as director this year.` It still also supplied the old record. We located the donor sentence by matching the town name and patched at either the officeholder token after block 1 or `took` after block 8. Map fitting used 32 donor/recipient training contexts.

| Short-record condition | Paired greedy hits | Paired candidate hits |
|---|---:|---:|
| Unknown officeholder, unpatched | 0/24 | 0/24 |
| Updated officeholder written into record | 24/24 | 24/24 |
| Patch the officeholder's value token | 24/24 | 24/24 |
| Patch the following token | 0/24 | 0/24 |

The value patch matched the written-record answer on all 48 individual predictions. For Oak, both short prompts started with the old director Fox. The two donor bulletins supplied Wells and Shaw. The short record answered `unknown` unpatched, then `Wells` and `Shaw` with the respective value patches. The receiving slot gives the value its town, role, and date. This is a different interface from the generic four-state prefix. It shows that a targeted latent value can deliver a temporary update, with accuracy equal to the literal record on these cases. The mean short-record input was 54 tokens, so the result does not demonstrate an efficiency advantage over providing the relevant sentence as text. [Matched lookup, self-swap, and record results](results_context_transfer_diagnostics.json)

## Cost model

Let D be document tokens, S shared short-prompt tokens, G generated tokens, and P_small and P_large the two parameter counts. With the common dense estimate of roughly two FLOPs per weight per processed token, the single-model baseline costs approximately 2 × P_large × (D + S + G). A question-conditioned latent handoff costs approximately 2 × [P_small × (D + S) + P_large × (S + G)], plus alignment and transfer overhead. A query-independent state could amortize one donor read over several questions if it preserves quality.

The large model also saves the attention work and KV cache for the D omitted tokens. Each generated token has D fewer earlier token positions in the large model's attention context. A model with L layers, H KV heads, head dimension d, and b bytes per cached scalar avoids about 2 × L × H × d × b × D bytes of KV storage for that context. The wall-clock and economic effects depend on batching, prefill and decode kernels, cache reuse, transfer overhead, and answer quality. The local benchmark streams weights from disk, so its elapsed times do not stand in for production serving.

For example, with an 8,192-token document, a 128-token short prompt, 512 generated tokens, and a 1.5B donor that reads the document and short prompt, the dense-compute estimate is **72.6% lower** with a 7B recipient and **90.7% lower** with a 70B recipient. The 70B figure is an extrapolation and treats accuracy as fixed. A hypothetical BF16 recipient with 80 layers, eight KV heads, and head dimension 128 saves approximately **2.5 GiB of KV cache** at that document length. The local Qwen 7B configuration has 28 layers and four KV heads of dimension 128, corresponding to about **448 MiB** in a BF16 cache. The actual systems can quantize the cache and reuse prefill through prefix caching.

With an FP16 activation payload, a four-position state from the local 1.5B donor is 12 KiB before metadata or compression. One state is 3 KiB. Sending the unprojected donor state and applying the fitted map at the receiver avoids paying the larger hidden width on the wire. These bandwidth costs are separate from the recipient's prompt-token and KV-cache savings.

The text baseline matters for cost. If a retriever gives the large model E relevant document tokens, its dense-compute cost beats the two-model path when E is below approximately (P_small / P_large) × (D + S), before paying for retrieval. In the 1.5B → 70B example above, that is about **178 tokens**. A single bulletin entry can fit below that threshold. A query-independent state becomes more attractive when many questions must use the same document or when the relevant evidence spans many rows, provided it preserves answer quality.

Reusable context compression also has trained baselines. Gist Tokens and AutoCompressors optimize states specifically so later tokens can use them in place of the original text. That is a different objective from aligning an ordinary hidden state with a Procrustes rotation. [Mu et al., *Learning to Compress Prompts with Gist Tokens*](https://arxiv.org/abs/2304.08467) · [Chevalier et al., *Adapting Language Models to Compress Contexts*](https://arxiv.org/abs/2305.14788)

## Reusing one donor capture across six questions

This follow-up uses a synthetic 2040 bulletin with six town-to-director records, six route-to-town records, and unrelated council notes. Eight held-out pairs of bulletins provide six questions each, three direct director lookups and three two-step route-to-town-to-director joins. Both tables change between the paired bulletins and every correct answer differs. The short recipient sees the same labelled table with `unknown` in every value slot. The donor reads the entire bulletin and supplies 12 value-token states after block 1, before any question arrives. Those exact states are reused across all six questions.

There are three text baselines. The 7B model reads the full bulletin, a compact written table containing all 12 records, or only the records retrieved by exact key. For a route question, the text retriever joins the route and town records by parsing the bulletin, then sends both lines. Two latent variants send either all 12 source vectors or eight FP16 principal coordinates per value. Separate maps and projection bases are fitted for director and town values using 12 training bulletins. The compression dimensions are fixed before scoring. A partial-patch control supplies only directors when the question also requires a route's destination.

The alignment test holds out complete record tables while reusing the schema and candidate value vocabulary. Each patched value occupies one token. The donor positions come from matching known labels in the text. The result concerns reuse of typed states for new combinations of familiar values. It leaves open how to discover useful slots and transfer unseen or multi-token values in less structured documents. [Implementation](reusable_context_bank.py)

### Accuracy

A paired hit requires both bulletins to yield their own correct answer. The table reports greedy next-token predictions on held-out bulletins.

| 7B condition | Direct | Two-record join | All |
|---|---:|---:|---:|
| Full bulletin | 19/24 | 3/24 | 22/48 |
| Exact-key excerpts | 24/24 | 24/24 | 48/48 |
| Compact written table | 23/24 | 13/24 | 36/48 |
| Raw 1.5B activation bank | 22/24 | 14/24 | 36/48 |
| PCA8 1.5B activation bank | 22/24 | 14/24 | 36/48 |
| Blank compact table | 0/24 | 0/24 | 0/48 |
| Patch only director values | | 0/24 | |

Both latent variants agree with the compact written table on 93 of 96 individual answers. Each gets 78 of 96 individual answers correct, as does the written table. The full bulletin often yields a town name for a join. Restricting answers to the six surnames increases its join score to 8/24 paired, still below the compact table and either bank. The excerpt parser already identifies the linked records, so its 24/24 join score reflects an easier evidence-selection problem for the model. [Per-question results and prompts](results_reusable_context_bank.json)

### Direct lookup with both prompts combined

Each model saw the same 48 direct questions. The full combined condition puts the donor bulletin, worked join example, and recipient question into one forward pass. The directors-only condition retains all six director rows and the original question, and removes the notes, route records, and join example. The excerpt condition supplies only the relevant row with the benchmark's usual worked example.

| Input | 1.5B correct | 7B correct |
|---|---:|---:|
| Full combined prompt | 20/48 | 42/48 |
| Compact written table with both record types | 33/48 | 47/48 |
| Six director rows and question | 39/48 | 48/48 |
| Relevant director row | 48/48 | 48/48 |

Counts are individual greedy next-token hits. On the full combined prompt, the small model's score was 28/48 when restricted to the six candidate surnames. With six director rows it rose to 42/48 under that restriction. The gap between six rows and one row therefore persists even when all allowed answers are directors. These conditions change several features of the prompt together, so the comparison does not isolate which distractors affect direct lookup.

### Two-record joins with both prompts combined

The same full-bulletin condition was scored on all 48 individual join questions for both checkpoint sizes. The tables-only condition removes the council notes and worked example while retaining all 12 records. Each cell shows individual greedy hits out of 48 and paired hits out of 24 in parentheses.

| Condition | 1.5B recipient | 7B recipient |
|---|---:|---:|
| Full combined prompt | 2 (0) | 15 (3) |
| Compact written tables with worked example | 4 (0) | 31 (13) |
| Compact written tables without worked example | 10 (1) | 18 (5) |
| Two relevant rows with worked example | 47 (23) | 48 (24) |
| 1.5B donor, raw activation bank | 4 (0) | 32 (14) |
| 7B donor, raw activation bank | 5 (0) | 33 (14) |
| 1.5B donor, PCA8 activation bank | — | 32 (14) |
| Blank table | — | 0 (0) |
| Patch only director values from 1.5B | — | 0 (0) |

The worked example increases the 7B compact-table score from 18 to 31 and reduces the 1.5B score from 10 to 4. Restricting both 1.5B conditions to the six surnames gives 10/48 without the example and 21/48 with it. The example therefore improves the small model's relative ranking of candidate surnames while reducing its greedy accuracy. The best matched text comparison for the activation bank is the compact written table with the worked example, because both conditions use the same prompt layout.

### Prompt and answer audit

For each of the 96 individual prompts, an independent parse of both versions of the input (full bulletin and compact table) recovered all 12 records with unique keys, yielding the expected surname by direct lookup or by following the route and then looking up the destination. Each answer is a single token after `Director:` for both checkpoints. The evaluator takes the greedy continuation at that exact position. It does not constrain the vocabulary or generate another token to check what follows the surname. The checkpoints are Qwen2.5 base models, with the 7B quantized to four bits.

The revised prompts explicitly delimit the demonstration and bulletin, give the lookup procedure, and ask for exactly one surname. The example matches the question type and uses a town, route, and surname absent from the test data. Both single-prompt conditions and the 7B receiving the raw 1.5B activation bank use the same instructions and end with the same question and answer label. The facts, held-out questions, and fitted state bank are unchanged.

For joins the revised instructions read, “Use only the records under BULLETIN. First find the destination town in the named route's destination row. Then find that town's director row. Return the director's surname. Answer with exactly one surname and no explanation.” One held-out prompt asks about Echo and contains the records `Echo destination: Elm` and `Elm director: Fox`, making `Fox` the required continuation after `Director:`. The original prompt gave the worked join example without an explicit output instruction.

| Revised prompt | Direct, out of 48 | Join, out of 48 | Total, out of 96 | Paired, out of 48 |
|---|---:|---:|---:|---:|
| 1.5B, full bulletin | 41 | 3 | 44 | 18 |
| 1.5B, compact written table | 46 | 16 | 62 | 25 |
| 7B, full bulletin | 45 | 16 | 61 | 27 |
| 7B, compact written table | 48 | 29 | 77 | 34 |
| 1.5B → 7B, raw activation bank | 48 | 28 | 76 | 33 |

The revised prompt raises 1.5B direct full-bulletin accuracy from 20/48 to 41/48. For full-bulletin joins, the same recipient outputs the correct intermediate town on 32 of 48 prompts, with three correct director surnames. Restricting the output to the six surnames gives 17/48 for the 1.5B and 26/48 for the 7B on full-bulletin joins. The 7B compact text and activation conditions make the same prediction on 94/96 prompts. Both improve on the full bulletin, and the compact written baseline scores one hit higher. In the earlier excerpt control, selecting the two relevant rows yields 47/48 for the 1.5B and 48/48 for the 7B. This audit replicates the benefit of shortening the evidence context and provides no accuracy advantage for the activation bank over the same compact record layout in text.

### Donor and recipient size

All four swaps use the same held-out bulletins, questions, and 12 slot positions. Same-model transfers use native states. Cross-model transfers use a fitted map into the receiving model's space. The 1.5B checkpoint runs in FP16 and the 7B checkpoint is 4-bit quantized.

| Donor → recipient | Direct | Two-record join | All |
|---|---:|---:|---:|
| 1.5B → 1.5B | 11/24 | 0/24 | 11/48 |
| 7B → 1.5B | 12/24 | 0/24 | 12/48 |
| 1.5B → 7B | 22/24 | 14/24 | 36/48 |
| 7B → 7B | 22/24 | 14/24 | 36/48 |

The 7B recipient gives the same answer with either donor on 95 of 96 individual prompts. The 1.5B recipient has zero paired join hits from either donor. It also has zero when it reads the full compact table as words, compared with 13/24 for the 7B on the same input. Even with answers constrained to the six surnames, the small model gets only 5/24 compact written joins. For these checkpoints the size effect is on using the full bank of records to answer, with little evidence that increasing donor size improves the handoff.

When a parser selects the relevant rows first, the 1.5B gets **24/24 direct**, **23/24 joins**, and **47/48 overall**. The 7B gets 48/48. The 1.5B's only miss names the destination, Maple, in place of its director, Hale. It chooses correctly when restricted to surnames. The gap largely disappears when both models receive the relevant evidence, so the experiment locates the size benefit in answering from the whole table. It leaves open the source of that benefit within evidence selection and composition.

### Examples

The identical prompt in both arms ends with `Question: Who directs the destination town for route Echo?` and `Director:`. It shows `unknown` in each of the 12 value slots. Bulletin A says `Echo destination: Elm` and `Elm director: Fox`. Bulletin B says `Echo destination: Oak` and `Oak director: Reed`. The raw and compressed patches both produce `Fox` for A and `Reed` for B. Patching only the directors produces `unknown` in both arms. The recipient needs the route-to-town binding and the town-to-director binding for this example.

For Sierra in another bulletin pair, the linked director is Reed via Maple in A and Hale via Pine in B. The compact written table and both activation banks answer Ford for both bulletins. Exact-key excerpts give Reed and Hale. This failure persists with the actual words present and goes away when the relevant rows are selected.

### Serving costs

The test generates one next token per question, so the prompt processing below includes the forward pass that produces that answer. Prefix caching assumes the shared document or table and fixed example are processed once. For retrieved text, the accounting charges the full per-question excerpt prompt. That is conservative for the excerpt baseline, which could cache any common prefix.

| 7B prompt | Input tokens for six questions, no cache | Input tokens with shared prefix cache | Mean prompt context at answer generation |
|---|---:|---:|---:|
| Full bulletin | 3,642.75 | 687.13 | 607.13 |
| Compact written table | 834 | 219 | 139 |
| Exact-key excerpts | 366.19 | 366.19 | 61.03 |
| Reused 1.5B activation bank | 834 | 219 | 139 |

In addition to the 219 large-model tokens with caching, the bank reads 559.13 tokens once with the donor. Charging the donor as if it ran the whole 1.5B network gives a dense prefill estimate **51% lower than cached full text** and **74% lower than uncached full text**, before accounting for attention and transfer overhead. The actual capture stops after the first decoder block. It also assumes the 12 value positions are already identified. If each of six replies instead generates 256 tokens, the cached estimate drops to roughly **16% lower dense work** relative to full text. The 7B still has around 468 fewer prompt positions to attend over per generated token. These are compute estimates with quality held fixed and exclude any production latency measurement.

The compact written table uses the same 219 cached recipient tokens and skips donor inference. Its fixed-schema payload averages **60 bytes** for the 12 newline-separated values. In FP16 the raw activation payload is **36 KiB** and the PCA payload is **192 bytes**, excluding shared maps, schema and wire metadata. An exact-key parser can find the evidence for both question types in this data. Giving its excerpts to the 1.5B reduces estimated dense prefill work by **89%** relative to cached 7B full text, before charging the parser. It also scores 47/48 versus 22/48. Retrieved excerpts leave fewer positions in the decoding context than either table. The latent bank demonstrates reusable transfer of structured associations. An inference-efficiency advantage over extracted text would require a task where obtaining or sending a compact text representation is materially harder.

## Cross-family transfer and reusable policy context

### Full bulletin across donor families

SmolLM2-360M and LFM3-1.7B-Base independently read the same full bulletins. Their banks use the last token of each value span after the first decoder block. This handles the town names that tokenize into multiple pieces for these donors. Each donor has its own alignment fitted on the original training bulletins. The 7B recipient uses the same clarified prompt and 12 named slots as in the Qwen-to-Qwen test.

| Qwen2.5-7B condition | Direct / 48 | Join / 48 | Total / 96 | Pairs / 48 |
|---|---:|---:|---:|---:|
| Single prompt, full bulletin | 45 | 16 | 61 | 27 |
| Single prompt, compact written table | 48 | 29 | 77 | 34 |
| Qwen2.5-1.5B donor, full bulletin | 48 | 28 | 76 | 33 |
| SmolLM2-360M donor, full bulletin | 48 | 28 | 76 | 33 |
| LFM3-1.7B donor, full bulletin | 48 | 28 | 76 | 33 |

All three activation conditions give the same answer on each of the 96 prompts. They agree with compact text on 94. The table bindings vary between documents and between training and test. The values, field names, and schema are shared across those splits. In this task, transferring states aligned separately for each donor is enough for the recipient to use associations that the donor saw in its prompt. This result concerns three donor families feeding one recipient and uses slots selected from known record labels. [Per-case scores](results_transfer_generalization.json)

In the clarified prompt, the full-text 7B input averages 648 tokens and the compact activation input averages 180. For six questions per bulletin, total 7B input is 3,888.75 tokens with full text and 1,080 with either compact format. An idealized prefix cache across the three same-type queries in each document reduces the respective totals to 1,324.25 and 388. The direct and join instructions differ before the bulletin, so they use separate cache entries in this prompt design. Charging the whole donor model for one read averages 580.75 SmolLM2 tokens or 559.25 LFM3 tokens. A dense prefill estimate proportional to parameter count times processed tokens gives **68% less work with SmolLM2** and **60% less with LFM3** versus the cache-aware full-bulletin baseline. Capture actually stops after the first block, and the estimate omits cache bandwidth, state transport, attention and runtime overhead. Once the full prefix is already warm, the savings in repeated calls come from the shorter attention context and less cached state. The compact written prompt offers the same recipient context savings and skips donor inference.

### Ticket-routing policies

SmolLM2-360M reads a compact support policy that assigns one of four decisions to each of four categories. Qwen2.5-1.5B receives each category query using the same map and states. Twelve distinct policies fit the map and twelve others are evaluated in pairs. Every decision changes between the paired policies. For example, with `billing outcome: unknown` in the same recipient prompt, a donor policy that assigns billing to `accept` makes the model answer `accept`. The corresponding policy assigning `reject` makes it answer `reject`. The evaluation uses plain causal prefixes with base models.

| 1.5B recipient, ticket routing | Individual / 48 | Pairs / 24 | Mean input tokens |
|---|---:|---:|---:|
| Full written policy with administrative notes | 44 | 20 | 84 |
| Compact written policy | 45 | 21 | 51 |
| Four named slots patched from SmolLM2 | 45 | 21 | 51 |
| Four named slots with no patch | 0 | 0 | 51 |
| No policy rows, a state patched at the end marker | 0 | 0 | 31 |
| No policy rows or patch | 0 | 0 | 31 |

The named bank reuses policy bindings without the user request at donor capture time. It matches the compact written policy, which can also be shared across requests using prefix caching. The test of one early-layer state at the end marker yields no paired improvement. This leaves template-free policy transfer unverified. [Policy implementation](transfer_generalization.py)

### Comparing transferred priorities

Each donor sees four queue priorities and no query. Each request names two queues and asks for the color whose priority number is smaller. The second policy in a pair reverses the numbers, so the correct output always flips. For example, red and blue have priorities 3 and 1 in one policy and 2 and 4 in the other. The 7B recipient answers blue and red with the same blank prompt and the two corresponding banks. The comparison rule is in the recipient instructions and the numbers are supplied by the donor.

| Priority condition | 1.5B individual / 48 | 1.5B pairs / 24 | 7B individual / 48 | 7B pairs / 24 |
|---|---:|---:|---:|---:|
| Full written policy | 24 | 0 | 45 | 21 |
| Compact written policy | 24 | 0 | 42 | 18 |
| Four slots patched from SmolLM2 | 24 | 0 | 41 | 18 |
| Unpatched slots | 24 | 0 | 24 | 0 |

The 1.5B's written baseline is at the paired floor. The 7B uses the transferred numbers to produce a color that was never itself patched. Its activation input uses 62 tokens, versus 66 for compact text and 94 for full text. The word `unknown` tokenizes one token shorter than the space-plus-digit sequence it replaces. On this small test, the full written baseline has four more individual hits than transfer. The compact text and activation methods get the same number of pairs. [Per-case scores](results_transfer_generalization.json)

### Public benchmark inspection

- **IHEval, rule following and task execution** is a candidate for the system-prompt question. The reference, aligned, and conflicting conditions separate task ability from the effect of the system role. Inspection of the task cards shows that an extraction task sets a system-wide instruction to return verbs, while the user supplies the passage and may ask for a different task. The prose and complete output matter, so testing this needs a generation and scoring loop, along with an instruction-tuned recipient. Hold out task templates and vary the necessary system instruction under a fixed user request to test prompt-time transfer. [IHEval paper and task cards](https://arxiv.org/html/2502.08745) · [Evaluation code](https://github.com/ytyz1307zzh/IHEval)
- **SysBench** supplies one system message and five user turns per dialogue. In released dialogue 1, a Wuhan tourism assistant handles an out-of-scope Beijing request and a Wuhan recommendation request that also asks for a booking. The policy requires a local food inclusion and restricts booking. Dialogue 18 uses a different policy that combines question asking, a joke count, and a language constraint. Dialogue 60 includes response rules tied to the user's wording. These samples are useful for comparing enduring behavior across different requests, but the official judge uses a model and the inspected examples are Chinese. A controlled pilot needs a strong full-text baseline and independently checkable scoring criteria. [SysBench repository](https://github.com/PKU-Baichuan-MLSystemLab/SysBench) · [Released examples](https://github.com/PKU-Baichuan-MLSystemLab/SysBench/blob/main/datas/system_benchmark_eval_datas.json)
- **RULER variable tracking** is a test of prompt-time connections at scale. In the paper's worked example, several independent assignments are embedded in noise and the answer is the full set of variables that inherit a particular value through a chain. Its deterministic answer key makes it useful for measuring dependence on chain depth and context length. A reuse experiment can ask several questions of the same generated document. Report that adaptation separately from the original benchmark. [RULER worked examples and templates](https://arxiv.org/html/2404.06654)

## Pilot on two-file code questions

Qwen2.5-Coder-0.5B read synthetic Python repository snapshots before any question was available. Qwen2.5-Coder-1.5B received either the source text, a question alone, or activations mapped from the donor. Both models used 4-bit MLX checkpoints. Six calibration snapshots used different function and mode identifiers from the eight held-out snapshots. The held-out snapshots formed four counterfactual pairs with identical questions and changed answers. Direct questions asked for a named function's return value. Cross-file questions asked for `run(mode)`'s return value, requiring a registry lookup in one file and a function lookup in another.

The indexed method replaced 12 early states in a compact receiver scaffold with `unknown` placeholders for six return values and six registry entries. The scaffold disclosed identifiers and structure. The four-position summary method used the generic end-of-snapshot marker and exposed no code scaffold. All counts below use the unrestricted greedy next token.

| Method | Short direct | Short cross-file | Long direct | Long cross-file |
|---|---:|---:|---:|---:|
| Question only | 2/8 | 0/8 | 2/8 | 0/8 |
| Full code shown to recipient | 7/8 | 8/8 | 7/8 | 6/8 |
| Gold-retrieved source excerpt | 8/8 | 8/8 | 8/8 | 8/8 |
| Cross-model indexed activation | 8/8 | 1/8 | 8/8 | 3/8 |
| Recipient's own indexed activation | 7/8 | 8/8 | 7/8 | 8/8 |
| Other repo version's mapped indexed activation | 0/8 | 1/8 | 0/8 | 1/8 |
| Cross-model four-position summary | 2/8 | 0/8 | 2/8 | 0/8 |

The median long full-code prompt was 3,116 tokens, versus 218 tokens for the indexed scaffold and 93 tokens for the selected source excerpt. The indexed result demonstrates a reusable activation handoff for direct facts. It uses predefined code slots and the dataset only tests a small synthetic repository. The byte cost of transferring vectors, context preparation, and timing were not measured. The gold-retrieved excerpt is a strong accuracy baseline and assumes the correct dependencies are already found.

For example, `pulse()` returned blue in one held-out version and purple in the other. Cross-model indexed transfer followed both changes. For `run("daily")` on those same two versions, cross-model transfer answered blue and purple, while the correct answers were green and blue. The full-source and retrieved-source controls followed the code.

[Experiment script](codebase_latent_transfer.py) · [Per-case results and complete example repository](results_codebase_latent_transfer.json)

### Qwen3.5 follow-up on the identical repositories

We reran all 32 question and context combinations with 4-bit Qwen3.5-0.8B as donor and Qwen3.5-2B as recipient. The prompt content, holdout split, answer scoring, and 12 block-one patch positions were the same. We used Qwen3.5's own chat template with thinking disabled. Different tokenization and chat formatting made the compact scaffold and full long-source prompts 234 and 3,492 tokens at the median. Qwen3.5 is a general-purpose family. Checkpoint family, size, and training all changed relative to Qwen2.5-Coder.

| Qwen3.5 condition | Short direct | Short cross-file | Long direct | Long cross-file |
|---|---:|---:|---:|---:|
| Question only | 1/8 | 1/8 | 1/8 | 1/8 |
| Blank scaffold | 0/8 | 0/8 | 0/8 | 0/8 |
| Full source | 7/8 | 6/8 | 8/8 | 5/8 |
| Gold-retrieved source | 8/8 | 8/8 | 8/8 | 8/8 |
| Cross-model indexed transfer | 8/8 | 1/8 | 8/8 | 1/8 |
| Recipient's own indexed states | 8/8 | 6/8 | 8/8 | 6/8 |
| Wrong-version indexed transfer | 0/8 | 1/8 | 0/8 | 1/8 |
| Shuffled-map indexed transfer | 4/8 | 3/8 | 3/8 | 2/8 |
| Cross-model four-position summary | 1/8 | 1/8 | 1/8 | 1/8 |

Qwen3.5 preserved direct transfer and showed no cross-file gain over the shuffled map. The long-context self-transfer comparison favored the scaffold by one case, versus two cases for Qwen2.5-Coder. It reused states from a separate full-source read by the 2B model. These counts do not establish a speedup or a general accuracy advantage. The two Qwen3.5 model workers completed sequentially and peaked at 1.83 GiB RSS. [Per-case Qwen3.5 results](results_codebase_latent_transfer_qwen35.json)

### Locating the cross-file failure

On the same eight short-repo joins, we now ask two diagnostic questions per case. The first asks which function the dispatcher names. The second supplies the correct function name and asks its return value. The original end-to-end question asks only for the ultimate color. Mixed interventions use mapped states for only one group of six slots and states from a separate recipient run for the other group.

| Qwen3.5 condition | Find the function | Get its color when named | Answer the original join |
|---|---:|---:|---:|
| Full source | 8/8 | 7/8 | 6/8 |
| All mapped, held-out identifiers | 2/8 | 8/8 | 1/8 |
| Mapped returns with native registry targets | 8/8 | 7/8 | 6/8 |
| Native returns with mapped registry targets | 2/8 | 8/8 | 1/8 |
| All mapped, calibrating on evaluation identifier strings with different assignments | 8/8 | 7/8 | 6/8 |
| All native | 8/8 | 7/8 | 6/8 |

The identifier familiarity control kept the six calibration snapshots' colors and permutations fixed, changing the function and mode strings only. The held-out snapshots still had different complete assignments and were used only for evaluation. The disjoint-name map transferred color tokens that recurred in its calibration data and failed at transferring the identifiers needed to link the two files. Each of the six test function identifiers is one token at the patch site for both Qwen3.5 models. Separate maps for registry and return slots did not restore the join with disjoint identifiers. An explicit two-pass procedure that fed the predicted name into the color question scored 2/8 for disjoint-name transfer and 7/8 for familiar-name transfer. The latter procedure passes the predicted identifier as text between its two calls.

No evaluation snapshot duplicated a calibration return-value table or registry table. The familiar-name map also answered both joins on one pair whose queried registry link had never occurred in the six calibration snapshots. The two snapshots bound `daily` to `pulse` and `shift`, respectively.

[Qwen3.5 diagnostics](results_codebase_transfer_qwen_diagnostic.json)

### Liquid AI replication

We evaluated the same matched snapshots and question strings on the August 2026 LFM2.5-2.6B checkpoint. We mapped states from either LFM2.5-1.2B-Instruct or Qwen3.5-0.8B into the same recipient. We used quantized MLX exports, the same one-position-per-field patch, and closed LFM2.5-2.6B's default reasoning block before scoring to match the answer-only setup. Greedy scoring allowed multiple subword tokens to form the answer. The full long prompt used 3,096 tokens at the median and the scaffold used 225.

| Receiving condition on LFM2.5-2.6B | Short direct | Short cross-file | Long direct | Long cross-file |
|---|---:|---:|---:|---:|
| Blank scaffold | 0/8 | 2/8 | 0/8 | 2/8 |
| Full source | 6/8 | 4/8 | 3/8 | 0/8 |
| Gold-retrieved excerpt | 8/8 | 7/8 | 8/8 | 7/8 |
| LFM2.5-1.2B mapped states | 6/8 | 2/8 | 6/8 | 2/8 |
| Qwen3.5-0.8B mapped states | 5/8 | 2/8 | 6/8 | 2/8 |
| Recipient's own indexed states | 7/8 | 2/8 | 7/8 | 2/8 |

On the short repo with full text, the Liquid recipient found the right function on 7/8 and the right color given the function on 8/8, but answered 4/8 joins end to end. Its own indexed states recovered the function on 4/8. Mapped states recovered it on 2/8 from Liquid and 1/8 from Qwen. Familiar identifiers restored both maps to the recipient-native 4/8 routing score. End-to-end accuracy remained at 2/8. Liquid checkpoints split some symbols into multiple subwords, and the original extraction rule transfers the last position of each value. This limits the conclusions that can be drawn about deeper composition from the Liquid experiment. [LFM2.5-2.6B model card](https://huggingface.co/LiquidAI/LFM2.5-2.6B) · [Per-case results](results_codebase_transfer_lfm.json) · [Diagnostic script](codebase_transfer_diagnostics.py)

### Single-token multiple choice

We repeated the eight short-repo Qwen3.5 cases with six options for each diagnostic question. The two option orders were reversals of each other and were shared between the two versions of a repo. Each letter A–F extended the exact prompt by one verified token. The letter with the highest next-token probability supplied the answer. Each denominator of 16 counts eight cases twice.

| Condition | Function choice | Color with function given | End-to-end choice |
|---|---:|---:|---:|
| Blank scaffold | 2/16 | 3/16 | 4/16 |
| Original mapped states | 1/16 | 14/16 | 3/16 |
| Shuffled map | 1/16 | 2/16 | 3/16 |
| Familiar-name map | 9/16 | 13/16 | 7/16 |
| Recipient's own states | 10/16 | 13/16 | 7/16 |
| Full short source | 9/16 | 13/16 | 7/16 |

On the original prompt, restricting the score to valid one-token spellings without adding a choice list yielded 1/8 for function lookup, 8/8 for color with the function given, and 1/8 end to end with the original map. The explicit choices preserved the ability to read the color. The route and join scores matched the shuffled map. [Per-order probabilities](results_codebase_multiple_choice.json)

### Calibrating on frequent Python tokens

We ranked 428,866 Qwen tokenizer tokens from 113 production-source Python files in pinned Flask, Requests, and pytest snapshots. Calibration paired three real-code occurrences per selected token across the same Qwen3.5 donor and recipient. We excluded the held-out function names and keys from the calibration snippets to measure generalization to unseen names. A separate condition used 48 frequent eligible identifiers in synthetic registry targets. The less-common identifier control used the same number of names, the same assignments, and the same prompt layout.

| Calibration | Function, original prompt constrained | Function, A–F | Join, original prompt constrained | Join, A–F |
|---|---:|---:|---:|---:|
| Original | 1/8 | 1/16 | 1/8 | 3/16 |
| Top 32 code tokens plus original anchors | 2/8 | 1/16 | 1/8 | 3/16 |
| Top 256 code tokens plus original anchors | 4/8 | 2/16 | 1/8 | 3/16 |
| Top 256 code tokens alone | 4/8 | 2/16 | 2/8 | 3/16 |
| 48 frequent identifiers in registry slots | 2/8 | 2/16 | 1/8 | 3/16 |
| 48 less-common identifiers in registry slots | 2/8 | 2/16 | 1/8 | 3/16 |
| Same repository identifiers with changed assignments | 7/8 | 9/16 | 6/8 | 7/16 |

The largest raw-token maps improved the original-prompt function ranking in this pilot. They improved the A–F function score by one across the two choice orders, and left the A–F end-to-end score at 3/16. All unseen-name maps scored 8/8 on the original constrained color question with the correct function supplied. [Corpus counts, revisions, and per-case scores](results_codebase_python_calibration.json)

### Name-list calibration and query-conditioned J-Comm pilot

We reused the eight short-repo Qwen3.5 cases and the two previous A–F orders. To isolate the value of knowing the names, the roster condition calibrates the registry map using only isolated function names in three simple text prefixes. Both models get the same list. The test mode keys and the function-to-mode assignments do not appear in these name prompts. Return-value slots retain the original generic map. The donor reads the source before any question in these indexed conditions.

In the query-conditioned conditions, the small donor sees the repo and the same multiple-choice question as the recipient. It reweights the probabilities of the six letters with one GEAR update and consumes the resulting soft embedding. H sends the weights so the receiving model can reconstruct an embedding at one dedicated position. J passes signed readouts of the donor state at block 21 on 24 shared token anchors, using two generic local Jacobian calibration prompts. The receiver reconstructs a residual update using the regularized dual dictionary and writes it at the message position. This is a one-step adaptation of the interface, with fixed candidate letters and an identically framed final-answer cue in all hint conditions. The published protocol uses a longer latent trajectory and a much larger anchor dictionary. The query-state Procrustes control maps the same donor residual and replaces one receiver state at the same site.

| Condition | Find function | Answer the cross-file question |
|---|---:|---:|
| Indexed original map | 1/16 | 3/16 |
| Indexed map calibrated on synthetic registries with familiar names | 9/16 | 7/16 |
| Indexed map calibrated on isolated function names only for the registry | 9/16 | 7/16 |
| Blank hint | 2/16 | 3/16 |
| Query-state Procrustes | 2/16 | 1/16 |
| Sender answer letter handed to the recipient | 12/16 | 6/16 |
| H alone | 12/16 | 6/16 |
| J alone | 2/16 | 3/16 |
| H plus J | 12/16 | 6/16 |
| H from the other repo version | 0/16 | 3/16 |
| Matched H plus J from the other repo version | 12/16 | 6/16 |

H and H+J selected the same answer on all 32 trials. Matched and opposite-version J paired with the same H also selected the same answer on all trials. The sender itself scored 12/16 and 6/16. The isolated-name calibration matched full familiar-name calibration on aggregate accuracy without exposing test links. The two indexed methods agreed on 31/32 of the exact outputs. [J-Comm, Sections 3–4](https://arxiv.org/html/2610.32871v1) · [Per-trial results](results_codebase_jcomm.json)

The roster experiment also placed each isolated name in three mock registry entries with unrelated placeholder keys. That map scored 9/16 on finding the function and 7/16 on the cross-file question, matching the bare-name map. A nearest-prototype probe on the donor identified the actual referenced name on 48/48 registry positions. Sending the resulting six-way continuous scores into receiver-native registry prototypes scored 9/16 and 6/16. Knowing which name the donor state encodes only partially translated into correctly using the binding downstream. [Registry-roster results](results_codebase_jcomm_roster.json)

### New registries after a name-only exchange

We generated four new function-name rosters, disjoint from both earlier training and test names. Each roster has two repo versions with the same return values and identical recipient prompts. Two linked registry entries swap between versions. Both models see the roster for calibration in isolated name prompts. The source code, mode-to-function assignments, and return values are absent from those prompts. The 0.8B donor supplies the mapped states. The 2B recipient uses the same scaffold in every patched condition. The common first-block Procrustes setup is an indexed adaptation of Platonic transfer. The usual value map stays fixed while the registry map changes.

| Condition | Function, original constrained | Full lookup, original constrained | Function, A–F | Full lookup, A–F |
|---|---:|---:|---:|---:|
| Ordinary map | 3/8 | 1/8 | 4/16 | 2/16 |
| Shared-name calibration | 5/8 | 5/8 | 8/16 | 5/16 |
| Same-size map from the wrong roster | 2/8 | 2/8 | 2/16 | 2/16 |
| Correct roster with shuffled alignment pairs | 2/8 | 2/8 | 3/16 | 2/16 |
| Correct roster with other version's registry states | 0/8 | 0/8 | 0/16 | 1/16 |
| Full source in text | 5/8 | 4/8 | 8/16 | 6/16 |
| Native states | 5/8 | 4/8 | 8/16 | 5/16 |

On one matched pair, the same question reversed its constrained answer from green to yellow when the `alpha` binding changed from `coil` to `bolt`. The original map chose blue for both versions. Exchanging only the registry states reversed the name-calibrated outputs to yellow and green. The alternate A–F template showed a smaller benefit. The donor-side nearest-prototype probe also scored 48/48 here. Each position is one registry entry, across eight repo snapshots with six entries apiece. The probe chooses among known names from the donor vector alone. [Per-case results](results_codebase_roster_handshake.json)

### Query and keyword calibration for retrieved prose

The prose pilot used four fictional exhibit records with two alternate retrieved passages per record. A passage contains an abandoned draft location and one current location. Only the current location changes between arms. The recipient gets the question and six room names. The donor also receives the retrieved passage. Both models have frozen weights. The donor message is its block-21 answer-position change from adding the passage. A Procrustes map fitted on six independent synthetic examples translates that change into an addition to the recipient's question-only state. The calibration examples use all six labels once in each map. We independently varied whether the calibration uses the exact test query and whether it uses the candidate room names. Each test case was run in both A–F orders with verified single-token letters.

The 2B recipient had 10/16 correct with the actual passage in text, and the 0.8B donor had 9/16. The question-only baseline, all four calibration conditions, the opposite-passage control, and the shuffled-map control each gave 4/16. All selected answers from the mapped conditions were identical to the question-only answers at the initial intervention strength. [Passages and per-case results](results_retrieved_text_calibration.json)

The recipient's own passage-conditioned delta at the same answer position also scored 4/16 at unit strength and changed none of the baseline answers. In an exploratory gain sweep, the generic map scored 7/16 at four times the initial strength, with 2/16 for the other passage, 2/16 for shuffled alignment, and 3/16 for the calibration mean alone at the same gain. The matched map scored 5/16 at eight times strength. Sharing the query and room-name list gave 4/16 at four times strength and 5/16 at eight times strength. These gain settings were inspected on the test cases. In a separate hint format, transmitting the sender's six probabilities as an embedding yielded 8/16 versus 0/16 with the donor's other passage and 2/16 with a blank hint. The hard answer-letter control yielded 9/16. [Gain and hint results](results_retrieved_text_diagnostic.json) · [Matched-gain controls](results_retrieved_text_strength_control.json)

### Full-text prompt audit

All six errors with the original multiple-choice prompt selected B. None selected the canceled location or the staff break room. Giving the recipient only the sentence stating the current location while retaining the same choices produced 16/16. With the original passage, removing the choices and supplying the response prefix `The current room is` also produced 16/16. Greedy decoding emitted ` Room` followed by the correct name on each row. Removing choices makes the two original choice-order variants identical, so the direct-answer score is 8/8 over distinct inputs. With the passage omitted, unrestricted direct answers scored 0/8. The activation-transfer runs above used letter choices. [Audit script](retrieved_full_text_check.py) · [Saved full-text audit predictions](results_retrieved_full_text_check.json)
