# Jacobian-space replication on a laptop

## What the paper found

Murphy and Brostow derive a steering direction for each output by backpropagating its readout through the frozen model to an earlier layer and averaging across inputs and source positions. These directions describe how perturbations affect outputs. A rotation fitted on shared words or class names can map a direction for a held-out concept between models. In language-to-language tests, the rotation recovered roughly 92% of ridge's agreement with the receiver's own steering effects. The paper also reports transfer into the visual patches of Qwen3-VL and the text conditioning of SDXL. The supervised ImageNet classifier experiment yielded positive transfer in both directions without pairing the language and vision inputs. Its average target-relative logit lift was +3.10 from language into vision and +3.11 from vision into language, versus +0.06 and −0.01 with shuffled maps. [Sections 3 and 5, especially Figure 7](https://arxiv.org/html/2611.33304v1)

## Locally replicated endpoint

We tested the Figure 7 endpoint using Pythia-160M and a supervised DeiT-Tiny ImageNet classifier. We used CPU FP32 and one model at a time. The two pinned checkpoints use about 382 MiB on disk. The vision and language evaluation workers peaked at 1.26 GiB process RSS. The paper pools 437 model pairs. Our estimates describe one pair.

1. Match ImageNet labels to single leading-space Pythia tokens using WordNet lemmas. Fit on 160 classes, hold out 24, keep stems disjoint, and exclude direct WordNet parents and children of held-out classes from fitting.
2. Estimate the J-lens using eight 128-token WikiText-103 passages and eight images from the mini-ImageNet validation mirror. For Pythia, backpropagate the effective output embedding through the pre-normalization final stream and sum over causal readout positions. For DeiT, backpropagate the normalized-class-token head logits into image patches. Average gradients over source positions and calibration inputs. We use block outputs 10 and 6 for Pythia's late and middle points, and block output 8 for DeiT, with block numbers starting at one.
3. Fit centered rectangular Procrustes maps, and compare against ridge selected on an inner split of fitting classes, one shuffled fit, a random direction, the recipient's own J-lens direction, and a static output-head rotation. Keep the test classes out of all map fits and regularization selection.
4. Add unit directions at the receiver's median residual scale. Modify all image patch positions or text positions starting at index 16. Measure target logit gain minus the mean logit gain over other candidates on 12 separate images or six separate passages. The vision score ranks against 1,000 classes and the language score ranks against the 184 shared candidate words. The block suffix used for steering was checked against the unmodified model on every evaluation input.

The images are independently sampled from a small public mirror and are resized by a square center crop. The vocabulary and ridge-calibration procedure are local. The paper used many more images, passages, classes, and checkpoints. [Pythia weights](https://huggingface.co/EleutherAI/pythia-160m) · [DeiT weights](https://huggingface.co/facebook/deit-tiny-patch16-224) · [Image source](https://huggingface.co/datasets/timm/mini-imagenet) · [Text source](https://huggingface.co/datasets/Salesforce/wikitext)

## Vision–language results

Mean relative logit lift in natural log units. The paper column is the published aggregate for the fitted rotation, for comparison.

| Direction | Paper rotation | Local rotation | Local ridge | Shuffled rotation | Static-head rotation | Own J-lens |
|---|---:|---:|---:|---:|---:|---:|
| Pythia → DeiT | +3.10 | **+2.53** | +3.03 | +0.16 | −1.71 | +10.08 |
| DeiT → Pythia | +3.11 | **+2.44** | +3.31 | +0.13 | +1.79 | +12.19 |

Matched minus shuffled was +2.38 for language into vision (crossed-bootstrap 95% interval +1.70 to +3.07) and +2.31 in reverse (+1.56 to +3.06). These intervals resample input contexts and held-out labels and describe the local test. Rotation retained 84% and 74% of local ridge lift, respectively. Average target rank moved from 494 to 110 in the vision classifier, with 25% top-five, and from 94 to 39 among the 184 language candidates. For a concrete held-out class, `lion` averaged rank 25 after the mapped intervention versus 525 after the shuffled map in vision.

The narrow bidirectional causal result reproduced. The full aggregate and the other model families remain untested. Descriptive J-space CKA is 0.257 and 0.230, versus −0.011 and −0.002 under permutation. Static heads have higher CKA in this one setup (0.313). The static rotation steers worse at the tested intermediate sites, particularly into vision, where it pushes the target score down. Geometry agreement and causal usefulness are distinct measurements. [Script](jspace_replication.py) · [Raw predictions, class split, and input provenance](results_jspace_replication.json)

## Native, within-modality, and cross-modal steering

Pythia-160M is a decoder-only language model, and DeiT-Tiny is a 5.7M-parameter ImageNet classifier. We added a different-family language donor (SmolLM2-135M) and a same-family vision donor (DeiT-Small). All fitted maps below use the same 150 calibration concepts and 23 held-out concepts. Each row keeps the receiver, candidate pool, evaluation inputs, steering site, and intervention strength fixed. [Pythia suite](https://github.com/EleutherAI/pythia) · [DeiT paper](https://arxiv.org/abs/2012.12877)

| Receiver | Own direction | Within-modality rotation | Cross-modal rotation | Within minus cross, crossed 95% interval |
|---|---:|---:|---:|---:|
| Pythia-160M | +12.08 | +7.15, SmolLM2 | +2.51, DeiT-Tiny | +4.65 [+3.84, +5.51] |
| DeiT-Tiny | +10.03 | +7.80, DeiT-Small | +2.53, Pythia | +5.26 [+4.63, +5.87] |

All values are natural-log target-relative gains. A +2.53 nat lift multiplies the geometric mean of target-versus-competitor odds by 12.6. In the matched vision comparison the mean target rank improved from 484 to 110 out of 1,000 under cross-modal steering and to about 1.2 within vision. Changing the donor also changes its training and architecture, so the gaps measure these pairs. [Within-modality script](jspace_within_modal.py) · [Within-modality results](results_jspace_within_modal.json)

The paper tests intervention specificity by changing the object named from selected Qwen3-VL image patches. At calibrated strengths, full-rank J-space rotation succeeds in 87.1% of tests and a rank-300 rotation succeeds in 74.1%, compared with 50.8% for GloVe. It also reports an SDXL object swap on 55% of evaluations for the rotation. Appendix N uses an activation rotation fitted on words to transfer persona steering between language models and recovers 57% of the receiver's own effect. In the ImageNet steering test, the target beat all its WordNet siblings in 47% of cases versus 29% chance, so part of the transfer favors related concepts. [Sections 5.3, 5.4 and Appendix N](https://arxiv.org/html/2611.33304v1)

## Grounded photo question answering

We took the first four validation images in each of six Tiny ImageNet classes and mapped the Jacobian direction of the visual donor's chosen class into Pythia. The donor selected its top class from all 1,000 ImageNet logits on each photo. It got 18/24 coarse labels right with DeiT-Tiny and 19/24 with DeiT-Small under the declared alias mapping. The rotation reused 158 class-name anchors after removing the task classes and declared aliases. No photo paired with a caption was used to fit these maps. The primary recipient prompt was identical for all photos. The explicit-label control instead prepended the same vision prediction in text. [Tiny ImageNet validation source](https://huggingface.co/datasets/zh-plus/tiny-imagenet)

| Pythia task | Vision donor | No patch | Rotation | Shuffled rotation | Predicted label in the prompt |
|---|---|---:|---:|---:|---:|
| Photo identification, six choices | DeiT-Tiny | 4/24 | 4/24 | 7/24 | 17/24 |
| Photo identification, six choices | DeiT-Small | 4/24 | 2/24 | 4/24 | 17/24 |
| Transportation discussion, first token among four modes | DeiT-Tiny | 4/16 | 5/16 | 5/16 | 4/16 |
| Transportation discussion, first token among four modes | DeiT-Small | 4/16 | 3/16 | 4/16 | 4/16 |

The photo question produced no correct immediate next token under the full vocabulary, even with the explicit label. Short free continuations sometimes included the label later. When DeiT-Tiny correctly identified a lion, the mapped patch generated “The name of the animal or the type of vehicle,” while the text-label control generated “The image is a picture of a lion.” In the train example, DeiT-Small correctly identified a bullet train, the unpatched discussion began with “bus,” and the patch began with “purchase” mode. Even the explicit label still yielded “bus” in that discussion prompt. The six-way choice and the sample free continuations measure distinct outcomes.

We followed up with a cloze prompt ending in “The main subject of the photograph is the.” This made the label-in-text control yield the exact next word on 16/24 cases. The local class-gradient patch yielded zero at all tested strengths, whether applied to the suffix span or just the final token. We also mapped the image-specific gradient of the top class's logit minus the strongest competing candidate's logit. This contrast yielded zero exact next words and at most 4/24 among six label choices, equal to the unpatched baseline. The four tested amplitudes were 0.25, 0.5, 1, and 2 times the reference residual magnitude.

## Text cue into an image classifier

Pythia read a short descriptive cue without the category name and selected one of two concept tokens. It selected the intended concept for five of six cues, preferring `bus` for the rail description. We placed the two corresponding photos side by side or overlaid them equally. Each image layout was scored against both textual cues. The recipient images and the pair of candidate classifier outputs stayed fixed when the cue changed.

| Vision decision on the 48 cue/layout cases | Intended class preferred | Mean intended-class margin |
|---|---:|---:|
| Unpatched | 24/48 | 0.00 |
| Context-conditioned Jacobian rotation | 24/48 | +0.57 |
| Shuffled contextual rotation | 21/48 | −0.07 |
| Rotation of calibrated word direction | 25/48 | +0.09 |
| Rotation of selected word minus competing word | 34/48 | +1.48 |
| Shuffled selected-minus-competing rotation | 17/48 | −0.62 |

The contrastive result is an exploratory two-class intervention. The two labels are supplied to the experimental procedure, and DeiT's global top class can still be unrelated. For example, with the lion/elephant blend, the lion cue moves the pairwise margin from −2.65 to +0.06 in favor of lion, while the strongest unrestricted class is “Kerry blue terrier.” The 48 cases share just six cues and 12 photo pairs.

## Printed words and vision model size

We rendered the six words in four fonts and subtracted the average DeiT patch state of a blank background. We scored the resulting change against six projected Pythia word directions. The fitted and shuffled maps each decoded 4/24, equal to six-way chance. Relative to anagrams, the fitted map gave the intended word a mean cosine difference of −0.0013. A nearest-centroid visual classifier trained on the same words in three fonts gave 15/24 with the fourth font held out. It can use visual shape. The zero-shot rotation shows no evidence that the shapes align with the corresponding text directions here. The same projection decoder also got only 4/24 on object photographs, which limits what the null can establish about the underlying visual features.

We also compared 5.7M DeiT-Tiny and 22M DeiT-Small as donors, using the same classes, the same calibration images and block index, the same Pythia receiver, and the same six held-out passages. At the last token, mean relative lift was +2.49 vs. +2.55 nats. The paired difference was +0.06 nats with a crossed-bootstrap interval of [−0.35, +0.42] over passages and classes. Both classifiers have the same 1,000-label vocabulary, so the test holds the number of matchable names fixed. The paper reports a positive language-to-language *alignment* slope in Appendix Q, around +0.052 late-layer debiased CKA per tenfold increase in geometric-mean parameter count, mainly below 1B. The photo pilot adds no clear cross-modal size advantage for these two checkpoints. [Paper Appendix Q](https://arxiv.org/html/2611.33304v1) · [Pilot script](jspace_grounded.py) · [Per-case results](results_jspace_grounded.json)

## Why the DeiT-to-Pythia answer did not win

We measured the correct token's full-vocabulary log-probability, its rank, and its margin over the strongest other token. On the original question, the suffix-span rotation gave a mean **+0.42 nats** in correct-token log-probability and helped 15/24 inputs. On the lion photo it gave +0.76 nats, taking the target from rank 3,252 to 2,164. The leading competitor was still +8.1 logits ahead. The same span intervention on the simpler cloze gave **−0.87 nats**. Prompt choice changes whether the absolute probability gains at all.

We repeated the intervention at the last input token and compared fitted ridge, damped covariance whitening, a projection onto the known answer-set logit sensitivities, and removal of the directions locally associated with the eight strongest non-answer tokens. The projection was fitted to the prompt's candidate vocabulary as a whole, with the same projector for all 24 photos. The oracle used the correct word separately for each photo.

| Method | Original prompt, six-way | Cloze, six-way | Cloze, full-vocabulary exact token |
|---|---:|---:|---:|
| Unpatched | 4/24 | 4/24 | 0/24 |
| Rotation at last token | 4/24 | 4/24 | 0/24 |
| Ridge at last token | 5/24 | 4/24 | 0/24 |
| Whitened rotation at last token | 3/24 | 4/24 | 0/24 |
| Project into possible-answer directions, retain projected norm | 9/24 | 4/24 | 0/24 |
| Remove top-eight distractor directions | 4/24 | 4/24 | 0/24 |
| DeiT prediction supplied as text | 17/24 | 17/24 | 16/24 |
| Recipient-native gradient, with the answer supplied to the intervention | 8/24 | 24/24 | 24/24 |

Native steering shows that the intervention site can drive the answer on the cloze. The external patch combines potential mismatch in the class gradient, the map learned on unrelated inputs, and the text context. The distractor controls give little evidence that suppressing a few unrelated outputs recovers the missing task signal. Removing eight directions is a local linear control. The full-vocabulary diagnostic that held noncandidate logits to their baseline profile also produced zero exact answers.

To test non-oracle steering, we separated candidate selection from amplification. We used the label DeiT actually predicted whenever it matched the six evaluation candidates, with an unpatched fallback otherwise. We also nominated a candidate from either the largest response to the mapped vector or its first-order response predicted from Pythia’s gradients. The analogous shuffled maps are controls. Each nominated candidate selects its own gradient of log-probability, computed once from the unchanged recipient prompt. The gold answer is used for scoring only.

| Candidate source | Correct nominations on the cloze | Exact next word after native steering |
|---|---:|---:|
| Answer key | 24/24 | 24/24 |
| DeiT’s predicted label | 18/24 | 18/24 |
| Largest candidate gain from mapped vector | 4/24 | 4/24 |
| Largest first-order gain from mapped vector | 4/24 | 4/24 |
| Shuffled map, measured / first-order gain | 3/24 / 4/24 | 3/24 / 4/24 |

Passing DeiT’s predicted label as text gave 16/24 exact next words on the same cloze. The native gradient amplified the actual classifier output, including misclassifications. It yielded only 3/24 on the original question format. Sweeping 0.25, 0.5, 1, 2, 4, and 8 times the reference scale at either the last token or the original suffix span yielded zero exact words from the mapped vector on either prompt. On the cloze, the strongest span patch reduced mean correct-token log-probability by 9.94 nats. These tests separate the ability to make the recipient say a chosen word from the ability to identify that word from the donor activation.

We also fit directly to Pythia's native gradients for 158 calibration tokens on the actual cloze prompt. The six photo answers were held out from fitting. Rotation, ridge, and damped whitening still produced zero exact answers from the mapped state. Task-calibrated rotation nominated the correct word on 4/24, which the native gradient then emitted on all four. This prompt-specific mapping failed to improve candidate selection. [Task-calibrated results](results_jspace_task_calibrated.json)

Murphy and Brostow report that whitening helps Procrustes approach ridge for language-to-language side-effect alignment. Contrastive Activation Addition estimates a difference from matched positive and negative examples. LEACE erases information predictive of a specified feature with a closed-form linear projection. Conceptors use a soft subspace for multidimensional semantic steering. The tests above implement covariance regularization and local logit-Jacobian projection. [J-space paper, Appendix E](https://arxiv.org/html/2611.33304v1) · [Contrastive Activation Addition](https://aclanthology.org/2024.acl-long.828/) · [LEACE](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d066d21c619d0a78c5b557fa3291a8f4-Abstract-Conference.html) · [Conceptors](https://arxiv.org/abs/2605.04980) · [Per-case results](results_jspace_mapping_diagnostic.json)

## Qwen3-VL, printed words, and size

We ran Qwen3-VL-2B-Instruct and 4B-Instruct with 4-bit MLX language weights and their original BF16 vision weights. For each photo or rendered word, we subtracted the model's answer-position state for a blank image from its answer-position state for the real image. Then we added that difference at the same decoder depth and answer position of a fresh run using the question alone. The recipient used its own decoder blocks to produce the answer. This experiment transfers activation differences. Murphy and Brostow's Qwen experiment instead learns J-space directions at a visual patch layer. [Qwen3-VL-2B](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) · [Qwen3-VL-4B](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) · [Paper Appendix H](https://arxiv.org/html/2611.33304v1)

The following counts use a single-token scoring rule over 12 word candidates or six photo labels. Direct OCR also completed both spellings of the split-token word through free generation. Within-model transfer and cosine matching use the deepest tested site, after 24/28 or 32/36 blocks. Cross-model transfer into Qwen3-0.6B uses the matched deepest site and an image-to-text Procrustes map fitted on 32 other printed words. Test words came in near-spelling pairs and used two fonts absent from the image anchor set.

| Measurement | 2B | 4B |
|---|---:|---:|
| Direct OCR, correct printed word in generation | 24/24 | 24/24 |
| Image state matched to typed-word state by cosine, with no fitted map | 24/24 | 24/24 |
| Printed word from one activation after removing the image | 22/24 | 22/24 |
| Same printed-word intervention, correct unrestricted next token | 16/24 | 20/24 |
| Photo from one activation after removing the image | 22/24 | 21/24 |
| Photo to separate text model, fitted rotation | 6/24 | 8/24 |
| Photo to separate text model, shuffled rotation | 5/24 | 4/24 |
| Printed word to separate text model, fitted rotation | 4/24 | 4/24 |

The no-image photo baseline was 4/24 among six labels, and the text-only printed-word baseline was 2/24 among 12 labels. None of the cross-model image activation patches generated the exact single-token answer as its unrestricted first token. The image-anchor maps are fitted on printed words, so the cross-model photo test also changes input domain. The larger model's results vary by endpoint and layer. In a separate 20-item test, the 2B model mapped a printed word to its everyday category with the image present on 14/20 and after the image-conditioned activation handoff on 10/20 with unrestricted first-token scoring. Patching its similar-spelling counterpart's activation produced 0/20. The typed-word control also reached 10/20 on the same prompt.

On the transportation prompt for the same held-out train photo, unpatched 4B discussed a car. With the photo it began “The Shinkansen, Japan’s high-speed bullet train,” and with only the 75%-depth activation difference it began “The train is a popular and efficient way for people to travel.” The same intervention in 2B still yielded a car. This is one example. [Pilot script](jspace_qwen_vl.py) · [Exact prompts and per-case results](results_jspace_qwen_vl.json)

## Does Qwen-VL help as a relay?

We kept the external DeiT-Tiny donor, the 24 photos, and the Qwen3-0.6B text recipient fixed. We calibrated on the same 64 category names in both paths, excluding evaluation classes and declared aliases. Direct transfer mapped the DeiT image-conditioned class gradient to an answer-position delta in the text recipient. For the relay, we first mapped into a text-only run of Qwen3-VL-2B after block 21, ran its next three frozen decoder blocks, took the change at block 24, and mapped that change into the text recipient. The bridge received no image or class string from DeiT. The explicit text controls sent the actual generated donor output in the recipient's prompt.

| Route to Qwen3-0.6B, concise label prompt | Correct among six | Exact unrestricted next token |
|---|---:|---:|
| No image or transferred information | 4/24 | 0/24 |
| DeiT → text model via one fitted rotation | 4/24 | 0/24 |
| DeiT → Qwen-VL → text model via two fitted rotations | 4/24 | 0/24 |
| Qwen-VL sees the photo → text model via activation map | 4/24 | 0/24 |
| DeiT label re-encoded as a recipient-native state | 7/24 | 3/24 |
| DeiT label in recipient prompt | 16/24 | 16/24 |
| Qwen-VL sees the photo → sends generated label as text | 18/24 | 13/24 |

The alternate prompt with explicit abstention reproduced the activation-map tie and yielded 19/24 and 21/24 among six for the explicit DeiT and Qwen-VL text handoffs. The first bridge stage reached 5/24 with rotation and 6/24 with ridge among six, compared with 22/24 when Qwen-VL saw the actual images. This locates a bottleneck before the final handoff. The text interface even carried the correct train label downstream on a case where DeiT had predicted “passenger car.”

Plug-and-Play VQA uses question-guided captions as the interface to a frozen language model. LiMBeR learns a linear map from vision features to visual prompt tokens of a frozen LM using the language-model training objective. BLIP-2 learns a query transformer that selects visual features before handing a compact token sequence to the LM. ImageBind aligns modalities to images with paired data as a pivot for cross-modal retrieval. These published designs use task or alignment supervision at an interface. Our 64-name bridge and 32-name cross-model maps test a much lighter intervention on frozen models. [Plug-and-Play VQA](https://aclanthology.org/2022.findings-emnlp.67/) · [LiMBeR](https://arxiv.org/abs/2209.15162) · [BLIP-2](https://proceedings.mlr.press/v202/li23q.html) · [ImageBind](https://openaccess.thecvf.com/content/CVPR2023/html/Girdhar_ImageBind_One_Embedding_Space_To_Bind_Them_All_CVPR_2023_paper.html) · [Relay results](results_jspace_relay.json)

The memory guard stopped the first 4B attempt. The completed run cached its own visual embeddings and DeepStack features in one process and applied its own decoder in another. This run used the same checkpoint and representation precision, with 2.79 GiB peak worker RSS and 36% minimum measured free memory during the decoder stage.

### What scaling results in the literature measure

Huh et al. reported that stronger vision and language models produced more similar neighborhood structure on paired image and caption data. Koepke et al. revisited this metric at larger data scale and reported that it primarily captured coarse semantic structure and that gains saturated for recent language models. Neither result measures whether an independently trained recipient can turn an input-specific donor activation into a correct generated answer. [Huh et al.](https://proceedings.mlr.press/v235/huh24a.html) · [Koepke et al.](https://arxiv.org/abs/2604.18572)

Murphy and Brostow's Appendix H reports 84%, 77%, and 77% target naming for J-space ridge maps at Qwen3-VL 2B, 4B, and 8B, respectively, in a text-to-vision-patch steering intervention toward a specified target category. The advantage over their static baselines persists at each scale. In the same section their patch intervention matched the counterfactual category's visual attribute answers on 74% of the 95 cases whose answers differed between categories, versus 17–21% when the category was instead written in the prompt. That shows where a latent intervention can beat a textual category hint. Our grounded transfer test starts with an independent vision model observing a photo and asks whether its state provides the correct answer to a recipient that lacks the photo. [Murphy and Brostow, Appendix H](https://arxiv.org/html/2611.33304v1#A8)

### Crossed donor and recipient sizes

We independently scaled the external DeiT donor and Qwen-VL decoder recipient. Each mapping fit on the same 64 held-out-from-evaluation class names and used the same 24 evaluation photos. Qwen-VL saw the question only when patched. The source layer and recipient depth fraction stayed fixed. DeiT-Small uses recalibrated vectors at the same block index.

| External donor → recipient | Rotation, six choices | Ridge, six choices | Shuffled, six choices | Recipient sees image, six choices |
|---|---:|---:|---:|---:|
| DeiT-Tiny → Qwen-VL-2B | 5/24 | 6/24 | 4/24 | 22/24 |
| DeiT-Small → Qwen-VL-2B | 4/24 | 4/24 | 4/24 | 22/24 |
| DeiT-Tiny → Qwen-VL-4B | 4/24 | 4/24 | 4/24 | 23/24 |
| DeiT-Small → Qwen-VL-4B | 4/24 | 4/24 | 4/24 | 23/24 |

Every activation map yielded zero exact next tokens across the full vocabulary. For 4B, the correct-token log-probability rose by about 8 nats on average, and the shuffled maps rose by about 7 nats; both had chance-level accuracy among the six. This is consistent with moving away from the unpatched response without reliably selecting the right candidate. The memory guard stopped the first joint-path attempt. After reusing cached native visual responses and lowering the MLX cache, the 4B stages completed without relaxing the guard. [Per-case crossed-size results](results_jspace_vision_to_vl_scale.json)

### Local visual-patch pilot

We compared the two injection sites using the same Qwen3-VL-2B, the same two named classes, and images that show two copies of the original object side by side. The target class and class to remove are both supplied to the intervention. A visual intervention adds the target-minus-original direction at the final vision block, before Qwen's merger, only on the columns corresponding to the left half. The right half's final block and the intermediate DeepStack visual features remain untouched by this operation. The answer-position intervention applies the same direction for both side queries at the 75%-depth decoder state; it has no spatial mask. Both use a fraction of the local state norm, swept over 0.08, 0.25, and 0.65. Native directions differentiate the recipient's next-token logit on one off-task calibration composite. Mapped directions use Pythia's calibrated J-lens and a rotation fitted on 24 other words. The paper uses 1,446 words, more calibration images, and separate strength calibration.

| Intervention | Strength | Left prefers target | Left exact target token | Left prefers target and right prefers original |
|---|---:|---:|---:|---:|
| Unpatched | — | 0/12 | 0/12 | 0/12 |
| Native visual patch | 0.08 | 10/12 | 6/12 | 7/12 |
| Native answer-position patch | 0.08 | 3/12 | 0/12 | 0/12 |
| Native answer-position patch | 0.25 | 7/12 | 2/12 | 2/12 |
| Native answer-position patch | 0.65 | 9/12 | 6/12 | 0/12 |
| Pythia rotation into visual patches | 0.08 | 1/12 | 0/12 | 0/12 |
| Shuffled rotation into visual patches | 0.08 | 0/12 | 0/12 | 0/12 |

On one train photo, the native patch changed the left answer from train to bus while the right answer stayed train. At the strongest answer-position setting, both answers became bus. Native visual patching had the highest localized switch count in this exploratory sweep. The Pythia map yielded zero localized switches at every tested strength, so this pilot reproduced the native spatial effect only. [Exact prompts and per-case results](results_jspace_visual_patch_pilot.json)

## Exploratory speech–text extension

The paper's reported video experiments compare action classifiers on Kinetics-400 and Something-Something v2. For audio we added a speech keyword task with a frozen Audio Spectrogram Transformer (AST) and the same Pythia model. The supervised audio classifier produces keyword logits. This experiment tests transfer between a spoken keyword and the corresponding written token. It does not require a jointly trained audio–text embedding. [Video experiments](https://arxiv.org/html/2611.33304v1#Sx2) · [AST checkpoint](https://huggingface.co/MIT/ast-finetuned-speech-commands-v2) · [Speech Commands v2](https://huggingface.co/datasets/google/speech_commands)

We fit on 25 single-token keywords and held out eight. AST calibration used six clips and evaluation used ten other clips from distinct speakers. AST's ordinary keyword predictions got nine of the ten evaluation clips right. Text calibration and evaluation reused the disjoint WikiText passages from the vision experiment. The audio intervention replaces no input and adds a direction to spectrogram patch states. The estimand is relative logit lift over competing output labels.

| Direction | Rotation | Ridge | Shuffled rotation | Own direction | Rotation minus shuffled, crossed 95% interval |
|---|---:|---:|---:|---:|---:|
| Text → speech | +0.15 | +0.07 | −0.27 | +11.81 | +0.42 [−0.42, +1.28] |
| Speech → text | +1.06 | +1.28 | −0.71 | +11.58 | +1.77 [−0.36, +3.81] |

Speech-to-text showed a positive trend and the reverse effect was small. Both intervals include zero. This is inconclusive and does not establish a general audio result. [Speech pilot script](jspace_audio.py) · [Per-input results](results_jspace_audio.json)

## Text, vision, and environmental audio

To compare all three pairs on a consistent vocabulary, we kept Pythia-160M and DeiT-Tiny and switched from the speech classifier to AST's general AudioSet checkpoint. We matched 18 labels across all three output vocabularies, including sounds associated with objects such as a violin and an ambulance. The match is based on the names and category meanings. Some pairs use an AudioSet event associated with the ImageNet object. We fit maps on 12 concepts and held out ambulance, cricket, goose, printer, radio, and violin. AST used four ESC-50 clips from fold 1 for calibration and six clips from fold 5 for evaluation. For the laptop run, the five-second audio clips use 512 spectrogram frames, and AST's learned positional grid is cropped correspondingly. The audio model was trained using an ImageNet initialization, which limits claims about fully separate visual and audio training. [AudioSet model](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) · [AST AudioSet training recipe](https://github.com/YuanGongND/ast/blob/master/egs/audioset/run.sh) · [ESC-50](https://github.com/karolpiczak/ESC-50)

| Direction | Rotation lift | Ridge lift | Shuffled lift | Rotation minus shuffled, crossed 95% interval |
|---|---:|---:|---:|---:|
| Text → vision | +0.86 | +1.00 | −0.38 | +1.24 [+0.51, +1.96] |
| Vision → text | +3.16 | +3.09 | +0.16 | +3.00 [+0.43, +5.66] |
| Text → audio | +1.35 | +1.28 | +0.66 | +0.69 [−1.19, +2.35] |
| Audio → text | +2.84 | +2.92 | −0.75 | +3.58 [+0.82, +6.89] |
| Vision → audio | +2.23 | +1.86 | +0.29 | +1.94 [−0.61, +5.29] |
| Audio → vision | +1.39 | +1.51 | +0.08 | +1.31 [+0.30, +2.34] |

All six contrasts favor matched over shuffled rotation. The descriptive, unadjusted intervals exclude zero in four directions. In this sample, **audio as a donor** transfers to both text and vision. Evidence for **audio as a recipient** remains inconclusive. The language result uses the 18 shared words as its candidate pool, while the vision and audio results use their full classifier vocabularies. These small-sample comparisons do not establish a common three-model coordinate system. ImageBind and CLAP provide relevant comparisons for future work because they explicitly train modality alignment. [ImageBind](https://arxiv.org/abs/2305.05665) · [CLAP](https://arxiv.org/abs/2206.04769) · [Triangle script](jspace_triangle.py) · [All six directions and controls](results_jspace_triangle.json)

Peak sampled worker RSS was 1.26 GiB across the guarded evaluation stages. Checkpoints, sampled data, and dependencies for the replication and both audio pilots occupy about 1.4 GiB under `work/jspace`.

## Run order

These commands use the workspace's PyTorch/Transformers environment, with Pillow, PyArrow, NLTK (WordNet), and SoundFile added under `work/jspace/deps`. The checkpoints, source rows, data hashes, and model layers are identified in the results files. Keep one model worker active at a time.

```sh
export PYTHONPATH=outputs:work/jspace/deps
for stage in lm_lens vit_lens eval_vit eval_lm summarize; do
  work/venv/bin/python outputs/jspace_replication.py --stage "$stage" || break
done
for stage in inputs language_lenses audio_lens eval_audio eval_lm summarize; do
  work/venv/bin/python outputs/jspace_audio.py --stage "$stage" || break
done
for stage in prepare lens_text lens_vision lens_audio eval_text eval_vision eval_audio summarize; do
  work/venv/bin/python outputs/jspace_triangle.py --stage "$stage" || break
done
for stage in lm_lens vit_lens eval_lm eval_vit summarize; do
  work/venv/bin/python outputs/jspace_within_modal.py --stage "$stage" || break
done
for stage in size_lens tiny small text reverse cloze summarize; do
  work/venv/bin/python outputs/jspace_grounded.py --stage "$stage" || break
done
```

The grounded stages additionally use the Tiny ImageNet validation Parquet file at `work/jspace/grounded/tiny_valid.parquet`, its feature names from `work/jspace/tiny_rows.json`, and the DeiT-Small checkpoint at `work/jspace/within/deit-small`. The printed-word stage uses the Arial, Times New Roman, and Courier New fonts from the macOS Supplemental fonts directory. Model processes for the grounded pilot ran one at a time and peaked at 1.33 GiB RSS.

The Qwen pilot uses MLX 0.32.5, MLX-LM 0.32.2, and MLX-VLM 0.8.2 with the pinned revisions recorded in its result file. The three checkpoints are stored under `work/jspace/qwen_vl/{2b,4b,text}`. Run the model stages sequentially.

```sh
export PYTHONPATH=outputs:work/jspace/qwen_vl/deps:work/mlx_full:work/jspace/deps
work/venv/bin/python outputs/jspace_mapping_diagnostic.py --stage diagnose
for stage in 2b 4b_features 4b text meaning summarize; do
  work/venv/bin/python outputs/jspace_qwen_vl.py --stage "$stage" || break
done
for stage in bridge receive; do
  work/venv/bin/python outputs/jspace_relay.py --stage "$stage" || break
done
```
