# Did it get the idiom?

**White Circle Halo · ft-hf · German → English · Qwen3-4B-Instruct-2507**  
Team lead: @IuliiaZaitova

**Can a translator make fewer literal mistakes and still get worse?** On German idioms, supervised fine-tuning did exactly that. Literal errors fell from 22.63% to 10.24%, yet meaning accuracy fell from 65.13% to 62.01%. Other meaning errors more than doubled. Some of them sounded perfectly natural in English.

We trained Qwen3 4B with Halo to compare alternative translations of the same sentence. Adding a meaning judge to rule-based reinforcement learning improved accuracy by **11.47 percentage points over rules alone** in the hosted study. In a separate H100 rerun of the public checkpoints, accuracy rose from **65.95% to 74.40%** over the base model. The evaluation covers 651 sentences from 140 idiom groups held out of post-training.

[Explore the translations](https://huggingface.co/spaces/izaitova/halo-idiom-rl) · [Try the model](https://huggingface.co/izaitova/Qwen3-4B-Instruct-2507-idiom-grpo) · [Reproduce the scores](#reproduction-and-sources)

![Hosted evaluation showing the error mix for each training condition and the fate of literal base outputs](evidence/error-paths.svg)

## Final GPU rerun

The public checkpoints reproduced the improvement on one H100. Local Gemma 4 31B scored all 3,906 outputs. Across the same 651 sentences and three generation seeds, GRPO preserved the meaning **165 more times** than base. Each sentence appears in three draws.

| Correct translations | Seed 0 | Seed 1 | Seed 2 | Accuracy | Literal errors |
|---|---:|---:|---:|---:|---:|
| Base | 429 | 428 | 431 | 65.95% | 434 / 1,953 |
| Full GRPO | 484 | 487 | 482 | 74.40% | 123 / 1,953 |

The final manifest uses the local evaluation (+8.449 points). The [seed summaries](evidence/gpu-verification.json) include timing and counts. The earlier hosted study provides the comparisons across training conditions and the confidence intervals. Those intervals apply only to that earlier run.

## Three ways meaning can go wrong

These are archived outputs from generation seed 0. The examples illustrate different errors. The full evaluation below measures how often they occur.

| Source | Base | Full GRPO | What changed |
|---|---|---|---|
| *Tom ließ die Katze aus dem Sack.* | “Tom took the cat out of the bag.” | “Tom let the cat out of the bag.” | One verb separates a physical action from revealing a secret. |
| *Es war nicht der Rede wert.* | “It was worth nothing.” | “It wasn't worth mentioning.” | The speaker downplays an event. The base model instead calls it worthless. |
| *… jeder mit jemandem ein Hühnchen zu rupfen hat …* | “… everyone has a grudge against someone else …” | “… everyone has something to hide from someone …” | A regression. A grievance becomes a secret. All three judges rejected the fluent GRPO answer. |

The third example matters for deployment. If a translation already sounds natural, the reader may have little reason to question it. A useful evaluation needs to count these quiet changes of meaning alongside conspicuous literal errors.

## Why train on meaning?

*Obwohl der große Hund bedrohlich aussieht, kann er kein Wässerchen trüben.* The dog looks threatening, but he wouldn’t hurt a fly. Three translations of the ending show why a fluent sentence can be hard to grade.

| Model | Ending from sampling seed 0 | Gemma’s judgment |
|---|---|---|
| Base | “he can't tarnish a drop of water” | Literal |
| Supervised and rule-only GRPO | “he can't stir up a hornet's nest” | Other error |
| Full GRPO | “he can't really harm you” | Meaning kept |

The first answer follows the German image. The second supplies a perfectly good English idiom about provoking trouble. The third gives up the imagery and tells us what we need to know about the dog. GPT-OSS accepted the middle answer, while Gemma and DeepSeek rejected it. Even the judges disagreed on where a loose paraphrase ends and a change of meaning begins.

This synthetic example comes from the held-out set (14adcac6447b). It illustrates two questions. Does training reduce literal translations? When it does, how often does the replacement preserve the intended meaning?

## What happened to individual translations?

We paired outputs by German sentence and sampling seed in the original hosted study. Of **442 literal base outputs**, supervised fine-tuning (SFT) produced 149 correct translations, 131 literal translations and 162 other errors. Full GRPO got 204 of those same cases right. These comparisons describe sampled outputs. A different seed can yield a different answer for the same sentence.

The largest change between the two GRPO variants occurred outside the literal category. Among cases where the rule-only model made another kind of error, full GRPO got **216** right. The reverse happened **45** times. That net gain of 171 accounts for roughly three quarters of the 224 additional correct outputs. The remaining 53 came from the balance of literal errors corrected and introduced. A count of literal words alone would miss most of the improvement.

## Why this training design?

![Supervised tuning, rollout sampling, parallel rule and judge scoring, and policy updates](evidence/training.svg)

**Start with a small translator and a strong prompt.** A 4B model fits a practical question for translation tools. Can a model small enough to run locally handle a phrase whose meaning depends on context? Even the base prompt explicitly asks for idiomatic English. This gives the untuned model the same task instructions and makes prompting alone a meaningful baseline.

**Give both reinforcement learning runs the same starting point.** SFT demonstrates the output format and shows how a German idiom can map to natural English. A single reference also leaves out many valid translations. Starting both GRPO variants from the same merged SFT checkpoint lets us compare rewards while holding that exposure fixed. LoRA limits the number of trainable weights. Its rank and the eight samples per prompt are implementation choices. We did not search for an optimal rank or group size.

**Compare alternatives for one sentence.** Group Relative Policy Optimization (GRPO) samples several answers to the same prompt and uses differences in their rewards to update the policy. That gives the model a learning signal when one candidate echoes the German wording and another conveys the meaning, without training a separate value network. Comparing candidates for the same source also keeps the sentence’s difficulty fixed.

**Give the rules and the judge different jobs.** A format check can catch copied German or an answer padded with commentary. Character overlap rewards preserving the surrounding sentence, but a short phrase can reverse the meaning while most characters still match. Conversely, “wouldn’t hurt a fly” and “can’t really harm you” share little wording. The judge can credit either reading. We weighted idiom meaning most heavily and retained fidelity and fluency criteria to discourage an isolated gloss that drops the rest of the sentence.

**Test the reward separately from the training budget.** Rule-only GRPO uses the same training schedule without the semantic term. This comparison tests what the judge adds to the rules. A judge-only run would be needed to measure what the rules add to the judge. We also evaluate with different model families because a policy could learn preferences peculiar to its training judge.

**Hold out expressions, then resample whole groups.** A new sentence can still contain an idiom the model practiced many times. Keeping related forms together reduces that shortcut. The same dependence matters for uncertainty estimates. Five examples of one expression provide less independent evidence about generalization than five different expressions. The paired bootstrap therefore keeps each group together, including all its contexts and generation seeds.

## Error breakdown across training conditions

| Model | Meaning kept | Literal | Other error |
|---|---:|---:|---:|
| Base, idiom-aware prompt | 65.13% | 22.63% | 12.24% |
| SFT | 62.01% | 10.24% | 27.75% |
| SFT + GRPO with rules | 62.21% | 8.91% | 28.88% |
| SFT + GRPO with rules and a judge | **73.68%** | **6.61%** | 19.71% |

Gemma 4 31B scored 651 sentences × 3 draws per model. The fixed checkpoint is the original run grpo1, training seed 13. The gain over base was **8.55 percentage points** (95% paired interval +4.58 to +12.50), or +11.47 over rule-only GRPO (+9.38 to +13.61). Across sentences, 153 improved, 90 regressed and 408 tied on the fraction of correct draws. The model still made more nonliteral mistakes than the base model. A translator reviewing suggestions should check plausible paraphrases carefully.

## What changed during training

Every model receives the same instruction to translate idioms by meaning. Halo 1.3.0 trains rank-32 LoRA adapters (alpha 64) in two stages. First, two epochs of packed supervised learning at 0.0001 on a file of 1,302 examples. Then merge the adapter and run 200 steps of asynchronous GRPO at 0.000005 with eight completions per prompt on a separate file of 1,039 examples. Halo reserves 5% and 2% internally for SFT and GRPO evaluation respectively.

The single-turn environment checks formatting, language, copying and length, scores character overlap and penalizes literal keywords. A second equally weighted term uses DeepSeek V4.1 Flash with reference access to score idiom meaning, sentence fidelity and fluency with weights 2, 1 and 0.5. Removing this term leaves the rule-only arm. The experiment isolates the contribution of the judge given the rules. A judge-only arm was not evaluated.

## What the training curves show

![Training rewards in the full and rule-only runs across seeds 13, 14 and 15](evidence/rewards.svg)

Across the three seeds, full GRPO’s average reward rose from **1.324** in the first 20 steps to **1.476** in the last 20. The judge component rose from 0.702 to 0.818. Rule-only reward also rose, from 0.621 to 0.657, while its held-out accuracy stayed close to SFT. A rising reward curve alone would have given a misleading picture of translation quality.

The six runs contribute 1,200 logged steps. Each line shows a trailing ten-step mean. Compare trends within each panel because the full reward adds a second term. [Per-step values](evidence/rewards.csv) · [Figure generator](scripts/figures.py)

## How far does it generalize?

We held out 142 idiom forms in 140 variant groups from supervised and RL training. “Unseen” refers to these project splits. Pretraining exposure is unknown. A correct answer can use either an English idiom or a plain paraphrase. The metric measures idiom meaning and can miss errors elsewhere in a sentence.

| Check on held-out idioms | Base | Full GRPO | Gain in points |
|---|---:|---:|---:|
| Gemma, 117 Tatoeba and Wiktionary sentences | 66.10% | 75.21% | +9.12 [0.58, 18.16] |
| Gemma, 534 synthetic sentences | 64.92% | 73.35% | +8.43 [4.57, 12.33] |
| GPT-OSS 120B, 648 complete sentences | 62.50% | 72.84% | +10.34 [6.14, 14.53] |
| DeepSeek, training judge family, 651 | 60.22% | 69.43% | +9.22 [5.65, 12.67] |

Gemma and GPT-OSS did not supply the reward. All judges evaluated the same outputs. Complete cases require labels for all models and draws within a judge. The natural subset identifies the source of the sentences. Automated judges scored these translations. 

Gemma accuracy was 73.68%, 72.50% and 73.12% for GRPO seeds 13–15 sharing one SFT initialization. The mean gain over base was 7.97 points. Intervals use 10,000 paired resamples of whole variant groups, averaging over sentences and keeping checkpoints fixed. They do not measure variation from retraining. Equal group weighting gives +8.86 points for seed 13.

No normalized German sentence or annotated variant group overlapped between training and the unseen test. Similar templates do occur. As an exploratory check, we ranked each German source by its maximum character four-gram Jaccard similarity to training. Excluding the closest 33, 66 or 131 sentences left gains of 7.82, 7.12 and 6.15 points. This check cannot exclude semantic overlap. The original test remains unchanged. Genuinely literal uses of these expressions remain untested.

## Blind review of 50 paired translations

One project member reviewed 100 outputs without model names, reference translations or automated verdicts. For each German sentence, the reviewer saw the target idiom and both translations in randomized order. Each output received its own rating. Correct includes idiomatic equivalents and accurate paraphrases. Literal means a word-for-word translation lost the meaning. Wrong covers other meaning errors. No pair was excluded as unsure.

| Model | Correct | Literal | Other error |
|---|---:|---:|---:|
| Base | 32 | 10 | 8 |
| Full GRPO | 35 | 5 | 10 |

Both translations were correct for 28 sentences and both missed for 11. GRPO alone was correct for 7, base alone for 4. The estimated gain was **6 percentage points** (64% to 70%). Resampling the 46 variant groups 10,000 times gave a 95% interval of **−6.25 to +19.15 points**. An auxiliary exact two-sided McNemar test treating sentence pairs as independent gives p = 0.549. This small, single-reviewer check is inconclusive about the overall gain. Counts suggest fewer literal errors alongside more other errors.

### Agreement on the same 100 outputs

| Automated judge | Correct vs incorrect | Cohen’s κ | Three labels | Cohen’s κ |
|---|---:|---:|---:|---:|
| Gemma 4 31B | 76% | 0.44 | 74% | 0.45 |
| GPT-OSS 120B | 71% | 0.33 | 69% | 0.36 |
| DeepSeek V4.1 Flash | 77% | 0.46 | 76% | 0.49 |

Gemma accepted 14 outputs the reviewer rejected and rejected 10 the reviewer accepted. These discrepancies limit the interpretation of automatic scores. The earlier AI-labeled calibration file contributes no ratings here.

We randomly sampled 50 unseen sentences without replacement, drew one shared generation seed per pair and retained identical outputs. The reviewer knew the study objective. Sampling details and aggregate confusion counts are in evidence/HUMAN.md and evidence/human.json.

## Does specialization affect other skills?

On a separate [125-prompt diagnostic](retention.py), the base model passed **74/125 (59.2%)** and GRPO passed **78/125 (62.4%)**. GRPO passed eight prompts that the base model missed and missed four that the base model passed. All four losses occurred in instruction following.

| Category | Base | Full GRPO | Gains | Losses |
|---|---:|---:|---:|---:|
| Instruction following | 10/25 | 8/25 | 2 | 4 |
| General knowledge | 25/25 | 25/25 | 0 | 0 |
| Arithmetic | 0/25 | 5/25 | 5 | 0 |
| Reasoning | 14/25 | 15/25 | 1 | 0 |
| Tool selection and arguments | 25/25 | 25/25 | 0 | 0 |
| **Total** | **74/125** | **78/125** | **8** | **4** |

**What changed on individual prompts?** Twice GRPO chose the wrong words. Twice it sorted the words correctly but inserted spaces after commas despite an explicit instruction to omit them. Both instruction gains came from extracting initials. Outside arithmetic, the base model passed 74/100 and GRPO passed 73/100.

**Does the arithmetic score measure calculation or formatting?** The prompts ask for a bare integer. For example, an answer ending in `Output: 192` fails even when the key is `192`. We checked all 25 keys and examined the [final numbers and formatting](evidence/math-audit.json) after seeing the strict results.

| Arithmetic check | Base | Full GRPO |
|---|---:|---:|
| Bare integer, right or wrong | 0/25 | 8/25 |
| Correct final number, allowing extra text | 25/25 | 22/25 |
| Correct bare integer (original score) | 0/25 | 5/25 |

All three wrong numbers came from elapsed-time questions. Replacing only the arithmetic score with the exploratory final-number check reverses the overall comparison to **99/125 base vs 95/125 GRPO**. The strict gain therefore depends on formatting. The small, partly templated samples and perfect scores on knowledge and tool selection limit what we can conclude about broader skills.

Both checkpoints used their ordinary chat templates without the translation instruction, one greedy completion per prompt and a 128-token cap. Strict scoring requires exact text after trimming outer whitespace, except for tool calls, which are parsed as JSON and never executed.

[Reported counts](evidence/retention.json) · [Offline audit](audit_retention.py). Run `uv run retention.py` with Modal configured or `python retention.py --local` inside the Halo vLLM image on a GPU. The Modal version requests one H100 for up to 20 minutes. To inspect an existing run, use `python audit_retention.py retention-results.json` without a GPU. Append a second path to export the arithmetic audit with zero-based row indices.

## Practical use and deployment cost

For subtitling, a direct paraphrase like “he can’t really harm you” may be easier to fit on screen than an equally valid idiom. For translation review, present the German sentence next to the candidate so an editor can catch errors such as the grievance example. Apply the specialist to sentences already identified as figurative. A literal description of a cat leaving a bag may need a very different translation.

The merged bf16 model takes about **8 GB for weights**. Inference also needs memory for the runtime, activations and attention cache. Only the 4B translator is needed to serve suggestions. The 31B judge runs during evaluation. No separate adapter server or paid judge request is needed to translate.

The verification job took 948.47 seconds for base and 620.72 seconds for GRPO after the judge was cached, plus 2.52 seconds to restore the files. That is **0.437 H100-hours** for both evaluations combined. At an illustrative $4 per H100-hour, the GPU portion would cost about $1.75, excluding startup and storage. These times include judging and model loading. They do not measure translation-only latency or demonstrate a speedup.

## Platforms used

Modal ran Halo SFT on one H100 and GRPO on two, with the trainer and rollout server on separate GPUs. The project ledger estimated $40.55 across training, evaluation and retries. OpenRouter served synthetic data generation, filtering, the reward and cross-judging for about $7.28 through the recorded test runs. These development totals cover the earlier experiments and exclude the final local-judge rerun.

## Models and dataset

- [Merged GRPO model](https://huggingface.co/izaitova/Qwen3-4B-Instruct-2507-idiom-grpo) · bf16, approximately 8 GB
- [Supervised checkpoint](https://huggingface.co/izaitova/Qwen3-4B-Instruct-2507-idiom-sft)
- [Data and attribution](https://huggingface.co/datasets/izaitova/halo-idiom-de-en)

## Reproduction and sources

### Public evaluation without tokens

Run these commands from `idiom_rl_project` in the public Halo vLLM image on one H100. Public downloads require network access. The reported local scores used this path. The public GPU launcher below automates both runs on Modal.

```bash
python scripts/restore.py izaitova/halo-idiom-de-en
sha256sum -c splits.sha256
for model in Qwen/Qwen3-4B-Instruct-2507 izaitova/Qwen3-4B-Instruct-2507-idiom-grpo
do
  python scripts/eval.py --model "$model" --data data/test_unseen.jsonl --seeds 0 1 2 --temperature 0.7 --max-tokens 128
done
```

### Retraining on local GPUs without provider credentials

On Linux with Docker, NVIDIA Container Toolkit, curl and the restored dataset, run **one** of these commands from the same directory. The scripts use the public Halo 1.3.0 Hopper and vLLM images, start with SFT and merge both adapters. Use an isolated GPU host. The containers share host networking and IPC. The rollout and judge endpoints bind to loopback.

```bash
# Two Hopper GPUs, training and rollout. Reproduce the rule-only setup.
bash scripts/retrain_local.sh rules

# Three Hopper GPUs. A separate local judge runs on the third GPU.
bash scripts/retrain_local.sh local google/gemma-4-31B-it
```

The local judge is a substitute for the hosted DeepSeek reward. This changes the experiment. Keep these runs separate from the reported scores and use another judge for evaluation if training with Gemma. Set `SEED=14` or `SEED=15` to change the GRPO seed. The SFT seed stays fixed at 13. Configuration generation was tested on CPU. The local Docker training path has not been run end to end.

### Original training and hosted evaluation

Run from the project directory. Verify the released files with `sha256sum -c splits.sha256`. For a code-only checkout, first run `python scripts/restore.py izaitova/halo-idiom-de-en` with the published dataset ID. Run `bash scripts/retrain.sh` with Modal configured and HF_TOKEN and OPENROUTER_API_KEY available. It creates fresh run directories. The two recipe files and Modal launchers specify the overrides.

In the Halo vLLM environment, run the following for the base and again with the merged checkpoint path or Hub ID.

```bash
python scripts/eval.py --model Qwen/Qwen3-4B-Instruct-2507 --data data/test_unseen.jsonl --seeds 0 1 2 --temperature 0.7 --max-tokens 128 --judge-base-url https://openrouter.ai/api/v1 --judge-model google/gemma-4-31b-it
```

The hosted study scores use OpenRouter with OPENROUTER_API_KEY. For local evaluation omit both judge flags, unset EVAL_JUDGE_BASE_URL and provide model access and enough GPU memory for Gemma. The public GPU rerun above used local inference. The earlier workflow labeled saved outputs separately via scripts/rejudge.py. A new endpoint can change judgments. The private evidence archive supports offline analysis with `python scripts/evidence.py && python scripts/overlap.py` using NumPy. No checkpoints are needed for that replay.

Base model [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507). Training framework [Halo](https://github.com/whitecircle/halo). German idioms and examples from English Wiktionary via [Kaikki](https://kaikki.org/) (CC BY-SA 4.0) and [Tatoeba](https://tatoeba.org/) (CC BY 2.0 FR). The dataset includes a provenance table keyed by example ID. DeepSeek generated synthetic pairs, with Claude Haiku checks. See DATA_REPORT.md for sampling and known reference issues.

## Public GPU verification

From idiom_rl_project, run `uv run verify_gpu.py` with an authenticated Modal profile. This requests one H100 with a one-hour sandbox timeout and no retries. It restores public splits by SHA-256, runs base and merged GRPO sequentially with the local Gemma judge in Halo's vLLM image, and writes halo-gpu.json. Each model must return 651 judgments per seed. The second run can reuse the downloaded judge. The script does not use a Hugging Face token, a paid judge endpoint or a private checkpoint volume. GPU usage is billable.

