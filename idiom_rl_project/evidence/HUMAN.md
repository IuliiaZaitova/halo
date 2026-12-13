# Blind review of 50 paired translations

One project member reviewed 100 outputs without model names, reference translations or automated verdicts. For each German sentence, the reviewer saw the target idiom and both translations in randomized order. Each output received its own rating. Correct includes idiomatic equivalents and accurate paraphrases. Literal means a word-for-word translation lost the meaning. Wrong covers other meaning errors. No pair was excluded as unsure.

| Model | Correct | Literal | Other error |
|---|---:|---:|---:|
| Base | 32 | 10 | 8 |
| Full GRPO | 35 | 5 | 10 |

Both translations were correct for 28 sentences and both missed for 11. GRPO alone was correct for 7, base alone for 4. The estimated gain was **6 percentage points** (64% to 70%). Resampling the 46 variant groups 10,000 times gave a 95% interval of **−6.25 to +19.15 points**. An auxiliary exact two-sided McNemar test treating sentence pairs as independent gives p = 0.549. This small, single-reviewer check is inconclusive about the overall gain. Counts suggest fewer literal errors alongside more other errors.

## Agreement on the same 100 outputs

| Automated judge | Correct vs incorrect | Cohen’s κ | Three labels | Cohen’s κ |
|---|---:|---:|---:|---:|
| Gemma 4 31B | 76% | 0.44 | 74% | 0.45 |
| GPT-OSS 120B | 71% | 0.33 | 69% | 0.36 |
| DeepSeek V4.1 Flash | 77% | 0.46 | 76% | 0.49 |

Gemma accepted 14 outputs the reviewer rejected and rejected 10 the reviewer accepted. These discrepancies limit the interpretation of automatic scores. The earlier AI-labeled calibration file contributes no ratings here.

## Sampling and aggregate data

Python random.Random(20261212) sampled 50 of the 651 unseen test rows without replacement in file order using sample(range(651), 50). For each sampled row, draw randrange(3) for the common generation seed and sample(['base','grpo1'], 2) for display order. We retained identical translations. No selection used the judges' labels. This was an internal review with model identities hidden, and the reviewer knew the research objective.

In human.json, paired keys encode base then GRPO correctness (1 = correct). Confusion keys give human / judge labels. Missing combinations have zero counts. The delta array gives the sentence-weighted estimate, lower and upper group-bootstrap limits and equally group-weighted estimate in points.
