# DATA_REPORT (draft, local only; generated 4 Dec 2026)

Command: `python scripts/prepare_data.py {inventory, contamination, split --train-frac 0.7 --dev-frac 0.08, tatoeba, enrich, verify_equiv, generate, generate --fresh --per-idiom 4, generate --dev --per-idiom 4, items, check, build}` (then `spotcheck --n 30 --seed 7`).

## Sources
- English Wiktionary via kaikki.org (CC BY-SA 4.0 / GFDL): 643 idioms with an idiomatic sense, meanings, 180 example pairs.
- Tatoeba (CC BY 2.0 FR): German sentences matched to idioms by `idiom_rl/matching.py`; 245 idioms matched, 758 pairs kept (cap 6 per idiom).
- Synthetic: 2,491 train + 588 test_unseen + 240 dev sentences generated per idiom with `deepseek/deepseek-v4.1-flash` (open weights) through OpenRouter. Equivalents verified by a second model (claude-haiku-5.5): 186 of 606 rejected.
- idiom_s2t (CC BY-NC) is read at runtime only: it removed 17 idioms (overlap) and 1 near-duplicate sentence; nothing from it is stored.

## Sizes after build (LLM check dropped items that were not figurative, not faithful, or did not convey the idiom's meaning)
| file | rows | idioms | origin mix |
|---|---|---|---|
| sft_train.jsonl | 1,302 | 412 | (chat format) |
| grpo_train.jsonl | 1,039 | 410 | synthetic 856, tatoeba 147, wiktionary 36 |
| dev.jsonl | 261 | 57 | synthetic 209, tatoeba 36, wiktionary 16 |
| test_unseen.jsonl | 651 | 142 | synthetic 534, tatoeba 94, wiktionary 23 |
| test_seen.jsonl | 402 | 402 | synthetic 358, tatoeba 34, wiktionary 10 |

Split unit is the idiom group (variants and nested forms are unioned). Train idioms 412, eval idioms 199, overlap 0 (asserted in `build`). Idioms by split before filtering: train 419, dev 60, test_unseen 147.
Each train idiom's rows alternate between SFT and GRPO, so SFT and GRPO never see the same sentence.

LLM check pass rate (figurative and faithful), before the stricter build filter: synthetic 94%, Tatoeba tier 1 (gloss overlap with the translation) 79%, Tatoeba tier 2 49%, Wiktionary 85%.
Weak spot: the held-out sets are 80% synthetic. Report human-only results (origin tatoeba+wiktionary) next to the full set; dev has 52, test_unseen 117 human rows.

## Spot-check (30 random items, stratified, read by me; Tavily for 2 doubtful idioms)
- 8/8 synthetic fine. One reference takes a British idiom ("the life of Riley") and one loosely renders "auf die Barrikaden gehen" as "took to the streets"; both acceptable.
- Tatoeba tier 1 (8): all usable. Two are weak teaching signal: "guter Dinge" = "in a good mood", and "Wasser predigen und Wein trinken" is a literal calque the English also renders word for word.
- Tatoeba tier 2 (8, after the check): 6 usable; 1 bad reference ("zu allem Ja und Amen sagen" -> "saying OK to everything whatsoever", loses the idiom); 1 loose ("aus dem Ärmel schütteln" -> "wing it"; Tavily says "do something effortlessly").
- Wiktionary (6): 5 usable; "einen Blick werfen" and "bei jemandem sein" are barely idiomatic. "rum wie num" confirmed by Tavily (egal / makes no difference). Two examples are long news sentences with stray context.
- Estimate: about 26 of 30 usable, 2 weak, 2 poor (~7% poor). Not a validated rate: 30 items give roughly +-9 points.
- Known limits: the matcher can pick literal uses (tier 2 especially); Wiktionary glosses are not curated equivalents; synthetic text shares one generator's style.

## Cost
OpenRouter spend for the whole data build and judge sanity: see `logs/api_costs.jsonl` (about USD 0.47 on 4 Dec 2026). Budget guard `LLM_BUDGET_USD`.
