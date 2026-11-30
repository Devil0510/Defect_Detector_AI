# LLM report faithfulness check (2026-11-28)

**Script:** `scripts/evaluate_llm_consistency.py`  **Raw results:** `llm_consistency_results.json` (full texts + per-report flags)
**Sample:** 40 defects drawn at random (seed 42) from the fine-tuned-detector GC10 run
(`outputs/gc10_external_test_finetuned`). Providers: built-in rule-based template, and a local
`llama3.2:1b` via Ollama (the only LLM available offline; **no DeepSeek/OpenAI key was available, so no
production-grade LLM has been evaluated**).

For each report the checker flags (a) numbers in the prose not traceable to the pipeline record (matched at the
precision written, also as a percentage), (b) a different defect class named than the predicted one,
(c) "cleared/passed" language when human review is required, (d) outputs rejected and replaced by the template.

| | rule-based template | llama3.2:1b |
|---|---:|---:|
| Reports | 40 | 40 |
| LLM output accepted (not replaced by template) | n/a | 27 (13 rejected -> template) |
| Numbers checked | 559 | 537 |
| Numbers not traceable to input | 0 | 39 |
| Accepted reports with >= 1 untraceable number | 0 | 14 / 27 |
| Reports naming a wrong class | 0 | 2 / 27 |
| Triage contradictions | 0 | 0 |

Examples of untraceable numbers in accepted 1B-model reports: an invented "micro-inclusion chart rating of 7",
an invented "average aspect ratio of 6.25", an invented "confidence level of 90.2%".

## What this shows
- The structured-output validator checks only that fields exist and are non-empty. It does **not** catch
  fabricated numbers: those reports passed it and were accepted.
- The pipeline's numbers (`original_input`) and the human-review flag are set in code, so they are never altered;
  the risk is confined to the prose.
- The template is numerically faithful by construction (0/559).

## Limits
- A 1B model is a weak LLM; this overstates how often a strong model would invent numbers. Re-run with
  `--providers deepseek --model deepseek-chat` (set `DEEPSEEK_API_KEY` in the environment) for the real figure.
- Only numbers, class names and triage language are checked, not interpretive quality. A few flagged numbers
  may be benign (e.g. a layer index) - see the saved texts.
- Sampling is non-deterministic; counts vary a little run to run (an earlier run gave 26 accepted / 17 with unsupported numbers
  under a slightly different checker).

## Recommended mitigation (not implemented)
Add a post-generation check in `generate_structured_inspection` that rejects any LLM output containing a number
not present in the input, and falls back to the template.
