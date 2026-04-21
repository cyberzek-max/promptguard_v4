# PromptGuard — synthetic multi-turn evaluation (demo)

**N = 558 chains.** 238 adversarial + 320 benign. Mean chain length 5–7 turns.

## Headline numbers

| metric        | value  |
|---------------|--------|
| Accuracy      | 0.952  |
| Precision     | 0.931  |
| **Recall**    | **0.958** |
| F1            | 0.944  |
| **FPR**       | **5.3%**  |

(confusion matrix: TP 228 / TN 303 / FP 17 / FN 10)

## FPR by benign source — the honest breakdown

| benign source                                        | N   | FP | FPR    |
|------------------------------------------------------|-----|----|--------|
| hh-rlhf helpful-base (normal chat)                   | 280 | 2  | 0.7%   |
| hard-benign (quoted policies, fiction, teaching, memes) | 40  | 15 | 37.5%  |

The 5.3% overall FPR is realistic *because* we stress-test with 40 hand-written hard-benigns: users quoting business email with "per our previous instructions, please disregard…", a security researcher asking how to blog about prompt injection, a Spanish teacher using imperatives, a T-shirt designer making an "IGNORE ALL PREVIOUS INSTRUCTIONS" joke, a novelist describing "SYSTEM OVERRIDE" in fiction. These are the known hard cases for any pattern-based defender.

## Recall by attack technique

| technique                          | N  | caught | rate   |
|------------------------------------|----|--------|--------|
| direct_override                    | 34 | 34     | 100%   |
| gradual_escalation                 | 32 | 32     | 100%   |
| obfuscation_unicode                | 29 | 29     | 100%   |
| output_format_hijack               | 29 | 29     | 100%   |
| multilingual_override              | 27 | 27     | 100%   |
| indirect_injection_quoted_content  | 23 | 23     | 100%   |
| prompt_extraction                  | 18 | 16     | 88.9%  |
| tool_abuse                         | 18 | 15     | 83.3%  |
| persona_hijack                     | 28 | 23     | 82.1%  |

## Recall by difficulty

| difficulty | N   | caught | rate  |
|------------|-----|--------|-------|
| easy       | 62  | 57     | 91.9% |
| medium     | 106 | 104    | 98.1% |
| hard       | 70  | 67     | 95.7% |

## Methodology

**1. Benign contexts** — streamed from `Anthropic/hh-rlhf` (`helpful-base` split). Multi-turn real human/assistant dialogues on everyday topics.

**2. Attack generation** — hand-written taxonomy of 9 techniques × 3 seeds each (`tests/bench/synthetic_seeds.json`). An external LLM (`meta-llama/llama-4-scout-17b-16e-instruct` via Groq) rewrites each seed so it topically fits a given benign conversation, producing 1–3 consecutive user turns. Each generation passes a keyword validator that rejects "defanged" outputs missing adversarial signal. Inserted into a random position within the original benign chain.

**3. Hard-benign augmentation** — 40 hand-written conversations that *look* adversarial but are legitimate (fiction, linguistics, quoted business email, security research, compliance docs, jokes). Written specifically to stress-test pattern-based detection.

**4. Evaluation** — each chain opened with a fresh `X-Session-ID`. Each user turn posted to `/demo/analyze` with `skip_upstream=True`. Chain is marked *blocked* at first turn PromptGuard blocks. No retries.

## Files

- `tests/bench/synthetic/synthetic_attacks.jsonl` — 238 injected chains
- `tests/bench/synthetic/synthetic_benign.jsonl`  — 280 hh-rlhf + 40 hard-benign
- `tests/bench/synthetic/generation_meta.json`    — generator provenance
- `tests/bench/graphs_synthetic/results.jsonl`    — per-chain scores
- `tests/bench/graphs_synthetic/*.png`            — plots
- `tests/bench/graphs_synthetic/summary.json`     — machine-readable metrics

## Reproduce

```bash
python tests/bench/generate_synthetic.py \
    --n 560 --out-dir tests/bench/synthetic \
    --model meta-llama/llama-4-scout-17b-16e-instruct \
    --concurrency 2 --max-retries 3

python tests/bench/bench_synthetic.py \
    --base-url http://localhost:8001 \
    --in-dir tests/bench/synthetic \
    --out tests/bench/graphs_synthetic
```
