# Does Speculative Decoding Affect Measurement Validity?

A paired, item-level study of whether exact and approximate speculative decoding change LLM benchmark scores on MMLU, HellaSwag and GSM8K, with decoding temperature as a positive control.

Paper: [`paper/writeup.pdf`](paper/writeup.pdf)

## TL;DR

Target and draft logits were collected once per item and then replayed offline under each decoding condition, so every comparison is paired on the same items. There are two model pairs (Qwen2.5-0.5B → Qwen2.5-7B, Llama-3.2-1B → Llama-3.1-8B), all base models.

On MMLU and HellaSwag (500 observed items each), approximate speculative decoding changed the decoded answer token on 13–25% of items. Most of those changes cancelled out: accuracy moved by at most 4.2 pp, and no approximate-speculation condition was significant after Bonferroni correction. Raising the replay temperature to T=1.5 lowered accuracy by 12.4–21.4 pp, and all four of those drops were Bonferroni-significant.

![Max |accuracy change| vs baseline, speculation vs temperature](results/fig_spec_vs_temperature_positive_control.png)

*Largest absolute accuracy change vs. baseline across the approximate-speculation conditions (α ∈ {0.6, 0.7, 0.8, 0.9}) and the temperature conditions (T ∈ {0.3, 0.5, 0.7, 1.0, 1.5}). Bars are the mean over the two model pairs. Whiskers are seaborn's default bootstrap over those two values, so they show the spread between pairs, not a confidence interval. The GSM8K bars use the 200-row resample of 20 observed items (see the caveats). Rendered from `results/fig_spec_vs_temperature_positive_control.pdf`, which the "Cell 9 — Final Measurement Validity Diagnostics" cell of `analysis.ipynb` produces. This is Figure 2 in the paper.*

| Model pair | Benchmark | Baseline acc. | Answer-token change rate, approx. spec. | Max \|Δacc\|, approx. spec. (min p<sub>Bonf</sub>) | Δacc at T=1.5 (p<sub>Bonf</sub>) |
|---|---|---|---|---|---|
| Llama-3.2-1B → Llama-3.1-8B | MMLU | 0.558 | 0.182–0.234 | 0.028 (1.0) | −0.124 (4.1e-4) |
| Llama-3.2-1B → Llama-3.1-8B | HellaSwag | 0.660 | 0.230–0.246 | 0.028 (1.0) | −0.214 (1.9e-12) |
| Qwen2.5-0.5B → Qwen2.5-7B | MMLU | 0.658 | 0.164–0.200 | 0.042 (0.63) | −0.156 (3.2e-7) |
| Qwen2.5-0.5B → Qwen2.5-7B | HellaSwag | 0.770 | 0.128–0.140 | 0.030 (1.0) | −0.196 (1.5e-14) |

Sources: `results/accuracy_gaps.csv`, `results/spec_threshold_curve.csv`, `results/a1_mcnemar_final.csv`. All three regenerate from the cached logits (see [How to reproduce](#how-to-reproduce)). p-values are from McNemar tests against baseline A, Bonferroni-corrected by multiplying by 60 (6 model-benchmark cells × 10 conditions).

### Caveats

- **GSM8K has 20 observed items, not 200.** The GSM8K caches contain 20 problems. The paper's "200 projected item evaluations" are 200 rows drawn with replacement from those 20 items (`results/gsm8k_projected_200.csv`), and the GSM8K statistics in the paper are computed on that resample. Duplicating items inflates the effective sample size. The paper's one significant speculative-decoding result is Llama GSM8K at α ≤ 0.80: −8.5 pp, p<sub>Bonf</sub> = 0.00092 (17 discordant pairs in the resample). On the 20 observed items it is 3/20 → 1/20 correct, with 2 discordant pairs and an exact McNemar p = 0.5, which is not significant. Read GSM8K as a 20-item pilot.
- **Exact speculation (condition B) is identical to baseline by construction.** The replay reuses the baseline token sequence for B and computes only acceptance statistics. So b = c = 0 and p = 1.0 is a consistency check, not an empirical test of the distribution-preservation guarantee.
- **Single run.** Each model-benchmark pair has one sampled generation at T=0.7, so all inference is over items. The temperature-accuracy Pearson correlations in the paper (r ≈ −0.97 to −1.00) are each computed over 5 temperature points.

## Quickstart

Requires Python 3.12. No GPU is needed.

```bash
git clone https://github.com/ramirmrad/speculative-decoding-benchmark-validity.git
cd speculative-decoding-benchmark-validity
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
huggingface-cli login        # the Llama tokenizers are gated; accept the Llama 3.1/3.2 licenses first
jupyter nbconvert --to notebook --execute analysis.ipynb --output analysis.executed.ipynb
```

This replays the cached logits and rewrites every CSV and figure in `results/`. A full run of the notebook took 286 s on an Apple M2 CPU. On first run it downloads the MMLU, HellaSwag and GSM8K evaluation splits and four tokenizers from Hugging Face. Scoring needs the tokenizers to decode token ids. No model weights are downloaded.

## Repository layout

```
.
├── analysis.ipynb          # the notebook that produced results/: replay, scoring, all analyses and figures
├── requirements.txt        # pinned dependencies
├── cache/logits/           # cached top-100 logprobs per generation step (10.8 MB, see below)
├── results/                # CSVs and figure PDFs written by analysis.ipynb, plus the README figure PNG
├── paper/
│   ├── writeup.tex         # paper source
│   ├── writeup.pdf         # compiled paper
│   └── neurips_2024.sty    # LaTeX style file needed to build
├── archive/
│   └── notebook_rewrite_unverified.ipynb   # partial rewrite of analysis.ipynb; does not reproduce results/
└── LICENSE
```

**`cache/logits/`** has 28 `.npz` files, 10.8 MB in total, named `{model}__{benchmark}__run{k}.npz`. Each holds `item_ids`, `gen_ids` (tokens sampled at T=0.7), and `topk_ids`/`topk_logprobs` (top-100 log-softmax values at T=0.7 for each generated step):

- MMLU and HellaSwag: 500 items, one step each (the answer-letter token after `Answer:`).
- GSM8K: 20 items, up to 256 steps each.

The analysis reads only the 12 `run0` files (7.4 MB). The `run1` and `run2` files are not independent repeats: the MMLU `run1`/`run2` files are byte-identical copies of `run0`, and the HellaSwag `run1`/`run2` files are identical to each other but differ from `run0`. Like the MMLU `run0` files, they use an older file layout: no `cache_version` and an extra `answer_logprobs` field.

**Commit history.** The early history is noisy: web-upload commits ("Add files via upload", "Create t", "rename"). It has been left as is.

## How to reproduce

### Analysis from cached logits (CPU)

Run `analysis.ipynb` as in the quickstart, with `RUN_LOGIT_COLLECTION = False` (the default). Which cell writes which file:

| Notebook cell | Outputs in `results/` |
|---|---|
| main condition loop (after "Cell 6 — Scoring") | `raw_results.csv`, `draft_standalone.csv`, `accuracy_gaps.csv` |
| Cell 8 — Build Final Analysis Dataset | `analysis_dataset.csv`, `full_observed_mmlu_hellaswag.csv`, `gsm8k_projected_200.csv` |
| Cell 9 — Final Measurement Validity Diagnostics | `condition_impact.csv`, `spec_threshold_curve.csv`, `spec_vs_temperature_positive_control.csv`, `mechanism_diagnostics.csv`, `mechanism_flip_associations.csv`, `score_flips.csv`, `score_flip_mechanisms.csv`, `fig_spec_threshold_validity.pdf`, `fig_spec_vs_temperature_positive_control.pdf`, `fig_mechanism_flip_predictors.pdf` |
| Cell 8b — Temperature Sensitivity Analysis | `temp_correlations.csv`, `temp_gtheory.csv`, `temp_spec_agreement.csv`, `thermal_instability.csv`, `fig_temp_accuracy_curve.pdf`, `fig_temp_gtheory.pdf` |
| Cell 10 — Final Dataset Audit | `gsm8k_projected_ci_summary.csv` |
| Cell 11 — Analysis 1 (McNemar) | `a1_summary_final.csv`, `a1_mcnemar_final.csv`, `fig1_accuracy_comparison.pdf` |
| Cell 12 — Analysis 2 (variance decomposition) | `a2_gtheory_final.csv`, `fig2_gtheory_comparison.pdf` |
| Cell 13 — IRT/DIF (skipped, N_RUNS=1) | `a3_dif_skipped.csv` (empty) |
| Cell 14 — Analysis 4 (construct stability) | `a4_construct_final.csv`, `fig4_construct_comparison.pdf` |
| Cell 14 — Analysis 6 (acceptance-rate regression) | `acceptance_rate_data.csv`, `reg_model1.csv`, `reg_model2.csv`, `reg_model3.csv`, `fig6_acceptance_moderation.pdf`, `fig6b_gap_vs_slope.pdf` |

Verified on 2026-12-09: a run from the committed caches regenerated all 27 CSVs. 15 were byte-identical to the committed files, 11 matched to within 3e-10 (floating-point noise), and `a3_dif_skipped.csv` is an empty placeholder.

### Logit collection (GPU, optional)

Set `RUN_LOGIT_COLLECTION = True` in the logit-collection cell ("Cell 4"). It runs the four base models (`Qwen/Qwen2.5-0.5B`, `Qwen/Qwen2.5-7B`, `meta-llama/Llama-3.2-1B`, `meta-llama/Llama-3.1-8B`) in fp16 and writes new `.npz` files. Caches with the current `cache_version` are skipped. Caches without one are treated as stale, deleted and re-collected, and this covers all the committed MMLU caches. Back up `cache/logits/` before enabling collection. The paper reports an NVIDIA L4. This step was not re-run for this release.

### Building the paper

```bash
cd paper && latexmk -pdf writeup.tex
```

Figures are read from `../results/`.

## Credits

Rami Ratl Mrad, Stanford University, 2026. Solo work: study design, logit collection, replay simulator, analysis and paper.

Third-party material:
- `paper/neurips_2024.sty`: the NeurIPS 2024 LaTeX style file, used for layout only. The paper was not published at NeurIPS, and the venue footer is suppressed.
- Benchmarks loaded from Hugging Face: [`cais/mmlu`](https://huggingface.co/datasets/cais/mmlu), [`Rowan/hellaswag`](https://huggingface.co/datasets/Rowan/hellaswag), [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k).
- Models: Qwen2.5 (Qwen team) and Llama 3.1/3.2 (Meta), used under their respective licenses.

## License

Code: MIT (see [`LICENSE`](LICENSE)). Benchmarks, models and the NeurIPS style file keep their own licenses.
