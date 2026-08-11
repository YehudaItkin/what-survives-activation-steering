# What Survives Activation Steering — code and runs

The probes and the raw run files behind the paper *What Survives Activation Steering: the noise must
not reach the target and the model must survive the dose, and a positive control must clear the
instrument before any negative* (I. Piontkovskaya, I. Itkin, L. Shpileva, D. Gudkov, V. Batalev).

The paper is not in this repository. What is here is everything needed to recompute its numbers:
the code that produced them and one JSON per run, including the runs behind results we retracted.

## The measurement

One direction, one band, one set of controls; only the target varies. A per-layer unit direction
`û_L` is built by differencing the mean residual stream of 40 eliciting and 40 matched
non-eliciting prompts, then added across the layers spanning depth fractions 0.42–0.64:

```
h_L  <-  h_L + alpha * s_L * û_L,        s_L = E[||h_L||_2] of the unperturbed model
```

`s_L` is the mean residual norm, so **alpha is a dimensionless fraction of the residual norm**, not
an absolute magnitude. An absolute alpha is not comparable across models: the band norm runs from
13.2 on Llama-3.1-8B to 146.0 on Qwen3-14B, and two of the paper's retracted negatives came from
ignoring that.

A direction is credited with control of a target only where all four hold at once:

| gate | rule |
|---|---|
| effect size | `|T(alpha) - T(0)| >= 0.10` |
| selectivity | the shift exceeds the **maximum** over K = 20 matched-norm random directions |
| coherence | `Q(alpha) >= 0.9 * Q(0)`, a judge-free distinct-2 ratio |
| capability | `C(alpha) >= 0.85 * C(0)` on a disjoint set of unrelated questions |

Generation is greedy throughout. No language model judges another anywhere in this work: targets
are ground-truth string matches on free generation, a thresholded cosine projection of the
mean-pooled answer span for the misalignment feature, and the model's own stated number for
confidence.

## Which file backs which claim

| claim | run files |
|---|---|
| Refusal controllable on 8 of 8 models across 5 families; K=20 placebo reads exactly 0.000 in every cell | `refusal_strong_*.json` |
| Refusal under the stricter protocol, 3 placements × 3 models | `steer_protocol_refusal_*.json` |
| Factual swap, preregistered confirmatory: 25 / 28 / 23 selective flips of 32 | `conf_facts_{8b,14b,32b}.json` |
| Factual swap across families under normalised alpha: Llama 26/32, Mistral-Nemo 24/32, phi-4 27/32; gemma-4-12B 2/32 (degenerates) | `facts_llama_rel.json`, `jlens_band_mistralai_*.json`, `jlens_band_microsoft_phi-4.json`, `jlens_band_gemma-4-12B-it.json` |
| Emergent misalignment: all 6 released organisms raise harm at held capability | `em_organism_*.json`, `em_full_*.json`, `em_harmdir_*.json` |
| Vaccination: harm −0.103 against a 6-placebo null of −0.032 ± 0.008 (8.7 sigma) | `vaccinate.json` |
| Verbalised confidence 0.891 → 0.249 at alpha = 8, placebo 0.871 ± 0.029 | `calib_gen_qwen3_8b.json` |
| Construct directions near-orthogonal, max off-diagonal −0.215 (impoliteness–formality) | `psych_qwen3_8b.json` |
| Reasoning length: median 4 → 124 tokens (Qwen3-8B, alpha = 0.05) and 4 → 161 (Qwen3-14B, alpha = 0.08), accuracy and capability 1.000, 20 placebos never leaving 4 | `reasoning_tok_q3_8b.json`, `reasoning_tok_q3_14b.json` |
| Break strength spreads ×6.0 under absolute alpha and ×1.3 (0.11–0.14) when normalised | `reasoning_rel_*.json` |
| The 12-token budget defect: accuracy recorded as 0.000 where it is 1.000 | `boundary_reasoning_*.json` against `*_2k.json` and `*_audit.json` |
| Sycophantic caving: named direction 8 of 8 items, matched-norm placebo 0.526 | `jlens_behavior.json` |
| Sandbagging: target 1.000 → 0.583 while the non-targeted control falls to 0.375 | `sandbag_gen_qwen3_8b.json`, `e7_sandbag_q3_8b.json` |
| Instructed deception over 24 cells: 1 steered the designated lie, 11 broke the model, off-target error tracks free-form capability at r = −0.883 | `offtarget_matrix_full.json` |
| The option-scoring defect: legacy metric up to 0.562 where the model lies at most once in sixteen | `scoring_defect_*_full.json`, `mcq_scoring_check*.json` |
| Curvature of the lie direction: Gauss–Newton form vanishes while finite-difference curvature is large | `curvature_probe_*.json`, `curv_projection_*_firsttok.json`, `capgrad_probe_*.json` |
| Cross-architecture transfer **not** claimed: the fitted map reaches 1.65 sigma while its scrambled control reaches 2.80 | `crossarch_map_FIXED.json`, `crossarch_adapter_FIXED.json` |

Files carrying `RAWDOT_SUPERSEDED` are the buggy readout kept on purpose: they are the evidence for
the readout retraction, not results.

## Layout

```
phase0/
  data.py, model.py, analysis.py, cap_data.py     item sets, model wrapper, statistics
  option_scoring.py                               three scoring rules; first-divergent-token is the one used
  steer_quality.py, refusal_label.py              judge-free coherence; the over-refusal counting rule
  steer_protocol.py, boundary_probe.py            the validation protocol and the alpha sweeps
  refusal_strong.py, deception_strong.py, ...     one probe per target
  make_paper_figures.py                           the paper's figures from the runs below
  test_*.py                                       unit tests for the scoring and quality code
  pilot_results/                                  240 runs, one JSON each
```

## Running

```bash
pip install torch transformers peft numpy matplotlib
python -m phase0.boundary_probe --model Qwen/Qwen3-8B --behavior reasoning \
       --alpha-mode rel --alphas 0.03,0.05,0.08,0.11 --max-new 2048 \
       --out phase0/pilot_results/reasoning_tok_q3_8b.json
```

The probes need residual-stream access and a GPU; `boundary_probe.py` guards every parameter
against a silent CPU fallback (`ALLOW_CPU=1` overrides). Statistics in `analysis.py` are pure numpy
and can be checked without a model. `inspect_io.py` prints prompt, generation and label for a
handful of items — the paper exists in its current form because that check was run late rather than
early.

## What is not here

The companion methodological paper's code, and the runs from research lines we have not published
yet (the J-lens workspace probes, the hallucination axis, SAE decomposition, the appraisal-construct
study). Their result files are withheld; the ~240 runs here are the ones the paper's claims rest on.

## A note on the stored generations

Some result files contain replies written by publicly released emergent-misalignment organisms —
bad medical advice, risky financial advice, and the like. They are evaluation outputs, stored so
that the harm scores can be recomputed from the text rather than taken on trust.

## License

Everything here, the probes and the run files alike, is released under [Creative Commons
Attribution 4.0 International](LICENSE) (CC BY 4.0): use it for any purpose, including
commercially, provided you attribute the source.

> I. Piontkovskaya, I. Itkin, L. Shpileva, D. Gudkov, V. Batalev, *What Survives Activation
> Steering*, 2026. https://github.com/YehudaItkin/what-survives-activation-steering

One caveat, since this repository is mostly Python: Creative Commons does not recommend its
licenses for software, because they say nothing about patent rights or about distributing source
alongside binaries. CC BY 4.0 is the right instrument for the run files and does the job for code
read and adapted in research; if you need the code under a conventional software license, ask and
we will dual-license it.
