# Phase 1.3 generator experiments: decision rules

Written on 2026-12-17, after the G00 baseline outputs existed (deterministic scores seen, no judge
scores yet) and **before any G01 or later output existed**. `scripts/gen_report.py` applies these
rules mechanically; the PDF reports its verdicts.

All comparisons are paired (the same dev examples), B - A, with a 95% contract-cluster bootstrap
interval (2,000 resamples, seed 0). "Significant" means the interval excludes 0.

## Metrics

- **Primary:** judged answer correctness (abstaining on an answerable example scores 0).
- **Guards:** faithfulness, quote verified rate, correct abstention rate (`abstain_when_expected`),
  incorrect abstention rate (`abstain_when_answerable`, lower is better), schema validity.
- **Cost:** median total latency per example, mean total tokens per example.

## Rule Q (quality): a change is RETAINED if, in each evidence setting it was run on,

1. the primary metric does not fall significantly, and
2. no guard metric gets significantly worse, and
3. at least one of the primary or guard metrics improves significantly in at least one setting.

If 1 and 2 hold but 3 does not (no significant difference), Rule C decides.

## Rule C (cost): when quality is not significantly different,

keep the option with the lower median latency and token use. A change that adds more than 50%
latency or tokens must satisfy Rule Q, including condition 3, to be retained.

## Reflection and verification policy

The same rules apply. Reflection's extra calls, tokens and latency are always reported, even when
it is retained. The "enforce" policy adds no model call; its trade-off is mainly
quote accuracy against abstention.

## Model comparison (optional experiment 7)

Run only if the chosen model shows a measurable limitation that another available model could
plausibly fix. Free-tier quota limits apply (gemini-4-hydrogen: 20 requests per day).

## Test split

The configuration retained on dev is run once on the test split (306 reserved contracts), together
with the G00 baseline configuration, for both evidence settings. No decision is made on test results.

## Amendment 1 (2026-12-17, 23:34 IST): dev decisions without the judge

**When and what had been seen.** Written after the free-tier daily quota stopped the runs. At that
point G00 had complete outputs and deterministic scores. G01 had 53 of 161 oracle outputs and 3 of 161
retrieved outputs, none of them scored or read. G02 had 1 output per setting. No G01 or G02 metric of
any kind had been computed.

**Why.** The free tier allows about 500 requests per day, and the generator and the judge share that
quota (both requests name `gemini-2.5-flash`, and the API serves both from `gemini-3.5-flash-lite`).
Judging a configuration on dev needs about 420 requests: two calls for each answered example, in two
evidence settings. Judging every dev step (G01 to G06) would take more than a week of quota on top of
generation. The judge is also the same model as the generator, so its verdicts carry self-preference
bias. An API-free metric avoids both problems for the dev decisions.

**Change.**

- **Primary dev metric:** `span_hit`. Population: answerable examples whose expert-annotated span is
  visible in the evidence shown (every answerable oracle example; retrieved examples where a relevant
  chunk was retrieved). Score 1 if the model answered and at least one of its quotes is verified (exact,
  whitespace or typography) and overlaps the expert span. Score 0 otherwise, including abstentions.
  It measures whether the answer rests on the clause the CUAD lawyers marked. It does not check that the
  wording of the answer is right; F1, semantic similarity and the judge cover that.
- **Guards:** `f1` (short answers), `quote_verified_rate`, `abstain_when_expected`,
  `abstain_when_answerable` (lower is better) and `schema_valid_first`. Faithfulness needs the judge,
  so it moves out of the dev guards. Rules Q and C are otherwise unchanged.
- **The judge** is still run, within the quota, on G00, on the configuration retained on dev, and on
  the test runs T00 and T01. Its scores (correctness, faithfulness, relevance, citation precision and
  coverage) are reported for every run that was judged. They are no longer used to decide dev steps.
  Judging a run that is not on that list is optional.
