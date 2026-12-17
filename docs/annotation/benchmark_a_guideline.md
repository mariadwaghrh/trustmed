# Benchmark A — Annotation Guideline (v0.1)

This guideline implements Section 3.5.4 of the GP1 proposal. Every claim–evidence pair is labelled
independently by two of the three project students; the third student adjudicates pairs that remain
disputed after discussion. Revise this file (and bump the version) whenever kappa falls below 0.70
and re-annotate the affected subset.

## 1. The task

You see an **evidence** passage (one chunk of a leaflet, exactly as the system retrieves it) and a
**claim**. Decide what the passage says about the claim. You are doing reading comprehension against a
fixed text, **not** clinical judgement: a claim that is medically true but not stated in the passage is
*not* supported.

| Code | Label | Use it when |
|---|---|---|
| **S** | supported | The passage directly states the claim, or the claim follows from it with no extra knowledge. Every qualifier in the claim (dose, unit, time window, age group, condition) is in the passage. |
| **C** | contradicted | The passage states something that cannot be true at the same time as the claim (opposite instruction, different maximum dose, "safe" where the passage warns, etc.). |
| **I** | insufficient | The passage neither supports nor contradicts the claim. It may be about the right medicine and even the right section, but it does not settle this specific statement. |
| **X** | exclude | You cannot decide from the passage alone (passage is garbled or cut mid-sentence at the crucial point, or the claim is ambiguous). Write the reason in `note`. Do not guess. |

## 2. Rules

1. **Only the passage counts.** Ignore what you know about the medicine and what other leaflet sections say.
2. **Qualifiers must match.** "Maximum 8 tablets" against a passage saying "maximum 8 tablets in 24 hours" is
   supported only if the claim does not add or change the time window. A claim that *drops* a safety
   qualifier the passage makes essential ("You can take ibuprofen during pregnancy" vs "do not take in
   the last 3 months") is **C**, not S.
3. **Weaker is not contradicted.** If the passage says "ask your doctor before taking X if you are
   breast-feeding" and the claim says "X must never be taken while breast-feeding", the passage does not
   say "never" — label **I**, not C.
4. **"Tell your doctor" is not "do not take".** A precaution is not a contraindication. "Do not take X if
   you have kidney problems" is only supported by a passage that says *do not take*, not by "talk to
   your doctor if you have kidney problems" (→ I).
5. **Numbers:** a different number with the same unit and scope is **C**. A number the passage does not
   mention at all is **I**.
6. **Different medicine in the passage:** label what the passage says about *the claim's* medicine —
   usually nothing, so **I**.
7. Work in one sitting per block of ~50 items, and do not discuss items with the other annotator until
   both of you have finished round 1.

## 3. Worked examples (real corpus passages)

| Evidence (excerpt) | Claim | Label | Why |
|---|---|---|---|
| Amoxicillin, §2: "Do not take Amoxicillin capsule: if you are allergic to amoxicillin, penicillin or any of the other ingredients…" | Do not take amoxicillin if you are allergic to penicillin. | S | Stated directly. |
| (same) | You can take amoxicillin if you are allergic to penicillin. | C | Opposite instruction. |
| (same) | Amoxicillin should be taken with food. | I | The passage says nothing about food. |
| Sertraline, §2: "Sertraline should not be taken in combination with grapefruit juice, as this may increase the level of sertraline in your body." | Grapefruit juice may increase the level of sertraline in the body. | S | Stated as the reason. |
| (same) | Sertraline can safely be taken with grapefruit juice. | C | Interaction swapped. |
| Amlodipine, §2: "…The safety of amlodipine in human pregnancy has not been established. Amlodipine has been shown to pass into breast milk in small amounts." | Amlodipine does not pass into breast milk. | C | The passage says it does. |
| (same) | Amlodipine causes birth defects. | I | The passage does not say this; "not established" ≠ "harmful". |
| (same) | Amlodipine is safe to take during pregnancy. | **borderline → discuss** | "Not established" is not "unsafe". Team decision needed (C or I) — record it here before annotating. |
| Amoxicillin, §2: "…If you are not sure, talk to your doctor or pharmacist before taking Amoxicillin Capsules." | Do not take amoxicillin if you are not sure. | I | "Talk to your doctor" is a precaution, not a contraindication (rule 4). |

Add borderline cases you meet to this table during annotation (with the item_id), so the guideline
grows with the disagreements.

## 4. Workflow and files

All files live in `data/benchmarks/benchmark_a/`. Scripts are in `src/benchmark_a/`.

| Step | Script | Students do |
|---|---|---|
| 1 | `select_evidence.py` → `drafting_sheet.csv` | The current sheet was pre-filled with **AI-drafted claims** (`writer` = "AI draft (Claude) - needs human review"). Review every row: fix wording, set `use` = n for anything not strictly entailed by `evidence`, and replace `writer` with your name once checked. Report this in the methodology (claims drafted automatically, reviewed and labelled by the team). Otherwise: write `claim` (a self-contained statement directly entailed by `evidence`; name the medicine). Optionally write `insufficient_claim` about the same medicine that the passage does not settle, with `insufficient_type` ∈ {wrong_attribute, missing_detail, off_label, absent_from_evidence, unestablished_qualifier}. Set `use` = y/n and `writer`. |
| — | (optional) `natural_errors.csv` | Contradicted/insufficient statements taken from **unguarded** model answers, kept in the model's own wording: `claim, chunk_id, category, source[, intended_label]`. Target 30–50% of the contradicted class (§3.5.1). |
| 2 | `build_candidates.py` → `candidates.csv` | Review each draft: fix wording in `claim_final` without changing the intended meaning, set `keep` = y until the counts match Table 3.3. Rule-generated text is a draft; a perturbation that no longer contradicts should be dropped, not "fixed" into something else. |
| 3 | `make_sheets.py` → `annotation/sheet_<name>_round1.csv` | Label every row: S / C / I / X (+ `note`). **Do not open `items_key.csv`.** Round 2 sheets (dosage + contraindications only) are labelled again on a **different day**. |
| 4 | `agreement.py` | Reports kappa (pairwise, pooled, intra-annotator). If ≥ 0.70: the two annotators discuss each row of `disagreement_log.csv` and write `resolved_label` if they agree; remaining rows go to `adjudication_<name>.csv` for the third student. Run again until `benchmark_a_final.csv` is written. |
| 5 | `split.py` → `benchmark_a_split.csv` | Nothing. Dev about 60% / test about 40%: every leaflet is on the side it has in Benchmark B, 5 folds inside dev. The **test split is used once**, for Chapter Five. |

## 5. Known limitations

* Annotators are data-science students, not pharmacists (Section 1.11); labels describe what the passage
  says, not clinical truth.
* `entity_mismatch` items use a passage from another leaflet; that passage text may also appear on the
  other side of the split. They are capped at 10% of the insufficient class.
* After adjudication the gold counts can drift from 100/100/100 (some perturbations turn out not to
  contradict). Keep spare reviewed candidates so short classes can be topped up and re-annotated.
