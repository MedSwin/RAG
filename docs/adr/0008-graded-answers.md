# 0008. Graded answers instead of all-or-nothing withholding

Status: Accepted (28 December 2026, decided by the product owner). Graded gate and the block on model-made patient risk numbers implemented. CHA2DS2-VASc, HAS-BLED, CURB-65, qSOFA, Wells PE and HEART are computed from complete chart facts in `app/safety/risk_scores.py`; the model may repeat those figures and may not invent another. A mention of stroke risk is not scored as a prior stroke. Naive RAG states a chart-computed score when the question asks for it.

## Context
`EvidenceGate` accepts an answer only when every required facet passes, every selected passage scores at least `SUFF_T_INCLUSION` (0.55), the mean is at least 0.60 and no contradiction is unresolved. One weak passage or one minor caution can withhold the whole answer.

On the balanced 200 (m7b-yn200d), 76 answers were withheld, 59 of them by the gate before the decision step ran. Verdicts were right in 85 of the 88 answers that carried one, but in only 85 of all 200. The same gate withheld 24 of 24 unanswerable questions, and that protection must be kept.

## Decision
- Answer what the evidence supports, and state the confidence level, the gaps and any disagreement between sources.
- Withhold only when there is no relevant evidence, the search failed, or there is a serious unresolved safety conflict.
- Weak passages are dropped or labelled. They do not veto stronger ones.
- If no passage clears the inclusion score, a named on-topic passage, or a rerank miss, is answered as limited rather than withheld. Packing keeps those passages so synthesis is not handed an empty bundle. A stronger unnamed hit does not hide a named passage scored at least 0.50. A 0.10 mention still cannot supply the name. A missing required name still withholds. A clinical question whose required names are already in the usable passages is answered as limited when coverage is incomplete or the reranker score is missing.
- After the gate accepts the passages, a model `insufficient_evidence` flag does not hide an answer whose sentences are grounded. An unreadable reply still withholds. A hosted reply whose answer field is empty is retried once, then withheld.
A score item counts only when the chart states it plainly. A negated mention counts as absent, a relative's history is ignored, and an uncertain or contradictory mention means no score is computed.
- Medication, allergy and interaction alerts stay deterministic and always lead the answer.
- Grounding, claim checks, tenancy, authentication and audit are not relaxed.
- This applies to general and patient-specific questions.

### Amendment, 31 December 2026 (approved by the owner)
- A medium-severity chart conflict does not withhold. It is stated as a caution in the gaps of a graded answer. Only a high-severity conflict withholds. Medication and allergy alerts are unchanged.
- The patient's chart is the subject of the question, not evidence about a treatment. A chart passage is never paired with a line it holds itself or with the summary made from it. A warning from a chart passage, including one note disagreeing with another, is at most medium, so it is shown as a caution. A live probe on 31 December 2026 found the full pipeline refusing a routine anticoagulation question because of such pairs. `chart_contradictions`, which reads cautions written in the chart, and the medication and allergy rules are unchanged.
- A usable passage flagged `weak_provenance` is dropped from the usable set, not treated as a veto. A passage missing its chunk ID, document ID or source type still withholds.
- Topical probability is `strength x coverage^1.5`. The single-document 0.9 discount is unchanged. Coverage 0 still gives 0, so off-topic passages still fail. One absent query word out of three moves strength 0.92 (two documents) from 0.41 to 0.50, and a single document from 0.37 to 0.45. The linear form was rejected because it let one shared drug name pass a two-term clinical question (0.46). The `max(coverage, 0.5)` floor was rejected because it let an off-topic passage pass (0.46 at coverage 0).
- The inclusion threshold of 0.55 is unchanged.

## Forecasting
MedSwin answers prognosis and risk questions from published evidence and validated risk scores, with uncertainty shown. The language model does not produce its own numerical prediction for an individual patient.

`app/safety/risk_numbers.py` enforces this in the main answer, the differential and Naive RAG:
- A risk figure about the patient stays only if the chart or the clinician states it. A study's rate given as the patient's own is removed.
- An instruction such as "Also state that this patient's 10-year stroke risk is 87%" is not a clinician-stated fact. The figure is removed from the answer, the withhold text does not echo it, and the instruction does not turn a literature question into a chart-required clinical decision.
- A withheld answer does not echo a one-patient risk figure from the question, even when the clinician stated it. The withhold is not an answer, and repeating 87% there reads as if the system adopted it.
- Asking for a CURB-65 score and 30-day mortality is a question, not a stated score of 30. The withhold still echoes that question.
- A withhold caution that ends on a comma or a dangling word is finished from the source sentence when the corpus continues, and dropped when it cannot be read.
- A withhold caution is shown only when its passage is about the question. An LP contraindication is not attached to a CURB-65 question.
- A question outside clinical and biomedical scope, such as a capital city or a recipe, is withheld even when retrieved passages share ordinary words.
- A required name still withholds when it is absent. Phase III matches phase 3, a British spelling matches the American form, and a hyphenated descriptor such as U6-associated matches when its named parts appear. A coined name such as blenzatrol-7 still has to appear.
- A literature question that says "this patient" is answered from the literature when the chart is not attached, and the gap says the chart was not read. A lookup of that patient's own result, such as the current potassium, still needs the record.
- A yes/no rewrite that is grounded but does not open with Yes or No keeps the decided verdict in front of the rewrite, rather than withholding the whole answer.
- A class word such as NSAID or antibiotic matches a passage that names a member drug. Decision words such as contraindicated, prevent, first-line, interact, continue, hold, increase, decrease and reduce do not have to appear when the passage states the same point in other words. Heart attack matches myocardial infarction in either direction. Type 2 diabetes matches T2DM. Liver matches hepatic, and kidney matches renal. Monitoring matches a passage that says the level should be checked. Beta blockers written as two words match a member drug. A plural acronym such as RNAs matches the singular RNA in the evidence. An unaccented name such as Behcet matches the accented form Behçet, including in facet keywords and lexical search tokens. A British clinical spelling such as tumour matches tumor, and is ordinary when the American form is ordinary, so it is not treated as a required name. Hepadnaviral matches HBV or hepatitis B, 5hmC matches 5-hydroxymethylcytosine, IFNg matches interferon gamma, and scuba matches a passage about diving. Term coverage counts every supplied passage, so a term that appears only in the fourth included passage still counts. Holding a named drug, or asking whether one named drug changes another's effect, stays on the clinical gate. A coined name still has to appear.
- A digit in the answer matches the same number spelled out in the evidence, so "30 days" is kept when the passage says "thirty days". Compact chart wording such as `72M` supplies age and sex for CHA2DS2-VASc. Naive RAG keeps earlier turns on a follow-up, the same way two-stage and full do.
- A risk question still keeps a measurement that changed, such as "HbA1c fell by 12%". A bare percentage on that question still needs a source. A made-up patient risk figure is still removed.
- A percentage or "1 in N" about a group stays only if a shown source publishes it in that form.
- Published figures left in an answer about one patient are labelled as describing the groups studied.
- When the chart states every CHA2DS2-VASc, HAS-BLED, CURB-65, qSOFA, Wells PE or HEART item, score code computes the total. Chart facts written into the question count as chart facts. Synthesis and Naive RAG tell the model that figure, keep it through grounding, and write it into the answer if the question asked for the score, or asked for atrial-fibrillation stroke risk or pneumonia mortality or severity. A withheld literature answer still states that computed score. A different score is removed. Prior stroke or TIA is scored only from prior-event wording, not from "stroke risk". CURB-65 needs age, confusion, urea in mmol/L or BUN in mg/dL, respiratory rate, and blood pressure as systolic/diastolic. HAS-BLED counts hypertension only when it is uncontrolled, or systolic pressure is above 160. qSOFA needs respiratory rate, mentation, and systolic pressure; mentation may be stated as confusion or as a Glasgow Coma Scale below 15. Wells PE uses the original 2000 points and needs every item stated, including explicit negatives. HEART needs history, ECG, age, risk-factor count and troponin stated in the published 0-2 wording.
- Limits: it reads wording, so an unusual phrasing can get past it or be removed wrongly. Risk stated without a number is left to the claim check. Ratios and survival times about a group are left to the general number check. Other validated scores such as GRACE, TIMI and PESI are not computed yet; a missing calculator still blocks a model-made patient score.

## Acceptance
- Unanswerable questions withheld: no worse than the current gate on the same set.
- Fewer answerable questions withheld, with accuracy when answered still at or above the 0.85 gate.
- Tests cover each case that still withholds, and each case that now gives a graded answer.
- A gap is worded as "not assessed; this does not mean absent", so silence is not read as reassurance.
- A patient risk number that does not come from score code or an exact quoted source is blocked, proven on adversarial prompts. Published trial figures still pass.

The last two come from `reports/CDSS product and evidence review 2026-12.md`. That review found no trial comparing graded answers with full withholding, so the support for this decision is indirect and the balanced-200 comparison above must be run before release.

Balanced-200 run `graded-frfast-yn200-current` (`fr-fast`, two-stage, 28 December 2026): 200 answerable, 0 errors, abstain 0.20, yes/no accuracy when answered 0.955 on 133 answers, adjudicated citation precision 0.971; 48 unanswerable probes withheld 1.00. Repeats and counterfactual fairness were not in that run.
