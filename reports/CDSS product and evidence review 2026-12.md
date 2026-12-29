# CDSS product and evidence review, December 2026

All web sources were opened on **28 December 2026** unless noted. This review adds to the earlier reports in this folder and does not repeat their architecture, runtime or CDS Hooks security findings.

## Summary

1. **Graded answers (ADR 0008) are the right direction, but the wording of a gap matters.** In a preprint with 259 clinicians, the rate of missed treatment was 42% when the AI abstained on its bad predictions, against 31% with no AI. A gap must read as "not assessed", never as "not present".
2. **Citations can make wrong answers more persuasive.** In a preprint with 46 physicians, resistance to an incorrect answer fell from 92% to 34.8% when it appeared supported by a citation. Checking that a passage supports a claim matters more than showing more citations.
3. **The ban on model-made patient predictions is well supported.** Three general models predicted one-year cardiac event rates of 27% to 66% where 11% occurred, and their outputs changed between runs. Numbers should come from tested score code or a quoted source.
4. **Leading products now separate several signals:** source authority, evidence strength, region, assumptions and missing evidence. Most of what is known about them is vendor documentation, not proof of benefit.
5. **Regulation needs a decision by people, not only a feature.** The TGA exemption requires a verifiable basis, and its definition of "recommendation" leaves patient-specific diagnosis and tailored treatment uncertain for MedSwin.

### Corrections to earlier reports

| Earlier statement | Correction |
|---|---|
| No commercial product documents an "insufficient evidence" state | UpToDate Expert AI, ClinicalKey AI, AMBOSS and OpenEvidence all now document one (section 1) |
| Exempt CDSS must be notified to the TGA within 30 working days | Current TGA guidance says **20 working days** ([TGA](https://www.tga.gov.au/resources/guidance/understanding-clinical-decision-support-system-software-regulation)) |
| FDA guidance dated 6 January 2026 | A version issued **29 January 2026** supersedes it, with a minor correction (section 4) |

### How to read the labels

- **Documented:** stated in public material by the vendor or a customer library. It is a claim about behaviour, not evidence that it works.
- **Inferred:** our interpretation.
- **Independent:** a study not presented as vendor material. Preprints are marked.

## 1. Clinical answer products

No product was signed in to or tested.

| Product | Documented behaviour | Lesson for MedSwin (inferred) |
|---|---|---|
| **OpenEvidence** | Grades the evidence behind an answer A to D, plus U for "unable to grade". It scores quality, certainty and relevance, and does not grade questions that do not suit it ([EvidenceGrade](https://www.openevidence.com/evidence-grade)). Calculators run in the conversation and are prefilled from the information given ([guide](https://www.openevidence.com/user-guide/calculators)). | Keep evidence strength separate from "does this passage support this claim". Prefilled inputs need confirmation. |
| **UpToDate Expert AI** | States assumptions, such as adult or not pregnant, links to source topics and suggests follow-ups. Says it is "unable to assist" when content does not support an answer ([overview](https://ai.uptodate.com/docs/user-guide/introduction-to-expert-ai/what-is-expert-ai/), [FAQ](https://ai.uptodate.com/docs/user-guide/introduction-to-expert-ai/frequently-asked-questions/)). | Show assumptions the clinician can correct. |
| **Dyna AI** | A customer library page dated 15 December 2026 lists drug allergies, paediatric or neonatal drugs and drug interactions as unsupported, and says it will not answer from prior training ([NL Health Services](https://nlhealthservices.libguides.com/dynamedexinfo/DynaAI)). DynaMedex labels evidence Level 1 to 3 ([DynaMedex](https://www.dynamedex.com/about)). | Name unsupported tasks and point to the right tool. |
| **ClinicalKey AI** | Moderates its certainty when evidence is limited or conflicting, and says when information is insufficient ([Elsevier](https://www.elsevier.support/clinicalkeyai/answer/how-does-clinicalkey-ai-respond-to-questions-with-limited-or-emerging-research)). | A graded answer and a full gap are different states. |
| **AMBOSS AI Mode** | Highlights differing recommendations and says when it finds no relevant information ([AMBOSS](https://www.amboss.com/us/clinical-ai-mode)). | Show both positions instead of averaging them. |
| **Heidi Evidence** | Labels sources "In region", "Out of region" or "Global", shows a source reliability tier, and previews the excerpt on hover. It warns that labels describe the source, not whether the answer is correct for the patient ([labels](https://support.heidihealth.com/en/articles/16028724-citation-labels-in-heidi-evidence), [guide](https://support.heidihealth.com/en/articles/13191359-get-started-with-heidi-evidence)). | The closest Australian comparator. Region labels are directly useful. |
| **Glass Health** | Splits a differential into Most Likely, Expanded and Can't Miss, with citations ([Glass](https://glass.health/resources/ai-diagnosis)). | MedSwin already has a must-not-miss list. Its clinical review is the gap. |

**Independent evidence on these products**

- A systematic review of 11 OpenEvidence studies found generally relevant answers and fewer fabricated citations than general models. It also found small, varied studies, and that the product often reinforced decisions instead of changing them ([npj Digital Medicine, 2026](https://doi.org/10.1038/s41746-026-03077-4)).
- On 100 real clinician questions, general frontier models were rated above OpenEvidence and UpToDate Expert AI. UpToDate refused 19%, against 1% to 3% for OpenEvidence and the frontier models. Harm and hallucination did not differ significantly ([Nature Medicine, 2026](https://www.nature.com/articles/s41591-026-04431-5)).
- That comparison is disputed. A published response says the benchmarks limit its conclusions ([critique](https://www.nature.com/articles/s41591-026-04638-6)); the authors maintain their main finding ([reply](https://www.nature.com/articles/s41591-026-04637-7)). For these two items we read the opening text and search extract, not the full article.

## 2. Evidence on answers, abstention and reliance

### Retrieval

Eighteen experts made 80,482 annotations on medical retrieval-augmented generation. Only 21.8% of the top 16 passages were relevant, and 31% of queries retrieved none. Conventional retrieval lowered factuality by up to 6.0 points and completeness by up to 5.3. Query reformulation plus an evidence filter beat conventional retrieval for all nine models, though the two strongest models gained nothing over using no retrieval ([arXiv 2511.06738](https://arxiv.org/abs/2511.06738), preprint).

**For MedSwin:** measure retrieval, passage selection and the written answer separately. End accuracy alone hides where the failure is.

### Abstention and graded answers

- With inaccurate AI advice, treatment accuracy fell from 62% to 50%. Hiding the bad advice recovered it only to 55%, and false negatives stayed at 42% against 31% unaided. The rise was concentrated in clinicians new to AI ([arXiv 2508.07617](https://arxiv.org/abs/2508.07617), preprint, online vignettes).
- This tested hidden predictions for three conditions, not written literature answers. It supports care with abstention wording. **It does not prove that graded answers are safer;** no head-to-head trial was found.
- In a safety benchmark, some models refused up to 80% of the "hard" but benign health prompts ([Health-ORSC-Bench](https://aclanthology.org/2026.findings-acl.1177/)). These were prompts near a safety boundary, not typical clinician questions.

**MedSwin baseline:** on the balanced 200, 76 answers were withheld, 59 by the evidence gate. Of the 88 answers with a verdict, 85 were right (`docs/EVALUATION.md`).

### Citations and claim checking

- Between 50% and 90% of responses from seven models were not fully supported by their own sources ([Nature Communications, 2025](https://doi.org/10.1038/s41467-025-58551-6)).
- Perceived citation support raised adoption of correct advice from 34% to 76.9%, but cut resistance to incorrect advice from 92% to 34.8% ([arXiv 2608.00817](https://arxiv.org/abs/2608.00817), preprint).
- Splitting advice into claims linked to guideline passages raised the share of clinicians expressing trust from 26.9% to 66.5% in a trial of 356 ([arXiv 2605.03916](https://arxiv.org/abs/2605.03916), preprint). **The outcome was trust, not accuracy.** Read with the previous study, higher trust without better checking could cause harm.
- VeriFact agreed with clinicians on 93.2% of statements ([NEJM AI](https://doi.org/10.1056/aidbp2500418)). It checked hospital summaries against patient records, so the figure does not transfer to literature answers.

**MedSwin baseline:** MiniCheck removed about 24% of correct yes/no verdicts at a threshold of 0.30. Calibrate it before giving it more authority.

### Automation bias and uncertainty displays

- In a randomised trial of 44 AI-trained physicians, planted errors in the AI advice lowered diagnostic reasoning scores by 14.0 points ([NEJM AI](https://doi.org/10.1056/aioa2501001)). Training alone was not enough.
- An accuracy reminder plus a case-specific confidence signal raised scores by 7.6 points in 72 physicians (95% CI 1.4 to 13.9) ([medRxiv](https://doi.org/10.64898/2026.06.01.26354596), preprint). The signal came from three separate models, so its benefit depends on that signal being good.
- Among 227 physicians, showing uncertainty increased use of advice by 21% to 23%, but did not reliably reduce use of incorrect advice. Physicians found it actionable only when they could tell **why** it was high ([Communications Medicine, 2026](https://doi.org/10.1038/s43856-026-02008-4)).

**For MedSwin:** give the reason for low confidence, such as "small studies" or "renal function missing", and not just a colour or percentage.

### Alert fatigue

- Two meta-analyses put drug-interaction alert overrides at 90% ([2024](https://doi.org/10.1177/14604582241263242)) and 79.8% ([2025 preprint](https://doi.org/10.2196/preprints.88578)). Studies varied widely, and an override is not always a mistake.
- Medication decision support still reduced medication errors, with moderate-certainty evidence, and targeted systems did better ([BMJ Digital Health & AI, 2025](https://doi.org/10.1136/bmjdhai-2025-000083)).

## 3. Prognosis and risk

**Why the model must not produce the number**

- In 903 patients with acute coronary syndrome, three general models predicted event rates of 32%, 66% and 27% in their first run; 11% occurred. None beat traditional scores ([iScience, 2026](https://doi.org/10.1016/j.isci.2026.114644)).
- On MedCalc-Bench, the best model tested, GPT-4, reached 50.9%. Without a worked example, more than half of errors came from not knowing the right equation or rule ([paper and data](https://github.com/ncbi-nlp/MedCalc-Bench)). These are 2024 models, so newer ones may do better.

**What to show instead**

| Situation | Show | Never show |
|---|---|---|
| Validated score, all inputs confirmed | Score, version, inputs, calculation, source, population, time horizon, and an interval if the source publishes one | A model-adjusted risk |
| Score inputs missing | Which inputs are missing | A guessed input or partial score presented as complete |
| Published prognosis only | "In this study population...", with the event rate, interval, follow-up time and differences from the patient | "Your patient has an X% risk" |
| No suitable score or study | "No validated estimate found" | A number from the language model |

- A BMJ paper recommends showing uncertainty with individual risk estimates, such as a 95% interval ([Riley et al., 2025](https://doi.org/10.1136/bmj-2024-080749)). Many published scores do not supply one. Say so, and do not construct one.
- Effective sample size, roughly "how many similar patients inform this estimate", is promising ([Lancet Digital Health, 2025](https://doi.org/10.1016/j.landig.2025.100911)). It normally needs model development data, so it is not a first-release feature.
- GRADE has a method for rating confidence in prognosis evidence for broad patient groups ([BMJ, 2015](https://doi.org/10.1136/bmj.h870)).

**Australian cardiovascular risk**

- The AUS-PREDICT equations showed good internal validity, with C-statistics of 0.70 to 0.75. Their coefficients were not published because of intellectual property restrictions, and use needs a licence from the Heart Foundation ([MJA, 2025](https://www.mja.com.au/journal/2025/223/4/development-and-calibration-2023-australian-cardiovascular-disease-risk)).
- The guideline says there are no empirical data on the calculator's accuracy in First Nations people, and lists factors that may move a patient between categories ([CVD Check](https://www.cvdcheck.org.au/reclassification-factors-other-considerations)). Any link or integration must carry that limitation.
- A draft SMART on FHIR guide exists for launching the official calculator, but is not open source ([draft guide](https://master.dr3cx4g8mtct5.amplifyapp.com/)). Link to or launch the official tool; do not rebuild it.

## 4. Regulation and standards

This is product research, not legal advice.

**TGA.** Guidance updated 10 November 2026 sets five cumulative exemption criteria ([TGA](https://www.tga.gov.au/resources/guidance/understanding-clinical-decision-support-system-software-regulation)).

- The software must show the guidelines, calculations or logic so that a health professional can readily interpret and verify a recommendation in use. An opaque system, including generative AI, qualifies only if enough is displayed to do this.
- **Unresolved risk:** the guidance says a "recommendation" does not include contributing to a diagnosis or tailoring treatment for a particular condition. Elsewhere it says exempt generative AI may list diagnosis or treatment options for review. Where MedSwin's differential and patient-specific answers fall needs regulatory advice.
- Its first exempt example is a sore-throat score that shows its method and references.
- The separate calculator exclusion covers numerical calculators. It does not cover rules-based tools or weighted scores built from text questions, and **every** function in the software must qualify ([TGA](https://www.tga.gov.au/resources/guidance/understanding-calculator-software-exclusion)). Adding a calculator does not exclude MedSwin.

**Privacy.** Under APP 8 and section 16C, an organisation that discloses personal information overseas is generally accountable for the recipient's handling of it, with exceptions ([OAIC](https://www.oaic.gov.au/privacy/australian-privacy-principles/australian-privacy-principles-guidelines/chapter-8-app-8-cross-border-disclosure-of-personal-information)).

- Information is de-identified only when re-identification risk is very low in its context ([OAIC](https://www.oaic.gov.au/privacy/privacy-guidance-for-organisations-and-government-agencies/handling-personal-information/de-identification-and-the-privacy-act)). A list with no names may still identify someone with a rare combination of facts.
- MedSwin's own probe found that identifiers leaked through redaction in all 362 synthetic chart payloads, while the locally extracted fact list had none. Keep the fact list, and assess its re-identification risk formally.

**FDA (a useful design reference if a US market is considered).** Guidance issued 29 January 2026 asks for a plain-language account of the method, its validation and limits, and for missing or unexpected inputs to be shown. It describes enforcement discretion for software that otherwise meets the criteria but gives one clinically appropriate output, including long-term cardiovascular risk. Predicting an event in the next 24 hours is excluded ([FDA](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/clinical-decision-support-software)).

**HL7**

- CDS Hooks cards support `info`, `warning` and `critical`, a source, and coded override reasons ([CDS Hooks 2.0](https://cds-hooks.hl7.org/2.0/)).
- FHIR R4 `RiskAssessment` can hold the method, the inputs used as its basis, and a probability or range ([HL7](https://hl7.org/fhir/R4/riskassessment.html)). It is a good export format for a calculated score. A probability field must stay empty when the score does not publish one.

## 5. Open-source projects

Licences cover code. They do not grant rights to the guidelines, scores or data a project uses.

| Project | Licence | Pattern worth using | Caution |
|---|---|---|---|
| [medimetry](https://github.com/nerdocs/medimetry) | MIT | Pure Python scores, each with its primary source and tests against published tables | New project. States it is not a medical device and has had no clinical validation. WHO growth tables are non-commercial. |
| [medcalcmcp](https://github.com/winninghealth/medcalcmcp) | Apache-2.0 | Broad calculator set for cross-checking results | Verify every formula against its primary source |
| [GuideCite](https://github.com/Mehrdadrahmani/guidecite) | MIT | Resolves each citation to its passage; reports weak results openly | A valid citation link does not prove support. Its evaluation set is synthetic. |
| [clinical-rag-copilot](https://github.com/parikshitg7/clinical-rag-copilot) | MIT | Claims labelled supported, unsupported or not enough information, with at most two rewrites | Its reported fall in hallucination from 82.95% to 8.7% is self-reported |
| [biomed-evidence-agent](https://github.com/AngeloJKwak/biomed-evidence-agent) | MIT | Claims and citations as structured data; a check for whether evidence is sufficient | Small project |
| [MedRAG](https://github.com/Teddy-XiongGZ/MedRAG) | US public domain notice | Retrieval benchmark and baselines | Check each corpus licence |
| [MiniCheck](https://github.com/Liyan06/MiniCheck) | Apache-2.0 | Claim checker already used by MedSwin | Needs local calibration |
| [MedCalc-Bench](https://github.com/ncbi-nlp/MedCalc-Bench) | CC BY-SA 4.0 | Test set for input extraction and calculation | Share-alike terms; use for evaluation only |
| [clinical-decision-support-agent](https://github.com/bshepp/clinical-decision-support-agent) | Apache-2.0 | Offline tests, including simulated outages | Its DDInter interaction data is **non-commercial** |

## 6. Ranked recommendations

**Effort** is the time for a coding agent to write the code and tests, estimated from likely output: **S** about 5 minutes, **M** about 10, **L** about 20. It excludes test runs. A run on the balanced set takes about **2.5 hours** (224 requests at a median of 40 seconds). Clinical, legal and licensing work is done by people and is marked but not estimated.

File areas come from the hazard register, ADRs and evaluation notes. The code itself was not reviewed (section 8).

| # | Adopt | Why | Evidence | MedSwin area | Effort | Risk | Measure of success |
|---|---|---|---|---|---|---|---|
| 1 | **Graded answer states:** supported, limited, sources disagree, not found, search failed. Gaps say "not assessed; this does not mean absent". | Strong evidence is currently withheld with weak, and silence can be read as reassurance | Moderate, indirect | `app/medswin/gate.py`, `abstain.py`, `orchestrator.py`; both answer pages | L + run | Weak answers get through | Fewer than 76 of 200 withheld; accuracy when answered at least 0.85; unanswerable withholding no worse than now |
| 2 | **Hard block on model-made patient risk.** Allow a risk number only from score code or an exact quoted source, labelled as a population figure. | General models overestimated risk and were unstable | Strong for the hazard; the control is untested | `app/safety/grounding.py`, `app/agents/synthesis.py` | M | Blocks legitimate trial results | Zero unsourced patient risk numbers on an adversarial set; published figures still pass |
| 3 | **Claim-to-passage support.** Show the exact excerpt beside each key claim; never show a citation that failed its check. | Apparent support makes errors persuasive | Moderate; mostly preprints | `app/safety/verifier.py`, `grounding.py`; answer pages | M + run | Checker removes correct claims | Citation precision at least 0.95 (now 0.928); report wrongly removed claims |
| 4 | **Small score registry.** Start with one to three scores chosen by clinicians. Code calculates; clinicians confirm inputs; missing inputs stop the score. | Repeatable and verifiable | Strong for code over model arithmetic; benefit depends on the score | New module under `app/medswin/`; FHIR `RiskAssessment` export | M + clinical review | Wrong score, version or population | All published examples match; no score with missing inputs; clinical sign-off on each |
| 5 | **Reader study with planted errors** before release, comparing the current and graded displays | Trust and accuracy can move in opposite directions | Strong rationale from randomised studies | `docs/EVALUATION.md`, `docs/safety/hazard-register.md` | S for materials + clinicians | Small sample misleads | Error detection, missed actions and correct overrides; not trust alone |
| 6 | **Assumptions and missing information** at the top of patient-specific answers, easy to correct | Exposes misread questions; matches FDA advice on missing inputs | Moderate for regulation; low for outcomes | `app/medswin/basis.py`, `app/agents/emr.py` | M | Clutter | At least 95% of planted missing or conflicting facts shown |
| 7 | **Separate evidence strength from claim support,** and give the reason for low confidence | Clinicians act on uncertainty when they know its cause | Moderate | `app/medswin/basis.py`, `gate.py` | M + clinical review | False precision | Agreement with two clinical reviewers on a labelled sample |
| 8 | **Stage-by-stage retrieval evaluation,** then test a relevance filter and query reformulation | Irrelevant passages reduce factuality | Moderate; large preprint | `app/services/medswin/retrieval.py`, `scripts/eval_quality.py` | M + run | Filter drops rare evidence | More relevant passages in the prompt with no loss of gold-document recall |
| 9 | **Track omissions and over-withholding** beside unsafe answers | Current gates can reward excess caution | Moderate | `docs/eval_gates.json`, `scripts/check_eval_gates.py` | S + clinical labels | Pressure to answer too much | Answerable-withheld rate and critical omissions reported for every release |
| 10 | **Australian source labels:** in region, international, date and superseded status | Local applicability is a separate question from evidence quality | Low; vendor practice | `app/medswin/basis.py`, source metadata | M | Wrong or stale label | At least 98% correct on a checked sample; unknown shown as unknown |
| 11 | **Interrupt only for critical alerts,** and review whether overrides were appropriate | Overrides are very common, but the rate alone does not show harm | Moderate | `app/safety/cards.py`, `drug_rules.py`, `app/api/cds.py` | S + clinical review | Important warning becomes passive | No critical alert missed on the test set; override appropriateness sampled |
| 12 | **Regulatory and privacy decision file:** intended purpose, the five TGA criteria by feature, 20-day notice, APP 8 data flow, fact-list re-identification risk | Decides which patient-specific features can be supplied, and how | Strong; primary sources | `docs/adr/`, `docs/safety/` | S for a draft + legal advice | Treating a draft as clearance | Every feature has an owner, a decision and written advice |

**Order of work:** 1, 2, 3 and 9 belong together, because graded answers should not ship without the number block, support checks and omission metrics. Start 12 now, since its outcome may limit 4 and 6.

## 7. Do not adopt

- **A language model's own risk percentage,** including one averaged over several runs.
- **A bare confidence percentage or traffic light.** Use one only if it is calibrated on MedSwin data and gives its reason.
- **Citation count or journal impact factor as a sign that an answer is correct.**
- **AUS-PREDICT coefficients or a rebuilt Australian CVD calculator** without a Heart Foundation licence.
- **DDInter data** in a commercial product without permission.
- **Raw or regex-redacted charts sent to a hosted model.**
- **Blanket refusal of a topic.** State the supported part and name the gap.
- **Unlimited rewrite loops until a checker passes.** They can optimise for the checker; keep a fixed limit.
- **Self-reported results from small repositories** as evidence of clinical performance.

## 8. Limits and items not verified

- **Not found:** a head-to-head trial of graded answers against full withholding in a clinical retrieval system, or patient-outcome evidence for any product's citation, grading or refusal display.
- **Product behaviour was not tested.** Pages may differ by plan, country or release.
- **TGA status of MedSwin is unresolved,** especially the differential and patient-specific answers.
- **Privacy position is unresolved.** The hosted provider's processing locations, retention and contract terms were not checked, nor was the fact list's re-identification risk.
- **MedSwin code was not reviewed.** The mandatory `graphify` command was refused by a shell hook. Only file names were checked, plus one text search of `app/medswin/abstain.py`. Some recommendations may already be partly built, so confirm this and the file placement before starting work.
- **Score formulas in the open-source libraries were not checked** against their primary papers.
- **Several key studies are preprints or vignette studies,** and most were not done in Australia.
