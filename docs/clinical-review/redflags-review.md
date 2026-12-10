# Red-flag checklist: clinical safety review pack

Source: MedSwin must-not-miss checklist (draft, not clinically reviewed). Reviewed flag: False.

Each reminder prompts the clinician to rule a condition out. None states that the patient has it.
For each row record: Accept, Amend (with wording) or Remove, then reviewer name, role and date.

Rules: 17. Reminders: 52.

## rf-chest-pain: chest pain

Fires when every group below matches (any pattern in a group):

- `chest (?:pain|pressure|tightness|discomfort)` | `\bangina\b` | `retrosternal`

| Condition to rule out | Prompt shown | Decision | Amended wording |
|---|---|---|---|
| Acute coronary syndrome | time-critical; ECG and troponin | | |
| Pulmonary embolism | especially with pleuritic pain, tachycardia, hypoxia or risk factors | | |
| Aortic dissection | tearing pain, pulse or blood-pressure differential, wide mediastinum | | |
| Tension pneumothorax | unilateral absent breath sounds, haemodynamic compromise | | |
| Oesophageal rupture | after vomiting or instrumentation | | |
| Pericardial tamponade | hypotension, raised JVP, muffled heart sounds | | |

## rf-dyspnoea: shortness of breath

Fires when every group below matches (any pattern in a group):

- `short(?:ness)? of breath` | `dyspn(?:o)?ea` | `breathless\w*` | `difficulty breathing`

| Condition to rule out | Prompt shown | Decision | Amended wording |
|---|---|---|---|
| Pulmonary embolism | sudden onset, pleuritic pain, risk factors | | |
| Acute coronary syndrome or acute heart failure | orthopnoea, oedema, chest pain | | |
| Tension pneumothorax | unilateral signs, trauma or ventilation | | |
| Anaphylaxis | recent exposure, urticaria, wheeze, hypotension | | |
| Severe asthma or COPD exacerbation | silent chest, exhaustion | | |
| Pneumonia with sepsis | fever, productive cough, hypoxia | | |

## rf-thunderclap: sudden severe headache

Fires when every group below matches (any pattern in a group):

- `headache` | `head pain`
- `thunderclap` | `worst headache` | `sudden(?:ly)? onset` | `sudden severe`

| Condition to rule out | Prompt shown | Decision | Amended wording |
|---|---|---|---|
| Subarachnoid haemorrhage | CT head, then lumbar puncture or CT angiography per local pathway | | |
| Intracerebral haemorrhage | focal deficit, reduced consciousness | | |
| Cerebral venous sinus thrombosis | pregnancy or postpartum, thrombophilia | | |

## rf-meningism: headache with fever or neck stiffness

Fires when every group below matches (any pattern in a group):

- `headache` | `head pain`
- `neck stiffness` | `stiff neck` | `photophobia` | `meningis\w*` | `non-?blanching` | `petechia\w*` | `purpur\w*`

| Condition to rule out | Prompt shown | Decision | Amended wording |
|---|---|---|---|
| Bacterial meningitis | do not delay antibiotics for imaging when suspicion is high | | |
| Meningococcal septicaemia | non-blanching rash, shock | | |
| Herpes simplex encephalitis | altered behaviour, seizures | | |

## rf-gca: headache with visual or jaw symptoms in older adults

Fires when every group below matches (any pattern in a group):

- `headache` | `head pain`
- `jaw claudication` | `visual (?:loss|disturbance)` | `temporal (?:artery|tenderness)` | `scalp tenderness`

| Condition to rule out | Prompt shown | Decision | Amended wording |
|---|---|---|---|
| Giant cell arteritis | urgent ESR/CRP; steroids should not wait for biopsy when suspected | | |

## rf-abdo-pain: abdominal pain

Fires when every group below matches (any pattern in a group):

- `abdominal pain` | `\bbelly pain\b` | `stomach pain` | `epigastric pain` | `flank pain`

| Condition to rule out | Prompt shown | Decision | Amended wording |
|---|---|---|---|
| Ruptured or leaking abdominal aortic aneurysm | older adults, hypotension, pulsatile mass | | |
| Mesenteric ischaemia | pain out of proportion to examination, atrial fibrillation | | |
| Bowel obstruction or perforation | distension, vomiting, peritonism | | |
| Appendicitis | migratory right iliac fossa pain | | |
| Ectopic pregnancy | any person who could be pregnant, with pain or bleeding | | |

## rf-ectopic: pregnancy with pain or bleeding

Fires when every group below matches (any pattern in a group):

- `\bpregnan\w*` | `\bgestation\w*` | `weeks pregnant` | `missed (?:period|menses)`
- `bleeding` | `abdominal pain` | `pelvic pain` | `shoulder tip` | `collapse`

| Condition to rule out | Prompt shown | Decision | Amended wording |
|---|---|---|---|
| Ectopic pregnancy | haemodynamic instability may follow rupture | | |
| Placental abruption | third trimester, painful bleeding, tense uterus | | |
| Miscarriage with haemorrhage | heavy bleeding, tachycardia | | |

## rf-syncope: syncope or collapse

Fires when every group below matches (any pattern in a group):

- `syncop\w*` | `collapse[d]?` | `blackout` | `faint(?:ed|ing)` | `loss of consciousness`

| Condition to rule out | Prompt shown | Decision | Amended wording |
|---|---|---|---|
| Arrhythmia including complete heart block | ECG, exertional or palpitation prodrome | | |
| Pulmonary embolism | dyspnoea, tachycardia, hypoxia | | |
| Acute blood loss, including gastrointestinal bleeding or ruptured aneurysm | pallor, melaena, anticoagulants | | |
| Aortic stenosis or hypertrophic cardiomyopathy | exertional syncope, murmur | | |
| Subarachnoid haemorrhage | headache with collapse | | |

## rf-back-pain: back pain with neurological or systemic features

Fires when every group below matches (any pattern in a group):

- `back pain`
- `saddle` | `urinary retention` | `bladder` | `bowel (?:incontinence|dysfunction)` | `leg weakness` | `bilateral` | `fever` | `cancer` | `intravenous drug` | `immunosuppress\w*`

| Condition to rule out | Prompt shown | Decision | Amended wording |
|---|---|---|---|
| Cauda equina syndrome | saddle anaesthesia, retention, bilateral symptoms; emergency MRI | | |
| Spinal epidural abscess or vertebral infection | fever, injecting drug use, immunosuppression | | |
| Spinal metastasis with cord compression | known cancer, progressive weakness | | |

## rf-leg-swelling: unilateral leg swelling or calf pain

Fires when every group below matches (any pattern in a group):

- `(?:unilateral|one|left|right) (?:leg|calf)` | `calf (?:pain|swelling|tenderness)` | `leg swelling`

| Condition to rule out | Prompt shown | Decision | Amended wording |
|---|---|---|---|
| Deep vein thrombosis | risk factors, immobility, malignancy; with chest symptoms consider pulmonary embolism | | |

## rf-stroke: focal neurological deficit

Fires when every group below matches (any pattern in a group):

- `facial droop` | `face droop` | `slurred speech` | `dysphasia` | `aphasia` | `unilateral weakness` | `hemipar\w*` | `sudden (?:loss of vision|weakness|numbness)` | `arm weakness`

| Condition to rule out | Prompt shown | Decision | Amended wording |
|---|---|---|---|
| Acute stroke or intracerebral haemorrhage | time-critical; establish last-known-well and image urgently | | |
| Hypoglycaemia | check capillary glucose first | | |
| Todd paresis after seizure | witnessed seizure | | |

## rf-dka: vomiting or abdominal pain in a person with diabetes

Fires when every group below matches (any pattern in a group):

- `diabet\w*` | `\bT1DM\b` | `\bT2DM\b` | `insulin`
- `vomit\w*` | `abdominal pain` | `polyuria` | `polydipsia` | `kussmaul` | `fruity`

| Condition to rule out | Prompt shown | Decision | Amended wording |
|---|---|---|---|
| Diabetic ketoacidosis | capillary ketones and venous gas | | |
| Hyperosmolar hyperglycaemic state | older adults, marked dehydration | | |
| Sepsis as the precipitant | look for a source | | |

## rf-confusion: acute confusion or altered mental state

Fires when every group below matches (any pattern in a group):

- `confus\w*` | `altered mental` | `delirium` | `drowsy` | `reduced (?:consciousness|GCS)` | `agitat\w*`

| Condition to rule out | Prompt shown | Decision | Amended wording |
|---|---|---|---|
| Hypoglycaemia | check capillary glucose first | | |
| Sepsis or meningoencephalitis | fever, source, neck stiffness | | |
| Intracranial haemorrhage | head injury, anticoagulants, headache | | |
| Overdose or poisoning | paracetamol and opioids are common; ask and check levels | | |
| Wernicke encephalopathy | alcohol use, malnutrition; give thiamine early | | |

## rf-febrile-immunocompromised: fever in an immunocompromised or neutropenic patient

Fires when every group below matches (any pattern in a group):

- `\bfever\w*` | `\bpyrexi\w*` | `temperature of 3[89]`
- `neutropeni\w*` | `chemotherapy` | `immunosuppress\w*` | `transplant` | `HIV` | `asplen\w*`

| Condition to rule out | Prompt shown | Decision | Amended wording |
|---|---|---|---|
| Neutropenic or overwhelming sepsis | treat as an emergency; local febrile-neutropenia pathway | | |

## rf-red-eye: painful red eye with visual symptoms

Fires when every group below matches (any pattern in a group):

- `red eye` | `eye pain` | `painful eye`
- `vision (?:loss|blur\w*)` | `blurred vision` | `halos` | `visual (?:loss|disturbance)` | `nausea`

| Condition to rule out | Prompt shown | Decision | Amended wording |
|---|---|---|---|
| Acute angle-closure glaucoma | same-day ophthalmology | | |
| Orbital cellulitis or endophthalmitis | fever, proptosis, reduced eye movement | | |

## rf-testicular: acute scrotal or testicular pain

Fires when every group below matches (any pattern in a group):

- `testic\w*` | `scrotal` | `scrotum` | `groin pain`

| Condition to rule out | Prompt shown | Decision | Amended wording |
|---|---|---|---|
| Testicular torsion | surgical emergency; salvage falls after about six hours | | |

## rf-gi-bleed: haematemesis or melaena

Fires when every group below matches (any pattern in a group):

- `haematemesis` | `hematemesis` | `melaena` | `melena` | `vomit\w* blood` | `black (?:tarry )?stools?` | `rectal bleeding`

| Condition to rule out | Prompt shown | Decision | Amended wording |
|---|---|---|---|
| Major upper gastrointestinal haemorrhage | resuscitate; oesophageal varices if liver disease | | |

## Sign-off

Reviewer name and role: 

Date: 

Scope reviewed (all rules, or list): 
