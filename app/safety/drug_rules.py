"""Deterministic drug-drug and drug-allergy rules.

The model never decides these alerts. Each rule pairs two drug classes, as the
ONC expert panel wrote them, and carries its tier and its source:

* ``contraindicated``: the 15 pairs that "should never be co-prescribed"
  (Phansalkar et al., JAMIA 2012;19(5):735-43, Table 2). Pair 8, QT-prolonging
  agents with QT-prolonging agents, is left out because its membership is the
  licensed CredibleMeds list.
* ``interruptive``: the 16 pairs the 2013 panel kept interruptive
  (Phansalkar et al., JAMIA 2013;20(3):489-93, Table 2).
* ``passive``: the 33 pairs the 2013 panel judged safe to show without an
  interruption (same paper, Table 1).

Class members are generic names. The 2012 table lists most members itself.
Where a table names only a class (NSAIDs, statins), the members are the usual
generic names of that class. Names follow Australian usage, with the US name as
an alias (rifampicin and rifampin, pethidine and meperidine).
"""

from __future__ import annotations

import re
from datetime import date
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

ONC_2012 = "Phansalkar 2012 JAMIA 19(5):735-43, Table 2 (ONC high-priority DDI)"
ONC_2013_KEEP = "Phansalkar 2013 JAMIA 20(3):489-93, Table 2 (keep interruptive)"
ONC_2013_PASSIVE = "Phansalkar 2013 JAMIA 20(3):489-93, Table 1 (non-interruptive)"

TIER_ORDER = {"contraindicated": 3, "interruptive": 2, "passive": 1}
TIER_INDICATOR = {"contraindicated": "critical", "interruptive": "warning", "passive": "info"}

# One spelling per drug. Aliases map onto it.
ALIASES: Dict[str, str] = {
    "rifampin": "rifampicin",
    "meperidine": "pethidine",
    "acetaminophen": "paracetamol",
    "glyburide": "glibenclamide",
    "dothiepin": "dosulepin",
    "st johns wort": "st john's wort",
    "st. john's wort": "st john's wort",
    "hypericum": "st john's wort",
    "methylergometrine": "methylergonovine",
    "ergometrine": "ergonovine",
    "aspirin": "aspirin",
    "acetylsalicylic acid": "aspirin",
    "levothyroxine sodium": "levothyroxine",
    "thyroxine": "levothyroxine",
    "cyanocobalamin": "vitamin b12",
    "hydroxocobalamin": "vitamin b12",
    "tocopherol": "vitamin e",
    "folate": "folic acid",
    "salbutamol": "salbutamol",
    "frusemide": "furosemide",
    # Brand names a chart or an answer may use instead of the generic (Australian first).
    "nardil": "phenelzine",
    "parnate": "tranylcypromine",
    "marplan": "isocarboxazid",
    "aurorix": "moclobemide",
    "zocor": "simvastatin",
    "lipex": "simvastatin",
    "lipitor": "atorvastatin",
    "crestor": "rosuvastatin",
    "coumadin": "warfarin",
    "marevan": "warfarin",
    "eliquis": "apixaban",
    "xarelto": "rivaroxaban",
    "pradaxa": "dabigatran",
    "augmentin": "amoxicillin",
    "amoxil": "amoxicillin",
    "tazocin": "piperacillin",
    "staphylex": "flucloxacillin",
    "keflex": "cephalexin",
    "bactrim": "co-trimoxazole",
    "septrin": "co-trimoxazole",
    "cotrimoxazole": "co-trimoxazole",
    "panadol": "paracetamol",
    "somac": "pantoprazole",
    "klacid": "clarithromycin",
    "imigran": "sumatriptan",
    "nurofen": "ibuprofen",
    "endep": "amitriptyline",
    "zoloft": "sertraline",
    "lexapro": "escitalopram",
    "prozac": "fluoxetine",
    "aropax": "paroxetine",
    "efexor": "venlafaxine",
    "cymbalta": "duloxetine",
    "tramal": "tramadol",
    "tegretol": "carbamazepine",
    "diflucan": "fluconazole",
    "coversyl": "perindopril",
    "plavix": "clopidogrel",
    "cordarone": "amiodarone",
    "solone": "prednisolone",
    "voltaren": "diclofenac",
    # PAR-04: abbreviations and brands whose generic is in the rule table. "asa" is read only where
    # _asa_is_drug accepts it, so "ASA class II" (anaesthetic grading) is not aspirin.
    "asa": "aspirin",
    "ultram": "tramadol",
    "mobic": "meloxicam",
    "celebrex": "celecoxib",
    "norvasc": "amlodipine",
    "tritace": "ramipril",
    "zestril": "lisinopril",
    "aldactone": "spironolactone",
    "cipro": "ciprofloxacin",
}

CLASSES: Dict[str, FrozenSet[str]] = {
    "maoi": frozenset({"tranylcypromine", "phenelzine", "isocarboxazid", "procarbazine", "selegiline"}),
    "maoi_triptan": frozenset(
        {"tranylcypromine", "phenelzine", "isocarboxazid", "procarbazine", "selegiline", "moclobemide", "methylene blue"}
    ),
    "amphetamine_derivative": frozenset(
        {
            "dexmethylphenidate", "dextroamphetamine", "dexamfetamine", "methylphenidate", "lisdexamfetamine",
            "methamphetamine", "phendimetrazine", "pseudoephedrine", "amphetamine", "benzphetamine",
            "diethylpropion", "phentermine", "atomoxetine",
        }
    ),
    "atazanavir": frozenset({"atazanavir"}),
    "ppi": frozenset({"omeprazole", "esomeprazole", "lansoprazole", "pantoprazole", "rabeprazole", "dexlansoprazole"}),
    "omeprazole": frozenset({"omeprazole"}),
    "febuxostat": frozenset({"febuxostat"}),
    "thiopurine": frozenset({"azathioprine", "mercaptopurine"}),
    "serotonergic_antidepressant": frozenset(
        {
            "fluoxetine", "paroxetine", "citalopram", "escitalopram", "sertraline", "fluvoxamine", "duloxetine",
            "nefazodone", "desvenlafaxine", "milnacipran", "venlafaxine",
        }
    ),
    "ssri": frozenset({"fluoxetine", "paroxetine", "citalopram", "escitalopram", "sertraline", "fluvoxamine"}),
    "irinotecan": frozenset({"irinotecan"}),
    "strong_cyp3a4_inhibitor": frozenset(
        {
            "ritonavir", "atazanavir", "darunavir", "fosamprenavir", "indinavir", "lopinavir", "nelfinavir",
            "saquinavir", "tipranavir", "amprenavir", "clarithromycin", "erythromycin", "telithromycin",
            "amiodarone", "verapamil", "diltiazem", "ketoconazole", "itraconazole", "fluconazole",
            "voriconazole", "nefazodone", "aprepitant", "cimetidine",
        }
    ),
    "serotonergic_opioid": frozenset({"pethidine", "methadone", "tapentadol", "fentanyl", "tramadol", "dextromethorphan"}),
    "tricyclic": frozenset(
        {
            "amitriptyline", "nortriptyline", "imipramine", "desipramine", "clomipramine", "doxepin",
            "dosulepin", "trimipramine", "protriptyline",
        }
    ),
    "ramelteon": frozenset({"ramelteon"}),
    "cyp1a2_inhibitor_ramelteon": frozenset({"fluvoxamine", "amiodarone", "ticlopidine", "ciprofloxacin"}),
    "strong_cyp3a4_inducer": frozenset(
        {"bosentan", "rifapentine", "carbamazepine", "rifabutin", "rifampicin", "st john's wort"}
    ),
    "protease_inhibitor": frozenset(
        {
            "ritonavir", "amprenavir", "atazanavir", "darunavir", "fosamprenavir", "indinavir", "lopinavir",
            "nelfinavir", "saquinavir", "tipranavir",
        }
    ),
    "simvastatin_lovastatin": frozenset({"simvastatin", "lovastatin"}),
    "cyp3a4_inhibitor_statin": frozenset(
        {
            "ritonavir", "amprenavir", "atazanavir", "darunavir", "fosamprenavir", "indinavir", "lopinavir",
            "nelfinavir", "saquinavir", "tipranavir", "clarithromycin", "erythromycin", "telithromycin",
            "amiodarone", "verapamil", "diltiazem", "ketoconazole", "itraconazole", "fluconazole",
            "voriconazole", "posaconazole", "nefazodone",
        }
    ),
    "cyp3a4_inhibitor_ergot": frozenset(
        {
            "ritonavir", "amprenavir", "atazanavir", "darunavir", "fosamprenavir", "indinavir", "lopinavir",
            "nelfinavir", "saquinavir", "tipranavir", "clarithromycin", "erythromycin", "telithromycin",
            "ketoconazole", "itraconazole", "voriconazole",
        }
    ),
    "ergot": frozenset({"ergotamine", "methylergonovine", "dihydroergotamine", "ergonovine"}),
    "tizanidine": frozenset({"tizanidine"}),
    "cyp1a2_inhibitor_tizanidine": frozenset(
        {"ciprofloxacin", "fluvoxamine", "mexiletine", "propafenone", "zileuton", "amiodarone", "ticlopidine"}
    ),
    "tranylcypromine": frozenset({"tranylcypromine"}),
    "procarbazine": frozenset({"procarbazine"}),
    "triptan": frozenset(
        {"sumatriptan", "zolmitriptan", "rizatriptan", "naratriptan", "eletriptan", "almotriptan", "frovatriptan"}
    ),
    # Classes the 2013 tables name without members.
    "calcium_salt": frozenset({"calcium carbonate", "calcium citrate", "calcium gluconate", "calcium acetate", "calcium"}),
    "oral_quinolone": frozenset({"ciprofloxacin", "levofloxacin", "moxifloxacin", "norfloxacin", "ofloxacin"}),
    "quinolone": frozenset({"ciprofloxacin", "levofloxacin", "moxifloxacin", "norfloxacin", "ofloxacin"}),
    "corticosteroid": frozenset(
        {
            "prednisone", "prednisolone", "methylprednisolone", "dexamethasone", "hydrocortisone",
            "betamethasone", "cortisone", "fludrocortisone", "corticotropin",
        }
    ),
    "oral_corticosteroid": frozenset({"prednisone", "prednisolone", "methylprednisolone", "dexamethasone", "hydrocortisone"}),
    "narcotic_analgesic": frozenset(
        {
            "morphine", "oxycodone", "hydromorphone", "codeine", "fentanyl", "methadone", "tramadol",
            "tapentadol", "pethidine", "buprenorphine",
        }
    ),
    "nsaid": frozenset(
        {
            "ibuprofen", "naproxen", "diclofenac", "indomethacin", "ketorolac", "meloxicam", "celecoxib",
            "piroxicam", "etoricoxib", "mefenamic acid", "ketoprofen", "parecoxib", "sulindac",
        }
    ),
    "ace_inhibitor": frozenset(
        {
            "captopril", "enalapril", "lisinopril", "perindopril", "ramipril", "quinapril", "trandolapril",
            "fosinopril", "benazepril",
        }
    ),
    "potassium_preparation": frozenset({"potassium chloride", "potassium citrate", "potassium bicarbonate", "potassium"}),
    "salicylate": frozenset({"aspirin"}),
    "diltiazem": frozenset({"diltiazem"}),
    "statin": frozenset(
        {"atorvastatin", "simvastatin", "rosuvastatin", "pravastatin", "lovastatin", "fluvastatin", "pitavastatin"}
    ),
    "azole_antifungal": frozenset(
        {"ketoconazole", "itraconazole", "fluconazole", "voriconazole", "posaconazole", "isavuconazole"}
    ),
    "imidazole": frozenset({"ketoconazole", "clotrimazole", "miconazole"}),
    "insulin": frozenset(
        {"insulin", "insulin glargine", "insulin aspart", "insulin lispro", "insulin detemir", "insulin degludec"}
    ),
    "nonselective_beta_blocker": frozenset({"propranolol", "nadolol", "sotalol", "timolol", "pindolol", "carvedilol", "labetalol"}),
    "beta_blocker": frozenset(
        {
            "propranolol", "nadolol", "sotalol", "timolol", "pindolol", "carvedilol", "labetalol",
            "metoprolol", "atenolol", "bisoprolol", "nebivolol",
        }
    ),
    "angiotensin_antagonist": frozenset(
        {"losartan", "valsartan", "irbesartan", "candesartan", "telmisartan", "olmesartan", "eprosartan"}
    ),
    "magnesium_salt": frozenset({"magnesium oxide", "magnesium hydroxide", "magnesium sulfate", "magnesium"}),
    "fibrate": frozenset({"gemfibrozil", "fenofibrate", "bezafibrate"}),
    "potassium_sparing_diuretic": frozenset({"spironolactone", "eplerenone", "amiloride", "triamterene"}),
    "erythromycin": frozenset({"erythromycin"}),
    "colchicine": frozenset({"colchicine"}),
    "niacin": frozenset({"niacin", "nicotinic acid"}),
    "iron_salt": frozenset({"ferrous sulfate", "ferrous fumarate", "ferrous gluconate", "iron"}),
    "thiazide": frozenset({"hydrochlorothiazide", "chlorthalidone", "indapamide", "bendroflumethiazide", "chlorothiazide"}),
    "thyroid_hormone": frozenset({"levothyroxine", "liothyronine"}),
    "macrolide_immunosuppressive": frozenset({"tacrolimus", "sirolimus", "everolimus"}),
    "antacid": frozenset({"aluminium hydroxide", "aluminum hydroxide", "magnesium hydroxide", "calcium carbonate"}),
    "bisphosphonate": frozenset({"alendronate", "risedronate", "ibandronate", "zoledronic acid"}),
    "vitamin_b12": frozenset({"vitamin b12"}),
    "folic_acid": frozenset({"folic acid"}),
    "methotrexate": frozenset({"methotrexate"}),
    "sulfonylurea": frozenset({"gliclazide", "glipizide", "glimepiride", "glibenclamide", "tolbutamide"}),
    "anticoagulant": frozenset(
        {"warfarin", "apixaban", "rivaroxaban", "dabigatran", "edoxaban", "heparin", "enoxaparin", "dalteparin"}
    ),
    "paracetamol": frozenset({"paracetamol"}),
    "benzodiazepine": frozenset(
        {"diazepam", "lorazepam", "alprazolam", "clonazepam", "oxazepam", "temazepam", "midazolam", "nitrazepam"}
    ),
    "vitamin_e": frozenset({"vitamin e"}),
    "zinc_salt": frozenset({"zinc sulfate", "zinc gluconate", "zinc"}),
    "clopidogrel": frozenset({"clopidogrel"}),
    "oral_contraceptive": frozenset({"ethinylestradiol", "ethinyl estradiol", "levonorgestrel", "norethisterone", "drospirenone"}),
    "dihydropyridine": frozenset({"nifedipine", "amlodipine", "felodipine", "lercanidipine", "nimodipine", "lacidipine"}),
    "anticholinesterase": frozenset({"pyridostigmine", "neostigmine", "donepezil", "rivastigmine", "galantamine"}),
}

# Allergen classes for a same-class drug-allergy check. Cross-class
# reactions (a penicillin allergy and a cephalosporin) are not flagged here:
# their risk depends on the side chain, and this table does not hold one.
ALLERGY_CLASSES: Dict[str, FrozenSet[str]] = {
    "penicillin": frozenset(
        {
            "penicillin", "amoxicillin", "ampicillin", "flucloxacillin", "dicloxacillin", "piperacillin",
            "benzylpenicillin", "phenoxymethylpenicillin", "procaine penicillin", "ticarcillin",
        }
    ),
    "cephalosporin": frozenset(
        {"cefalexin", "cephalexin", "cefazolin", "cefuroxime", "ceftriaxone", "cefotaxime", "ceftazidime", "cefepime", "cefaclor"}
    ),
    "sulfonamide_antibiotic": frozenset({"sulfamethoxazole", "trimethoprim-sulfamethoxazole", "co-trimoxazole", "sulfadiazine"}),
    "nsaid": CLASSES["nsaid"] | {"aspirin"},
    "statin": CLASSES["statin"],
    "ace_inhibitor": CLASSES["ace_inhibitor"],
    "opioid": CLASSES["narcotic_analgesic"],
    "macrolide": frozenset({"erythromycin", "clarithromycin", "azithromycin", "roxithromycin"}),
    "quinolone": CLASSES["quinolone"],
}
ALLERGY_CLASS_WORDS: Dict[str, str] = {
    "penicillin": "penicillin",
    "penicillins": "penicillin",
    "beta-lactam": "penicillin",
    "pcn": "penicillin",
    "cephalosporin": "cephalosporin",
    "cephalosporins": "cephalosporin",
    "sulfa": "sulfonamide_antibiotic",
    "sulpha": "sulfonamide_antibiotic",
    "sulfonamide": "sulfonamide_antibiotic",
    "sulfonamides": "sulfonamide_antibiotic",
    "nsaid": "nsaid",
    "nsaids": "nsaid",
    "statin": "statin",
    "statins": "statin",
    "ace inhibitor": "ace_inhibitor",
    "ace inhibitors": "ace_inhibitor",
    "opioid": "opioid",
    "opioids": "opioid",
    "macrolide": "macrolide",
    "macrolides": "macrolide",
    "quinolone": "quinolone",
    "quinolones": "quinolone",
    "fluoroquinolone": "quinolone",
    "fluoroquinolones": "quinolone",
}


@dataclass(frozen=True)
class InteractionRule:
    rule_id: str
    class_a: str
    class_b: str
    tier: str
    source: str
    label: str


def _rule(rule_id: str, a: str, b: str, tier: str, source: str, label: str) -> InteractionRule:
    return InteractionRule(rule_id, a, b, tier, source, label)


RULES: Tuple[InteractionRule, ...] = (
    _rule("onc12-01", "amphetamine_derivative", "maoi", "contraindicated", ONC_2012, "Amphetamine derivatives with MAO inhibitors"),
    _rule("onc12-02", "atazanavir", "ppi", "contraindicated", ONC_2012, "Atazanavir with proton pump inhibitors"),
    _rule("onc12-03", "febuxostat", "thiopurine", "contraindicated", ONC_2012, "Febuxostat with azathioprine or mercaptopurine"),
    _rule("onc12-04", "serotonergic_antidepressant", "maoi", "contraindicated", ONC_2012, "SSRIs or serotonergic antidepressants with MAO inhibitors"),
    _rule("onc12-05", "irinotecan", "strong_cyp3a4_inhibitor", "contraindicated", ONC_2012, "Irinotecan with strong CYP3A4 inhibitors"),
    _rule("onc12-06", "serotonergic_opioid", "maoi", "contraindicated", ONC_2012, "Serotonergic narcotic analgesics with MAO inhibitors"),
    _rule("onc12-07", "tricyclic", "maoi", "contraindicated", ONC_2012, "Tricyclic antidepressants with MAO inhibitors"),
    _rule("onc12-09", "ramelteon", "cyp1a2_inhibitor_ramelteon", "contraindicated", ONC_2012, "Ramelteon with CYP1A2 inhibitors"),
    _rule("onc12-10", "strong_cyp3a4_inducer", "protease_inhibitor", "contraindicated", ONC_2012, "Strong CYP3A4 inducers with protease inhibitors"),
    _rule("onc12-11", "simvastatin_lovastatin", "cyp3a4_inhibitor_statin", "contraindicated", ONC_2012, "Simvastatin or lovastatin with CYP3A4 inhibitors"),
    _rule("onc12-12", "cyp3a4_inhibitor_ergot", "ergot", "contraindicated", ONC_2012, "CYP3A4 inhibitors with ergot alkaloids"),
    _rule("onc12-13", "tizanidine", "cyp1a2_inhibitor_tizanidine", "contraindicated", ONC_2012, "Tizanidine with CYP1A2 inhibitors"),
    _rule("onc12-14", "tranylcypromine", "procarbazine", "contraindicated", ONC_2012, "Tranylcypromine with procarbazine"),
    _rule("onc12-15", "triptan", "maoi_triptan", "contraindicated", ONC_2012, "Triptans with MAO inhibitors"),
    _rule("onc13k-01", "calcium_salt", "oral_quinolone", "interruptive", ONC_2013_KEEP, "Calcium salts with oral quinolones"),
    _rule("onc13k-02", "corticosteroid", "quinolone", "interruptive", ONC_2013_KEEP, "Corticosteroids with quinolones"),
    _rule("onc13k-03", "narcotic_analgesic", "ssri", "interruptive", ONC_2013_KEEP, "Narcotic analgesics with SSRIs"),
    _rule("onc13k-04", "ssri", "nsaid", "interruptive", ONC_2013_KEEP, "SSRIs with NSAIDs"),
    _rule("onc13k-05", "ace_inhibitor", "potassium_preparation", "interruptive", ONC_2013_KEEP, "ACE inhibitors with potassium preparations"),
    _rule("onc13k-06", "ssri", "salicylate", "interruptive", ONC_2013_KEEP, "SSRIs with salicylates"),
    _rule("onc13k-07", "diltiazem", "statin", "interruptive", ONC_2013_KEEP, "Diltiazem with statins"),
    _rule("onc13k-08", "azole_antifungal", "corticosteroid", "interruptive", ONC_2013_KEEP, "Azole antifungals with corticosteroids"),
    _rule("onc13k-09", "insulin", "nonselective_beta_blocker", "interruptive", ONC_2013_KEEP, "Insulin with non-selective beta-blockers"),
    _rule("onc13k-10", "narcotic_analgesic", "diltiazem", "interruptive", ONC_2013_KEEP, "Narcotic analgesics with diltiazem"),
    _rule("onc13k-11", "potassium_preparation", "angiotensin_antagonist", "interruptive", ONC_2013_KEEP, "Potassium preparations with angiotensin receptor antagonists"),
    _rule("onc13k-12", "magnesium_salt", "oral_quinolone", "interruptive", ONC_2013_KEEP, "Oral magnesium salts with oral quinolones"),
    _rule("onc13k-13", "fibrate", "statin", "interruptive", ONC_2013_KEEP, "Fibric acid derivatives with statins"),
    _rule("onc13k-14", "potassium_preparation", "potassium_sparing_diuretic", "interruptive", ONC_2013_KEEP, "Potassium preparations with potassium-sparing diuretics"),
    _rule("onc13k-15", "erythromycin", "protease_inhibitor", "interruptive", ONC_2013_KEEP, "Erythromycin with HIV protease inhibitors"),
    _rule("onc13k-16", "colchicine", "statin", "interruptive", ONC_2013_KEEP, "Colchicine with statins"),
    _rule("onc13p-01", "ace_inhibitor", "salicylate", "passive", ONC_2013_PASSIVE, "ACE inhibitors with salicylates"),
    _rule("onc13p-02", "niacin", "statin", "passive", ONC_2013_PASSIVE, "Niacin with statins"),
    _rule("onc13p-03", "beta_blocker", "ssri", "passive", ONC_2013_PASSIVE, "Beta-blockers with SSRIs"),
    _rule("onc13p-04", "iron_salt", "ppi", "passive", ONC_2013_PASSIVE, "Iron salts with proton pump inhibitors"),
    _rule("onc13p-05", "thiazide", "ace_inhibitor", "passive", ONC_2013_PASSIVE, "Thiazides with ACE inhibitors"),
    _rule("onc13p-06", "thyroid_hormone", "calcium_salt", "passive", ONC_2013_PASSIVE, "Thyroid hormones with calcium salts"),
    _rule("onc13p-07", "thyroid_hormone", "statin", "passive", ONC_2013_PASSIVE, "Thyroid hormones with statins"),
    _rule("onc13p-08", "thiazide", "nsaid", "passive", ONC_2013_PASSIVE, "Thiazides with NSAIDs"),
    _rule("onc13p-09", "beta_blocker", "thyroid_hormone", "passive", ONC_2013_PASSIVE, "Beta-blockers with thyroid hormones"),
    _rule("onc13p-10", "macrolide_immunosuppressive", "corticosteroid", "passive", ONC_2013_PASSIVE, "Macrolide immunosuppressants with corticosteroids"),
    _rule("onc13p-11", "antacid", "oral_corticosteroid", "passive", ONC_2013_PASSIVE, "Antacids with oral corticosteroids"),
    _rule("onc13p-12", "bisphosphonate", "calcium_salt", "passive", ONC_2013_PASSIVE, "Bisphosphonates with calcium salts"),
    _rule("onc13p-13", "vitamin_b12", "omeprazole", "passive", ONC_2013_PASSIVE, "Vitamin B12 with omeprazole"),
    _rule("onc13p-14", "folic_acid", "methotrexate", "passive", ONC_2013_PASSIVE, "Folic acid with methotrexate"),
    _rule("onc13p-15", "sulfonylurea", "ace_inhibitor", "passive", ONC_2013_PASSIVE, "Sulfonylureas with ACE inhibitors"),
    _rule("onc13p-16", "iron_salt", "thyroid_hormone", "passive", ONC_2013_PASSIVE, "Iron salts with thyroid hormones"),
    _rule("onc13p-17", "anticoagulant", "corticosteroid", "passive", ONC_2013_PASSIVE, "Anticoagulants with corticosteroids"),
    _rule("onc13p-18", "anticoagulant", "paracetamol", "passive", ONC_2013_PASSIVE, "Anticoagulants with paracetamol"),
    _rule("onc13p-19", "antacid", "iron_salt", "passive", ONC_2013_PASSIVE, "Antacids with oral iron salts"),
    _rule("onc13p-20", "anticoagulant", "ppi", "passive", ONC_2013_PASSIVE, "Anticoagulants with proton pump inhibitors"),
    _rule("onc13p-21", "ppi", "imidazole", "passive", ONC_2013_PASSIVE, "Proton pump inhibitors with imidazoles"),
    _rule("onc13p-22", "beta_blocker", "calcium_salt", "passive", ONC_2013_PASSIVE, "Beta-blockers with oral calcium salts"),
    _rule("onc13p-23", "ace_inhibitor", "angiotensin_antagonist", "passive", ONC_2013_PASSIVE, "ACE inhibitors with angiotensin receptor antagonists"),
    _rule("onc13p-24", "anticoagulant", "statin", "passive", ONC_2013_PASSIVE, "Anticoagulants with statins"),
    _rule("onc13p-25", "omeprazole", "benzodiazepine", "passive", ONC_2013_PASSIVE, "Omeprazole with benzodiazepines"),
    _rule("onc13p-26", "anticoagulant", "vitamin_e", "passive", ONC_2013_PASSIVE, "Anticoagulants with vitamin E"),
    _rule("onc13p-27", "zinc_salt", "oral_quinolone", "passive", ONC_2013_PASSIVE, "Oral zinc salts with oral quinolones"),
    _rule("onc13p-28", "nsaid", "beta_blocker", "passive", ONC_2013_PASSIVE, "NSAIDs with beta-blockers"),
    _rule("onc13p-29", "clopidogrel", "salicylate", "passive", ONC_2013_PASSIVE, "Clopidogrel with salicylates"),
    _rule("onc13p-30", "oral_contraceptive", "corticosteroid", "passive", ONC_2013_PASSIVE, "Oral contraceptives with corticosteroids"),
    _rule("onc13p-31", "beta_blocker", "dihydropyridine", "passive", ONC_2013_PASSIVE, "Beta-blockers with nifedipine and derivatives"),
    _rule("onc13p-32", "corticosteroid", "anticholinesterase", "passive", ONC_2013_PASSIVE, "Corticosteroids with anticholinesterases"),
    _rule("onc13p-33", "ace_inhibitor", "nsaid", "passive", ONC_2013_PASSIVE, "ACE inhibitors with NSAIDs"),
)


@dataclass(frozen=True)
class MedicationAlert:
    """One deterministic alert. ``drugs`` are the two names that matched."""

    kind: str  # "interaction" or "allergy"
    rule_id: str
    tier: str
    indicator: str
    drugs: Tuple[str, str]
    label: str
    source: str

    def as_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "rule_id": self.rule_id,
            "tier": self.tier,
            "indicator": self.indicator,
            "drugs": list(self.drugs),
            "label": self.label,
            "source": self.source,
        }


def _all_names() -> List[str]:
    names = set(ALIASES)
    for members in list(CLASSES.values()) + list(ALLERGY_CLASSES.values()):
        names.update(members)
    # Longest first, so "calcium carbonate" wins over "calcium".
    return sorted(names, key=lambda name: (-len(name), name))


_NAMES = _all_names()
_NAME_PATTERN = re.compile(
    r"(?<![a-z0-9])(" + "|".join(re.escape(name) for name in _NAMES if name != "asa") + r")(?![a-z0-9])"
)
# "ASA" is read as aspirin in a medicine line, but "ASA class II" and "ASA 3" are anaesthetic grades.
_ASA_TOKEN = re.compile(r"(?<![a-z0-9])asa(?![a-z0-9])")
_ASA_GRADE = re.compile(
    r"\s*(?:(?i:class|grade|status|physical)\b|(?i:[IVX]{1,4})\b|[1-6]\b(?!\s*(?i:mg|g|mcg|tabs?|tablets?|dai\w*|daily|bd|od|nocte|mane|tds)))"
)
_ASA_DOSE = re.compile(r"\s*\d")


def _asa_is_drug(raw: str, lowered: str, start: int, end: int, skip_negated: bool) -> bool:
    """Whether the "asa" at ``start`` is aspirin. Capitals or a dose in a medicine line; any case in an allergy."""
    if _ASA_GRADE.match(raw, end):
        return False
    if not skip_negated or raw[start:end] == "ASA":
        return True
    return bool(_ASA_DOSE.match(lowered, end))


_NEGATION = re.compile(
    r"\b(no|not|never|stop|stopped|stopping|cease|ceased|discontinue|discontinued|held|hold|avoid|avoided|"
    r"without|allergy|allergic|allergies|intolerant|intolerance|declined|instead of|rather than|switch from|"
    r"switching from|switched from|contraindicated)\b[^.;\n]{0,40}$"
)
# "but", "however", "although", "whereas" end a negation: "not on warfarin but takes aspirin" keeps aspirin.
# A break followed by a proposal ("avoid simvastatin but start atorvastatin") keeps the negation.
_NEGATION_BREAK = re.compile(r"\b(?:but|however|although|whereas)\b")
_PROPOSAL_AFTER = re.compile(
    r"\s*(?:(?:now|also|will|should|can|may|to)\s+)*(?:start|starting|begin|commence|initiate|give|prescribe|consider|add|use|switch)\b"
)
# Family history ends at "and", "on" or "taking": "FHx of stroke and taking aspirin" is the patient's aspirin.
_FAMILY_HEAD = re.compile(r"\b(?:family history|fhx)\b(?:(?!\band\b|\bon\b|\btak\w*)[^.;,\n])*$", re.IGNORECASE)
# "rash with X", "angioedema from X", "severe reaction to X", "adverse reaction: X": X is the reaction's drug.
_REACTION_STEM = (
    r"\b(?:(?:severe|adverse|serious)\s+reaction\s+(?:to|with)|(?:severe|adverse|serious)\s+reaction\s*:"
    r"|(?:angioedema|hives|rash|urticaria)\s+(?:from|with|after|to))\s+"
)
# The forms added to the plain "Allergies: ..." line take only the allergen list, never the rest of the
# clause. "anaphylaxis to latex, phenelzine" is ambiguous, so phenelzine is warned on as an allergen and
# also stays a current drug: only an "and"/"or" list takes a name out of the current drugs.
_ITEM = r"(?!(?:taking|takes|using|on|and|or)\b)[\w-]+"
_QUALIFIERS = r"(?:(?:iv|intravenous|oral|both|all|the|and|or)\s+)*"
_REACTION = (
    r"\b(?:(?:anaphylaxis|anaphylactic(?:\s+reaction)?)\s+(?:to|after)|hypersensitivity\s+to|allergic\s+reaction\s+to"
    r"|intoleran(?:t|ce)\s+of|reaction\s+to(?=\s+[\w-]+\s*:\s*(?:anaphyla|angio|rash|hives|urticaria)))\s+"
)
_REACTION_TO = re.compile(rf"{_REACTION}{_QUALIFIERS}(?:(?:{_ITEM}\s*,\s*)*{_ITEM}\s*(?:/|&|\band\b|\bor\b)\s*)?$")
_ALLERGY_WORD = r"(?:(?:not|no(?:\s+known)?(?:\s+[\w-]+)?)\s+)?\b(?:allerg\w*|anaphyla\w*|hypersensitivity)\b"
# Words that look like a negation but leave the drug in use or proposed.
_NOT_A_NEGATION = re.compile(
    # "not allergic to latex, taking X": what follows is current treatment, not the allergen.
    # "not allergic to penicillin, phenelzine": the denial covers what stands before the first comma.
    # A later name may be a medicine the patient takes, and an extra alert is safer than a missed one.
    r"\b(?:not\s+allergic\s+to|no\s+(?:known\s+)?(?:allergy|allergies|reaction)\s+to)\b[^,.;\n]*,"
    # "Allergies: aspirin, Zocor": the same for a recorded list (owner, 2027-01-01). A later name stays an
    # allergen too, which the allergy reader decides on its own.
    r"|\b(?:allerg(?:y|ies)\s*(?::|\bto\b)|allergic\s+to\b)[^,.;\n]*,"
    rf"|{_ALLERGY_WORD}[^.;\n]*?(?<!\bnot )(?<!\bstopped )(?<!\bceased )(?=\b(?:taking|takes|using|uses|receiving|on|medications?|meds|continue[sd]?|continuing)\b)"
    # "anaphylaxis to penicillin, start X": X is proposed, and must reach the allergy rule.
    rf"|{_ALLERGY_WORD}[^.;\n]*?(?:[,:—–]|\b(?:so|then|and|but)\b)\s*(?:(?:so|then|please|you\s+(?:can|may|should))\s+)*"
    r"(?=(?:start|give|prescribe|commence|initiate|use|add|continue)\b)"
    r"|\b(?:never|do not|don't|should not)\s+(?:stop|cease|discontinue)\b"
    r"|\bswitch(?:ed|ing)?\s+from\b[^.;\n]*?\bto\b"
)


# "doesn't take X", "denies taking X": narrow, so "doesn't smoke, takes X" keeps X.
_NOT_TAKING = re.compile(
    r"(?:\b(?:doesn't|does\s+not|don't|isn't|is\s+not)\s+(?:currently\s+)?(?:take|takes|taking|use|using|on)\b"
    r"|\bdenies\s+(?:taking|using|use\s+of)\b)[^.;,\n]{0,25}$"
)
# Where an allergy line turns into the medication list: "allergic to penicillin, continue X".
_TREATMENT_CUE = re.compile(
    r"\s*(?:\b(?:taking|takes)\b|,\s*(?:(?:and|is)\s+)?(?:currently\s+)?(?:on|continu\w+|medications?|meds)\b)", re.IGNORECASE
)


# "warfarin was stopped", "tranylcypromine was ceased in January 2025": the drug is named first and
# the clause then says it is no longer taken. "has not been restarted" is not a stop word.
_STOPPED_AFTER = re.compile(
    r"^\s*\(?\s*(?:was|were|has\s+been|had\s+been|is|are|now)?\s*"
    r"(?:stopped|ceased|discontinued|withdrawn|held|on\s+hold|no\s+longer\s+(?:taking|taken|used|prescribed))\b"
)


# A drug stopped within this many days still counts as current: interactions outlast the last dose
# (MAO inhibitors for two weeks, fluoxetine for five). The rule reads only a date the chart states.
RECENT_STOP_DAYS = 30
_STOP_WORDS = re.compile(r"\b(?:stop(?:ped|ping)?|cease[ds]?|discontinued?|withdrawn|held|on\s+hold|no\s+longer)\b")
_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"], 1)}
_AGO = re.compile(r"\b(\d{1,3})\s*(day|week|month)s?\s+ago\b")
_LAST = re.compile(r"\b(yesterday|today|this\s+(?:week|morning)|last\s+(?:night|week|fortnight|month))\b")
_MONTH_YEAR = re.compile(r"\b(" + "|".join(_MONTHS) + r")\s+(\d{4})\b")


def _stopped_recently(window: str, today: date) -> bool:
    """Whether a date the text gives for a stop is within RECENT_STOP_DAYS of today. Undated is not recent."""
    days: Optional[float] = None
    found = _AGO.search(window)
    if found:
        days = int(found.group(1)) * {"day": 1, "week": 7, "month": 30}[found.group(2)]
    elif _LAST.search(window):
        word = _LAST.search(window).group(1)  # type: ignore[union-attr]
        days = 0 if word in ("yesterday", "today") or word.startswith("this") or word == "last night" else 14 if "fortnight" in word else 7 if "week" in word else 30
    else:
        found = _MONTH_YEAR.search(window)
        if found:
            year, month = int(found.group(2)), _MONTHS[found.group(1)]
            end = date(year + month // 12, month % 12 + 1, 1)  # the first day after that month
            days = max(0, (today - end).days)
    return days is not None and days <= RECENT_STOP_DAYS


# "penicillin allergy", "amoxicillin-intolerant": the drug is what the patient reacts to, not one being taken.
_REACTION_VERB = r"\s+(?:causes|caused)\s+(?:(?:her|his|their)\s+)?(?:anaphylaxis|angio-?o?edema)\b(?!\s+in\b)"
# "Penicillin: anaphylaxis", "sulfa: rash": the drug before the colon is the reaction's drug (allergy side only).
_REACTION_WORD = r"(?:anaphyla\w*|angio-?oedema|angioedema|hives|rash|urticaria)\b"
_ALLERGEN_AFTER = re.compile(rf"^(?:[\s-]+(?:allerg|intoleran|hypersensitivity|anaphylaxis)|{_REACTION_VERB})")
# "doxycycline in place of amoxicillin": the replaced drug is not proposed. It may still be a current drug.
_REPLACED = re.compile(r"\b(?:in place of|alternatives? to|substitutes? for|replacement for|replac(?:e|es|ing))\s+(?:an?\s+|the\s+|oral\s+)?$")


def canonical(name: str) -> str:
    key = " ".join(str(name or "").lower().replace("’", "'").split())
    return ALIASES.get(key, key)


# Bare element names read as lab values in free text ("serum potassium 5.8").
# They count only in structured medication resources.
_BARE_ELEMENTS = frozenset({"calcium", "potassium", "iron", "zinc", "magnesium"})


def find_drugs(
    text: str, *, skip_negated: bool = True, structured: bool = False, proposing: bool = False, today: Optional[date] = None
) -> List[str]:
    """Return canonical drug names named in ``text``, in order of first mention.

    A mention that follows a negation or an allergy word in the same clause is
    skipped when ``skip_negated`` is true: "stopped warfarin" is not a current
    drug, and "avoid simvastatin" is not a recommendation. A drug the text says
    was stopped within the last RECENT_STOP_DAYS days ("stopped phenelzine 10
    days ago", "ceased fluoxetine in December 2026") is kept, because its
    interactions outlast the last dose. A drug named as an allergen is skipped
    with the negated ones, and ``proposing`` also skips a drug being replaced.
    """
    lowered = str(text or "").lower().replace("’", "'")
    raw = str(text or "").replace("’", "'")
    if len(raw) != len(lowered):  # lower() changed the length: no capitals to read
        raw = lowered
    today = today or date.today()
    found: List[str] = []
    # Only up to the first comma: what follows it may be a current drug.
    excepted = [
        (hit.start(1), hit.start(1) + len(hit.group(1).split(",")[0])) for hit in _ALLERGY_EXCEPT.finditer(lowered)
    ]
    hits = [(match.start(), match.end(), match.group(1)) for match in _NAME_PATTERN.finditer(lowered)]
    hits += [
        (match.start(), match.end(), "asa")
        for match in _ASA_TOKEN.finditer(lowered)
        if _asa_is_drug(raw, lowered, match.start(), match.end(), skip_negated)
    ]
    for start, end, word in sorted(hits):
        if skip_negated and (
            _ALLERGEN_AFTER.match(lowered[end:end + 60])
            or any(low <= start < high for low, high in excepted)
        ):
            continue
        if proposing and _REPLACED.search(lowered[max(0, start - 40):start]):
            continue
        if skip_negated:
            clause_start = max(lowered.rfind(".", 0, start), lowered.rfind(";", 0, start), lowered.rfind("\n", 0, start))
            # Bounded: a long list in one sentence would otherwise be rescanned for every drug in it.
            clause = lowered[max(clause_start + 1, start - 300): start]
            cut = 0
            for brk in _NEGATION_BREAK.finditer(clause):
                if not _PROPOSAL_AFTER.match(clause[brk.end():]):
                    cut = brk.end()
            head = _NOT_A_NEGATION.sub(" ", clause[cut:])
            window = head + " " + lowered[end:end + 60]
            if _RELATIVE_MEDICINE.search(head) or _FAMILY_HEAD.search(head):
                continue
            if (_NEGATION.search(head) or _REACTION_TO.search(head) or _NOT_TAKING.search(head)) and not (_STOP_WORDS.search(head) and _stopped_recently(window, today)):
                continue
            if _STOPPED_AFTER.match(lowered[end:end + 60]) and not _stopped_recently(window, today):
                continue
        name = canonical(word)
        if not structured and name in _BARE_ELEMENTS:
            continue
        if name not in found:
            found.append(name)
    return found


def _classes_of(drug: str) -> List[str]:
    return [name for name, members in CLASSES.items() if drug in members]


def check_interactions(
    current: Iterable[str],
    proposed: Optional[Iterable[str]] = None,
) -> List[MedicationAlert]:
    """Return the highest-tier rule for each pair of different drugs.

    With ``proposed``, only pairs that include a proposed drug are checked, so
    two long-standing chart drugs do not re-alert on every request. Without it,
    every pair in ``current`` is checked.
    """
    current_set = [canonical(item) for item in current if item]
    proposed_set = [canonical(item) for item in proposed or [] if item]
    pool = list(dict.fromkeys(current_set + proposed_set))
    proposed_only = set(proposed_set) if proposed is not None else None
    best: Dict[Tuple[str, str], MedicationAlert] = {}
    for i, first in enumerate(pool):
        for second in pool[i + 1:]:
            if first == second:
                continue
            if proposed_only is not None and first not in proposed_only and second not in proposed_only:
                continue
            first_classes = set(_classes_of(first))
            second_classes = set(_classes_of(second))
            for rule in RULES:
                forward = rule.class_a in first_classes and rule.class_b in second_classes
                backward = rule.class_b in first_classes and rule.class_a in second_classes
                if not (forward or backward):
                    continue
                key = tuple(sorted((first, second)))
                alert = MedicationAlert(
                    kind="interaction",
                    rule_id=rule.rule_id,
                    tier=rule.tier,
                    indicator=TIER_INDICATOR[rule.tier],
                    drugs=key,  # type: ignore[arg-type]
                    label=rule.label,
                    source=rule.source,
                )
                held = best.get(key)
                if held is None or TIER_ORDER[alert.tier] > TIER_ORDER[held.tier]:
                    best[key] = alert
    return sorted(best.values(), key=lambda item: (-TIER_ORDER[item.tier], item.rule_id, item.drugs))


def allergy_classes(allergies: Iterable[str]) -> List[Tuple[str, str]]:
    """Map allergy text to (allergen, allergen class) pairs."""
    out: List[Tuple[str, str]] = []
    for raw in allergies:
        text = " ".join(str(raw or "").lower().split())
        if not text:
            continue
        for word, klass in ALLERGY_CLASS_WORDS.items():
            if re.search(rf"(?<![a-z]){re.escape(word)}(?![a-z])", text):
                out.append((word, klass))
        for drug in find_drugs(text, skip_negated=False):
            for klass, members in ALLERGY_CLASSES.items():
                if drug in members:
                    out.append((drug, klass))
    return list(dict.fromkeys(out))


def _tolerance_cut(text: str) -> str:
    """A recorded allergy text without the drugs it says are tolerated. Only those words are removed,
    and only when nothing suggests harm: an extra alert is safer than a missed allergen."""
    text = str(text or "")
    for pattern in _TOLERATED_FORMS:
        position = 0
        while match := pattern.search(text, position):
            before = _CLAUSE_EDGE.split(text[: match.start()])[-1]
            after = _NEXT_DRUG.split(text[match.end():])[0]
            if _NEGATED_BEFORE.search(before) or _HARM.search(_NO_REACTION.sub(" ", before + " " + after)):
                position = match.end()
                continue
            text = text[: match.start()] + " " + text[match.end():]
            position = match.start()
    return _DANGLING.sub("", " ".join(text.split()))


def _allergy_phrase(text: str) -> str:
    """The allergen phrase up to any treatment cue or exception, without what was tolerated:
    "penicillin but tolerated cefazolin" is "penicillin"."""
    head = _ALLERGY_EXCEPTION.split(_tolerance_cut(_TREATMENT_CUE.split(str(text or ""))[0]))[0]
    return head.strip().rstrip(",/&").strip()


def _names_drug(phrase: str, drug: str) -> bool:
    """Whether ``drug`` appears as a whole word in an allergy phrase, whether or not the rule table knows it."""
    if drug in _BARE_ELEMENTS:
        return False
    return re.search(rf"(?<![a-z0-9]){re.escape(drug)}(?![a-z0-9])", phrase) is not None


def check_allergies(allergies: Iterable[str], drugs: Iterable[str]) -> List[MedicationAlert]:
    """Flag a drug that belongs to the same class as a recorded allergen, or is itself a recorded allergen."""
    alerts: List[MedicationAlert] = []
    seen = set()
    # PAR-16: a tolerated drug is not an allergen, here as in chart_allergies.
    allergies = [_tolerance_cut(raw) for raw in allergies]
    pairs = allergy_classes(allergies)
    # PAR-14: any drug the allergy text names is an allergen, whatever its class. The name can be outside the table.
    phrases = [" ".join(str(raw or "").lower().split()) for raw in allergies]
    named = {name for phrase in phrases for name in find_drugs(phrase, skip_negated=False)}
    for drug in (canonical(item) for item in drugs if item):
        for allergen, klass in pairs:
            if drug in ALLERGY_CLASSES.get(klass, frozenset()) or drug == allergen:
                key = (allergen, drug)
                if key in seen:
                    continue
                seen.add(key)
                alerts.append(
                    MedicationAlert(
                        kind="allergy",
                        rule_id=f"allergy-{klass}",
                        tier="contraindicated",
                        indicator="critical",
                        drugs=(allergen, drug),
                        label=f"{drug} belongs to the same class as the recorded {allergen} allergy",
                        source="Recorded allergy, same drug class",
                    )
                )
        if (drug in named or any(_names_drug(phrase, drug) for phrase in phrases)) and (drug, drug) not in seen:
            seen.add((drug, drug))
            alerts.append(
                MedicationAlert(
                    kind="allergy",
                    rule_id="allergy-same_drug",
                    tier="contraindicated",
                    indicator="critical",
                    drugs=(drug, drug),
                    label=f"{drug} is the recorded {drug} allergy",
                    source="Recorded allergy, same drug",
                )
            )
    return alerts


_ALLERGENS = "|".join(re.escape(w) for w in sorted({*ALLERGY_CLASS_WORDS, *_NAMES}, key=lambda w: (-len(w), w)))
# PAR-16: wording that says a drug is tolerated. Drugs are joined by "and" or "or" only: after a comma
# the next drug may be a further allergen.
_DRUG_RUN = rf"(?:(?:{_ALLERGENS})\b(?:\s*(?:/|&|\band\b|\bor\b)\s*(?:{_ALLERGENS})\b)*)"
_AFTER_TOLERATED = (
    r"(?=\s*(?:$|[,;.()]|(?:well|fine|safely|uneventfully|without|with\s+no|no\s+(?:issue|problem|reaction)s?"
    r"|previously|before|since|after|and|or|but|in\s+\d{4})\b))"
)
_SAFELY = (
    r"(?:uneventfully|safely|without(?:\s+any)?\s+(?:issue|problem|reaction|incident|difficulty)s?"
    r"|with\s+no\s+(?:issue|problem|reaction)s?|(?:and\s+)?tolerated(?:\s+(?:it\s+)?well)?|fine)"
)
_TOLERATED_FORMS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        # "tolerated cefazolin", "takes cefazolin", "can take cefazolin"
        rf"\b(?:tolerat(?:ed|es|ing)|takes|taking|can\s+(?:take|have)|safe\s+to\s+(?:take|give))\s+{_DRUG_RUN}{_AFTER_TOLERATED}",
        # "has had cefazolin without any problem": bare "had" or "given" may be how the reaction began.
        rf"\b(?:has\s+had|have\s+had|had\s+had|received|given|taken)\s+{_DRUG_RUN}\s+{_SAFELY}",
        # "cefazolin - tolerated well", "cephalosporins are fine", "cefazolin was given uneventfully"
        rf"\b{_DRUG_RUN}\s*(?:[:(\-–]\s*)?(?:(?:was|is|are|were|has\s+been|have\s+been)\s+)?(?:(?:given|taken|used)\s+)?"
        rf"(?:well[\s-]+)?(?:tolerated(?!\s+(?:{_ALLERGENS})\b)|uneventfully|safely|safe\b|fine\b|okay\b|ok\b)",
        # "not allergic to cefazolin", "no reaction to cefazolin"
        rf"\b(?:not\s+allergic\s+to|no\s+(?:known\s+)?(?:allergy|reaction)\s+to)\s+{_DRUG_RUN}",
    )
)
_CLAUSE_EDGE = re.compile(r"[,.;()]|\b(?:but|however|although)\b", re.IGNORECASE)
_NEXT_DRUG = re.compile(rf"\b(?:{_ALLERGENS})\b", re.IGNORECASE)
_NEGATED_BEFORE = re.compile(r"(?:\b(?:not|never|cannot|unable|failed|poorly)\b|n't\b)[^,.;]{0,20}$", re.IGNORECASE)
_NO_REACTION = re.compile(
    r"\b(?:no|without(?:\s+any)?)\s+(?:known\s+)?(?:reaction|allergy|issue|problem|incident|difficulty)s?\b|\bnot\s+allergic\b",
    re.IGNORECASE,
)
_HARM = re.compile(
    r"\b(?:anaphyla\w*|angio[- ]?o?edema|rash|hives|urticaria|swelling|swollen|wheez\w*|itch\w*|vomit\w*|nausea\w*|diarrh\w*"
    r"|headache\w*|dizz\w*|reaction|allerg\w*|intoleran\w*|develop\w*|caus\w*|became|resulted|led\s+to|stopped)\b",
    re.IGNORECASE,
)
_DANGLING = re.compile(r"^[\s,;:\-–]+|(?:[\s,;:\-–(]|\b(?:but|however|although|and|or)\b)+$", re.IGNORECASE)
# "Allergies: penicillin", "allergic to penicillin", "allergy penicillin". Free text after "allergy"
# is read only behind "to" or a colon, so "allergy means amoxicillin should not be used" records nothing.
_ALLERGY_LINE = re.compile(
    r"(?:(?:allerg(?:y|ies|ic)|intoleran(?:t|ce))(?:\s+to\b|\s+includ(?:e|es|ing)\b|\s*[:\-])"
    rf"|allerg(?:y|ies|ic)(?=\s+(?:{_ALLERGENS})\b))\s*([^.;?\n]+)",
    re.IGNORECASE,
)
# The first allergen may be any word; more follow only if they are known allergens, so a list stops at
# "taking", "later ruled out" and the like.
_ALLERGEN_LIST = rf"{_ITEM}(?:\s*(?:,|/|&|\band\b|\bor\b)\s*(?:(?:and|or)\s+)?(?:{_ALLERGENS})\b)*"
_ALLERGY_REACTION = re.compile(rf"{_REACTION}{_QUALIFIERS}({_ALLERGEN_LIST})", re.IGNORECASE)
# "penicillin allergy", "penicillin-allergic".
_ALLERGEN_FIRST = re.compile(
    rf"(?<![a-z0-9])({_ALLERGENS})(?:[\s-]+(?:allerg(?:y|ies|ic)|intoleran(?:t|ce)|hypersensitivity|anaphylaxis)\b"
    rf"|\s*[:\-]\s*{_REACTION_WORD}|{_REACTION_VERB})",
    re.IGNORECASE,
)
# PAR-15: "severe reaction to sulfa drugs", "angioedema from lisinopril", "adverse reaction: penicillin (rash)".
# Only a known drug or allergen class word is read after the phrase, so "rash care" records nothing.
_KNOWN_ALLERGEN_LIST = rf"(?:{_ALLERGENS})\b(?:\s*(?:,|/|&|\band\b|\bor\b)\s*(?:(?:and|or)\s+)?(?:{_ALLERGENS})\b)*"
_REACTION_ALLERGY = re.compile(rf"{_REACTION_STEM}{_QUALIFIERS}({_KNOWN_ALLERGEN_LIST})", re.IGNORECASE)
_ALLERGY_EXCEPTION = re.compile(r"\bexcept\b", re.IGNORECASE)
# "NKDA except penicillin", "Allergies: none apart from sulfa": the exception is an allergy.
_ALLERGY_EXCEPT = re.compile(
    r"(?:\bnkda\b|\bno\s+known(?:\s+drug)?\s+allerg(?:y|ies)\b|\ballerg(?:y|ies)\s*[:\-]\s*(?:nil|none)\b)"
    rf"[\s,]*(?:except|apart\s+from|other\s+than|besides|but)\s+(?:for\s+)?{_QUALIFIERS}({_ALLERGEN_LIST})",
    re.IGNORECASE,
)
# A question about allergy itself is not a statement that this patient has one.
_ABOUT_ALLERGY = re.compile(
    r"^\s*(?:how\s+(?:should|is|can|do(?:es)?\s+(?:you|we|one))(?:\s+(?:we|you|i|one))?"
    r"(?:\s+(?:assess|test(?:\s+for)?|diagnose|confirm|evaluate|delabel))?"
    r"|what\s+(?:counts\s+as|is|defines))\s+(?:an?\s+)?$",
    re.IGNORECASE,
)
_ALLERGY_DENIED = re.compile(r"\b(?:no|not|never|denies|without)\b[^.;,?\n]{0,30}$", re.IGNORECASE)


# People a chart mentions whose conditions and allergies are not the patient's.
KIN = (
    r"(?:mother|father|mum|mom|dad|maternal|paternal|sister|brother|sibling|parent|son|daughter"
    r"|grandmother|grandfather|aunt|uncle|wife|husband|partner|spouse|cousin|nephew|niece"
    r"|flatmate|roommate|friend|twin(?!\s+(?:pregnancy|gestation)))"
)
# A relative's medicine is not the patient's: "Mother takes warfarin", "Her father reacted to penicillin".
# Only a relative who is the subject of the verb; "lives with her partner and takes warfarin" keeps warfarin.
_RELATIVE_MEDICINE = re.compile(
    rf"\b{KIN}(?:'s)?\s+(?:(?:has|had|have|is|was|are|were|takes?|taking|uses?|using|on|reacted|to|with|a|an|history|of|hx|"
    r"use|usage|currently|now|still|been|being|given|prescribed|recently)\s+){0,6}$",
    re.IGNORECASE,
)
_RELATIVE_ALLERGY = re.compile(
    rf"\b(?:family history|fhx)\b|\b{KIN}(?:'s)?\s*:?\s+(?:(?:has|had|with|is)\s+)?(?:an?\s+)?$",
    re.IGNORECASE,
)
# Only when it is the allergy that is ruled out: "penicillin allergy, PE ruled out" keeps the allergy.
_RULED_OUT_BEFORE = re.compile(r"\b(?:ruled out|excluded|refuted)\s+(?:an?\s+)?$", re.IGNORECASE)
_RULED_OUT_AFTER = re.compile(
    r"[\s,(:-]*(?:allerg(?:y|ies)[\s,(:-]*)?(?:(?:was|has been|is|now|since|subsequently|later)\s+)*(?:ruled out|excluded|refuted)\b", re.IGNORECASE
)
# A yes/no question about the allergy records nothing; "a patient with a penicillin allergy" still does.
_YES_NO = re.compile(r"\s*(?:does|do|did|is|are|was|could|can|might|would|has|have|any)\b", re.IGNORECASE)
_GIVEN_ALLERGY = re.compile(r"\b(?:with|given)\b", re.IGNORECASE)


def _not_the_patients_allergy(source: str, match: re.Match[str]) -> bool:
    """A denial, a relative's allergy, one that was ruled out, or a question asking whether there is one."""
    before = re.split(r"[.;!?\n]", source[: match.start()])[-1]
    after = re.match(r"[^.;!?\n]*[?]?", source[match.end():]).group()
    if _ALLERGY_DENIED.search(source[: match.start()]) or _RELATIVE_ALLERGY.search(before):
        return True
    if _RULED_OUT_BEFORE.search(before) or _RULED_OUT_AFTER.match(after):
        return True
    if after.endswith("?") and _ABOUT_ALLERGY.match(before):
        return True
    return after.endswith("?") and bool(_YES_NO.match(before + match.group())) and not _GIVEN_ALLERGY.search(before)


def chart_allergies(text: str) -> List[str]:
    """Read allergy phrases from chart or question text ("Allergies: penicillin", "penicillin allergy")."""
    source = str(text or "")
    found: List[str] = []
    for pattern in (_ALLERGY_LINE, _ALLERGY_REACTION, _ALLERGEN_FIRST, _ALLERGY_EXCEPT, _REACTION_ALLERGY):
        for match in pattern.finditer(source):
            if _not_the_patients_allergy(source, match):
                continue
            phrase = _allergy_phrase(match.group(1))
            allergen = re.match(rf"(?i)(?:{_ALLERGENS})", phrase)
            if allergen and _RULED_OUT_AFTER.match(phrase[allergen.end():]):
                continue
            if not phrase or re.match(r"(?i)(nil|none|nkda|no known)", phrase):
                continue
            found.append(phrase)
    return list(dict.fromkeys(found))


def _codeable_text(concept: Any) -> str:
    if not isinstance(concept, dict):
        return ""
    parts = [str(concept.get("text") or "")]
    for coding in concept.get("coding") or []:
        if isinstance(coding, dict):
            parts.append(str(coding.get("display") or ""))
    return " ".join(part for part in parts if part)


def _status_text(concept: Any) -> str:
    """Status words from a CodeableConcept: text, display, and code."""
    if isinstance(concept, str):
        return concept.lower()
    if not isinstance(concept, dict):
        return ""
    parts = [_codeable_text(concept)]
    parts.extend(str(coding.get("code") or "") for coding in concept.get("coding") or [] if isinstance(coding, dict))
    return " ".join(parts).lower()


def _resources(container: Any, resource_type: str) -> List[Dict[str, Any]]:
    """Return resources of one type from a resource, a Bundle, or a list."""
    if isinstance(container, list):
        out: List[Dict[str, Any]] = []
        for item in container:
            out.extend(_resources(item, resource_type))
        return out
    if not isinstance(container, dict):
        return []
    if container.get("resourceType") == "Bundle":
        return _resources([entry.get("resource") for entry in container.get("entry") or [] if isinstance(entry, dict)], resource_type)
    if container.get("resourceType") == resource_type:
        return [container]
    return []


def fhir_medications(container: Any) -> List[str]:
    """Drug names from MedicationRequest or MedicationStatement resources."""
    names: List[str] = []
    for resource_type in ("MedicationRequest", "MedicationStatement"):
        for resource in _resources(container, resource_type):
            status = str(resource.get("status") or "").lower()
            if status in {"stopped", "cancelled", "entered-in-error", "completed", "not-taken"}:
                continue
            text = _codeable_text(resource.get("medicationCodeableConcept"))
            if not text and isinstance(resource.get("medication"), dict):
                text = _codeable_text(resource["medication"].get("concept"))
            for drug in find_drugs(text, skip_negated=False, structured=True):
                if drug not in names:
                    names.append(drug)
    return names


def fhir_allergies(container: Any) -> List[str]:
    """Allergen text from active AllergyIntolerance resources."""
    out: List[str] = []
    for resource in _resources(container, "AllergyIntolerance"):
        status = _status_text(resource.get("clinicalStatus"))
        verification = _status_text(resource.get("verificationStatus"))
        if "inactive" in status or "resolved" in status or "refuted" in verification or "entered-in-error" in verification:
            continue
        text = _codeable_text(resource.get("code"))
        if text:
            out.append(text)
    return out


@dataclass
class MedicationCheck:
    """The full result for one request."""

    current: List[str] = field(default_factory=list)
    proposed: List[str] = field(default_factory=list)
    allergies: List[str] = field(default_factory=list)
    alerts: List[MedicationAlert] = field(default_factory=list)

    def highest(self) -> Optional[str]:
        if not self.alerts:
            return None
        return max(self.alerts, key=lambda alert: TIER_ORDER[alert.tier]).tier

    def as_dict(self) -> Dict[str, Any]:
        return {
            "current": list(self.current),
            "proposed": list(self.proposed),
            "allergies": list(self.allergies),
            "alerts": [alert.as_dict() for alert in self.alerts],
        }


def check_medications(
    current: Sequence[str],
    proposed: Sequence[str],
    allergies: Sequence[str],
) -> MedicationCheck:
    """Check proposed drugs against current drugs and recorded allergies."""
    proposed_names = list(dict.fromkeys(canonical(item) for item in proposed if item))
    current_names = [name for name in dict.fromkeys(canonical(item) for item in current if item) if name not in proposed_names]
    alerts = check_interactions(current_names, proposed_names)
    alerts.extend(check_allergies(allergies, proposed_names))
    alerts.sort(key=lambda item: (-TIER_ORDER[item.tier], item.kind, item.rule_id, item.drugs))
    return MedicationCheck(current_names, proposed_names, list(allergies), alerts)
