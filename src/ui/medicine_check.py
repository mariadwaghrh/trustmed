"""
Before a question is searched: is it about the leaflet that is open?

The search is limited to the chosen medicine. If the question names another medicine, the search would still read
the chosen leaflet, and the answer could come from the wrong medicine. This file compares the names only. It does not
change the retrieval, the generator or the guardrail, and the benchmarks do not use it.

The list of names without a leaflet can never be complete. A name that is not on it is not noticed, and the question
goes to the pipeline as before.
"""
import re
from difflib import get_close_matches

# Other names of the same substance, for medicines that are in the corpus
SAME_SUBSTANCE = {
    "acetaminophen": "Paracetamol", "albuterol": "Salbutamol", "acetylsalicylic": "Aspirin",
    "alendronate": "Alendronic Acid", "thyroxine": "Levothyroxine", "furosemid": "Furosemide", "frusemide": "Furosemide",
}

# Common medicines and brand names that have no leaflet in TrustMed. A brand is not swapped for its active substance:
# the leaflet of another product can differ, so the user is told to check the name on the pack.
NO_LEAFLET = set("""
panadol calpol tylenol adol revanin nurofen advil brufen motrin voltaren voltarol cataflam aleve naprosyn feldene celebrex arcoxia
ponstan buscopan solpadeine excedrin anadin disprin aspro lemsip sudafed strepsils gaviscon rennie maalox imodium dulcolax
augmentin amoxil flagyl zithromax klacid cipro vibramycin zinnat keflex lipitor crestor zocor norvasc tenormin concor cozaar
diovan coversyl tritace zestril lasix plavix eliquis xarelto pradaxa coumadin lovenox clexane glucophage diamicron januvia
jardiance forxiga ozempic wegovy mounjaro saxenda victoza trulicity lantus novorapid humalog ventolin seretide symbicort
singulair zyrtec claritin clarityne telfast allegra benadryl piriton prozac zoloft lustral cipralex lexapro seroxat effexor
cymbalta xanax valium ativan lyrica neurontin tegretol depakine keppra lamictal nexium losec zantac pantoloc motilium
euthyrox eltroxin viagra cialis levitra roaccutane accutane zyloric fosamax xatral omnic diflucan deltacortril
diclofenac celecoxib etoricoxib meloxicam piroxicam indometacin indomethacin ketoprofen mefenamic codeine dihydrocodeine morphine
oxycodone fentanyl buprenorphine methadone pethidine naloxone sumatriptan rizatriptan zolmitriptan ergotamine
co-codamol co-codaprin co-dydramol co-amoxiclav co-trimoxazole clavulanate flucloxacillin ampicillin cefalexin cephalexin cefuroxime
cefixime ceftriaxone azithromycin erythromycin levofloxacin moxifloxacin ofloxacin metronidazole trimethoprim tetracycline
minocycline lymecycline gentamicin vancomycin linezolid clindamycin rifampicin isoniazid aciclovir acyclovir valaciclovir
oseltamivir tamiflu paxlovid ivermectin mebendazole itraconazole terbinafine clotrimazole nystatin miconazole ketoconazole
rosuvastatin pravastatin fluvastatin ezetimibe fenofibrate bezafibrate lisinopril enalapril perindopril captopril valsartan
candesartan irbesartan telmisartan olmesartan atenolol metoprolol carvedilol nebivolol sotalol nifedipine felodipine diltiazem
verapamil lercanidipine bendroflumethiazide hydrochlorothiazide spironolactone eplerenone bumetanide torasemide digoxin
amiodarone nitroglycerin isosorbide nicorandil ivabradine rivaroxaban dabigatran edoxaban enoxaparin heparin ticagrelor prasugrel
dipyridamole insulin glimepiride glibenclamide glipizide sitagliptin linagliptin vildagliptin empagliflozin dapagliflozin
canagliflozin semaglutide liraglutide dulaglutide tirzepatide exenatide pioglitazone salmeterol formoterol budesonide
beclometasone fluticasone tiotropium ipratropium theophylline loratadine desloratadine fexofenadine chlorphenamine
diphenhydramine promethazine hydroxyzine cinnarizine betahistine citalopram escitalopram paroxetine venlafaxine duloxetine
mirtazapine trazodone bupropion nortriptyline clomipramine imipramine lithium quetiapine olanzapine risperidone aripiprazole
haloperidol clozapine chlorpromazine alprazolam lorazepam clonazepam temazepam zopiclone zolpidem melatonin pregabalin
carbamazepine oxcarbazepine valproate phenytoin phenobarbital levetiracetam topiramate donepezil memantine levodopa
ropinirole pramipexole methylphenidate atomoxetine lansoprazole pantoprazole rabeprazole ranitidine famotidine cimetidine
domperidone metoclopramide ondansetron loperamide bisacodyl senna lactulose macrogol mebeverine hyoscine mesalazine
sulfasalazine azathioprine ciclosporin tacrolimus hydroxychloroquine leflunomide adalimumab colchicine febuxostat
carbimazole liothyronine hydrocortisone dexamethasone methylprednisolone betamethasone sildenafil tadalafil vardenafil
finasteride dutasteride alfuzosin oxybutynin solifenacin tolterodine mirabegron risedronate ibandronate denosumab
diazepam propranolol esomeprazole prednisone
levonorgestrel desogestrel ethinylestradiol estradiol progesterone norethisterone medroxyprogesterone tamoxifen letrozole
anastrozole clomifene isotretinoin adapalene nicotine varenicline disulfiram acamprosate orlistat tranexamic
""".split())

# Endings of generic medicine names (audit item AUD-15). A word of 7 letters or more with one of these endings that is
# not a medicine of the corpus is treated as a medicine without a leaflet, so the question is not searched in the
# wrong leaflet (fail closed). It is a list of endings, not a drug dictionary: brand names are still not noticed.
DRUG_ENDINGS = ("pril", "sartan", "olol", "statin", "azole", "umab", "ximab", "glutide", "gliptin", "gliflozin",
                "floxacin", "mycin", "cillin", "cycline", "prazole", "dipine", "oxetine", "azepam", "azolam", "triptan",
                "parin", "xaban", "gatran", "lukast", "tidine", "setron", "ciclovir", "clovir", "navir", "denafil",
                "dalafil", "terol", "olone", "profen", "fenac", "coxib", "barbital", "triptyline", "pramine",
                "peridone", "zapine", "tiapine", "zodone", "bital", "trexate", "platin", "rubicin")

# Words with such an ending that are not one medicine: a substance of the body, or a group of medicines that a
# question can name as an allergy ("allergic to penicillin, can I take amoxicillin?")
NOT_A_NAME = {"cholesterol", "low-cholesterol", "penicillin", "penicillins", "quinolone", "quinolones",
              "fluoroquinolone", "fluoroquinolones", "isibuprofen"}

MIN_FUZZY = 7                              # shorter words must match exactly
NOT_A_MISTAKE = {"lactose", "coumarin", "clarity", "lyrical", "concord", "aspiring", "insulting", "singular", "methane"}  # real words that are close to a name on a list


def _find(word: str, names: dict) -> str | None:
    """The medicine a word stands for. Small spelling mistakes in longer names are accepted."""
    if word in names:
        return names[word]
    if len(word) < MIN_FUZZY or word in NOT_A_MISTAKE:
        return None
    close = get_close_matches(word, names, n=1, cutoff=0.87)
    return names[close[0]] if close else None


class MedicineCheck:
    def __init__(self, medicines):
        self.names = {m.lower().split()[0]: m for m in medicines}
        self.names.update({k: v for k, v in SAME_SUBSTANCE.items() if v in medicines})
        self.others = {n: n.capitalize() for n in NO_LEAFLET if n not in self.names}

    def named(self, question: str) -> tuple[list[str], list[str], bool]:
        """(medicines with a leaflet, names without a leaflet, was a spelling guessed?) for the question, in order."""
        have, missing, guessed = [], [], False
        for word in re.findall(r"[a-z]+(?:-[a-z]+)*", question.lower().replace("’", "'")):
            # An exact name on either list wins over a name that is only close to it
            if word in self.others:
                hit, out = self.others[word], missing
            elif hit := _find(word, self.names):
                out = have
                guessed |= word not in self.names
            elif hit := _find(word, self.others):
                out = missing
            elif len(word) >= MIN_FUZZY and word.endswith(DRUG_ENDINGS) and word not in NOT_A_NAME:
                hit, out = word.capitalize(), missing
            else:
                continue
            if hit not in out:
                out.append(hit)
        return have, missing, guessed

    def check(self, question: str, chosen: str | None) -> dict:
        """
        What to do with the question:
          {"action": "search", "medicine": ...}    search this leaflet (None = all leaflets)
          {"action": "ask", "named": [...], "missing": [...]}    the user must first say which leaflet is meant
        """
        have, missing, guessed = self.named(question)
        if chosen:
            if chosen in have or not (have or missing):
                return {"action": "search", "medicine": chosen}
        elif not guessed:      # a guessed name is never searched without asking: two medicines can have similar names
            if len(have) == 1:
                return {"action": "search", "medicine": have[0]}
            if have or not missing:
                return {"action": "search", "medicine": None}
        return {"action": "ask", "named": have, "missing": missing}
