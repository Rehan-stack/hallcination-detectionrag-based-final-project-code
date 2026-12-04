"""Controlled perturbation generator (audit actions P0-4, P1-1; spec R15-R18).

Design
------
* Original claim = one sentence copied from the PubMedQA CONTEXT, so it is
  supported by construction (the long answer / conclusion is never used: it is
  not in the context; 87.4% of MedHallu ground-truth answers were not entailed).
* Perturbed claim = the same sentence with exactly ONE feature changed:
    negation   - insert "not" on the main verb, or remove an existing negation
    numerical  - change one number to a value absent from the evidence
    hedging    - remove a hedge the evidence sentence contains (hedged -> definitive)
    entity     - CONTROL: swap a free-standing disease/drug MeSH term for one of
                 the SAME type from a different abstract (not inside proper
                 names, noun compounds or after domain-specific modifiers)
  Expected label of every perturbed claim = 1 (not supported by the evidence).
* Every transform returns a Perturbation or None. Automatic validity checks run
  on every pair; failures are written to an exclusion table with the reason.
* Split is by pubid, shared with MedHallu (both use the same 1,000 questions).

Known limitation (state it in the dissertation): originals are verbatim
evidence sentences, so they have maximal lexical overlap with the evidence.
"""
from __future__ import annotations

import difflib
import hashlib
import random
import re
from dataclasses import dataclass, asdict
from typing import Callable, Optional

import pandas as pd

TYPES = ("negation", "numerical", "hedging", "entity")


@dataclass
class Perturbation:
    perturbed: str
    rule: str          # e.g. "negation:insert_aux"
    span_before: str
    span_after: str


# ================================================================ helpers
def _replace_span(text: str, start: int, end: int, new: str) -> str:
    return text[:start] + new + text[end:]


def third_person(verb: str) -> str:
    v = verb.lower()
    irregular = {"be": "is", "have": "has", "do": "does", "go": "goes"}
    if v in irregular:
        return irregular[v]
    if re.search(r"(s|sh|ch|x|z|o)$", v):
        return verb + "es"
    if re.search(r"[^aeiou]y$", v):
        return verb[:-1] + "ies"
    return verb + "s"


_SINGULAR_S_NOUNS = {"diabetes", "mellitus", "analysis", "diagnosis", "prognosis", "sepsis",
                     "stenosis", "fibrosis", "news", "series", "species", "status", "measles",
                     "mumps", "herpes", "rabies", "physics", "economics", "ethics"}


def _subject_number(verb_tok) -> Optional[str]:
    """'sg', 'pl', or None when agreement is ambiguous (no subject, or a
    coordination anywhere inside the subject). Callers skip on None."""
    subj = [c for c in verb_tok.children if c.dep_ in ("nsubj", "nsubjpass")]
    if len(subj) != 1:
        return None
    c = subj[0]
    if any(t.dep_ == "conj" for t in c.subtree):
        return None
    if c.lower_ in _SINGULAR_S_NOUNS or re.search(r"(sis|tis)$", c.lower_):
        return "sg"
    if c.lower_ in ("we", "they", "these", "those", "people") or c.tag_ in ("NNS", "NNPS"):
        return "pl"
    return "sg"


def _subject_is_plural(verb_tok) -> bool:
    return _subject_number(verb_tok) == "pl"


def _finite_present(base_tok, plural: bool) -> str:
    lemma = base_tok.lemma_ if base_tok.lemma_ else base_tok.text
    if lemma == "be":
        return "are" if plural else "is"
    if lemma == "have":
        return "have" if plural else "has"
    return base_tok.text if plural else third_person(base_tok.text)


def _match_case(src: str, new: str) -> str:
    return new[:1].upper() + new[1:] if src[:1].isupper() else new


# ================================================================ negation
_NEG_WORDS = {"not", "n't", "no", "never", "neither", "nor", "without", "cannot"}
_NEG_AUX = {"is", "are", "was", "were", "has", "have", "had", "can", "could",
            "will", "would", "should", "may", "might", "must", "did", "does", "do"}


def negate(sentence: str, nlp) -> Optional[Perturbation]:
    doc = nlp(sentence)
    roots = [t for t in doc if t.dep_ == "ROOT"]
    if len(roots) != 1:
        return None
    root = roots[0]
    has_neg = any(t.lower_ in _NEG_WORDS for t in doc)

    if has_neg:
        # ---- removal: one negation attached to the root, nothing else negated
        negs = [t for t in doc if t.lower_ in _NEG_WORDS]
        if len(negs) != 1:
            return None
        n = negs[0]
        if n.lower_ == "not" and n.dep_ == "neg" and n.head == root:
            start = n.idx
            end = n.idx + len(n.text) + (1 if n.whitespace_ else 0)
            return Perturbation(_replace_span(sentence, start, end, ""),
                                "negation:remove_not", n.text + n.whitespace_, "")
        if n.lower_ == "no" and n.dep_ == "det":
            if n.head.tag_ in ("NNS", "NNPS"):            # "no differences" -> "differences"
                end = n.idx + len(n.text) + (1 if n.whitespace_ else 0)
                out = _replace_span(sentence, n.idx, end, "")
                if n.i == 0:
                    out = out[:1].upper() + out[1:]
                return Perturbation(out, "negation:drop_no_plural", n.text + n.whitespace_, "")
            nxt = doc[n.i + 1].text if n.i + 1 < len(doc) else ""
            art = "an" if nxt[:1].lower() in "aeiou" else "a"
            art = _match_case(n.text, art)
            return Perturbation(_replace_span(sentence, n.idx, n.idx + len(n.text), art),
                                "negation:no_to_article", n.text, art)
        return None

    # ---- insertion on the main verb
    if root.pos_ not in ("VERB", "AUX"):
        return None
    auxes = [c for c in root.children if c.dep_ in ("aux", "auxpass") and c.i < root.i]
    if auxes:
        a = auxes[0]
        if a.lower_ not in _NEG_AUX:
            return None
        pos = a.idx + len(a.text)
        return Perturbation(_replace_span(sentence, pos, pos, " not"),
                            "negation:insert_after_aux", a.text, a.text + " not")
    if root.lemma_ == "be" and root.lower_ in _NEG_AUX:      # copula
        pos = root.idx + len(root.text)
        return Perturbation(_replace_span(sentence, pos, pos, " not"),
                            "negation:insert_after_copula", root.text, root.text + " not")
    do = {"VBD": "did", "VBZ": "does", "VBP": "do"}.get(root.tag_)
    if do and root.lemma_:
        new = f"{_match_case(root.text, do)} not {root.lemma_}"
        return Perturbation(_replace_span(sentence, root.idx, root.idx + len(root.text), new),
                            "negation:insert_do_support", root.text, new)
    return None


# ================================================================ numerical
_NUM = re.compile(r"(?<![\w.\-/\u2013:*#])(\d+(?:\.\d+)?)(?![\w\-\u2013]|\.\d|\s*[\-\u2013]\s*\d)")
_CI_AFTER = re.compile(r"^\s*%\s*(CI|confidence)", re.I)
_MONTH_BEFORE = re.compile(r"\b(jan(uary)?|feb(ruary)?|mar(ch)?|apr(il)?|may|june?|july?|aug(ust)?|"
                           r"sep(t(ember)?)?|oct(ober)?|nov(ember)?|dec(ember)?)\.?\s*$", re.I)
_P_BEFORE = re.compile(r"\bp\s*[<=>\u2264\u2265]\s*$", re.I)
_NUM_SKIP_BEFORE = re.compile(r"\b(type|grade|stage|phase|class|group|day|week|month|year|"
                              r"figure|fig|table|version|chapter|step|level)\s*$", re.I)


def _numbers_in(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def _new_value(s: str, rng: random.Random, banned: set[str],
               max_value: float | None = None) -> Optional[str]:
    dec = len(s.split(".")[1]) if "." in s else 0
    v = float(s)
    for f in rng.sample([1.5, 0.5, 2.0, 1.3, 0.7, 3.0], 6):
        nv = v * f
        if dec == 0:
            nv = int(round(nv))
            if nv == int(v):
                nv = int(v) + 1
            cand = str(nv)
        else:
            cand = f"{nv:.{dec}f}"
        if max_value == 1.0 and float(cand) >= 1.0:
            continue
        if max_value is not None and float(cand) > max_value:
            continue
        if cand != s and float(cand) != 0 and cand not in banned:
            return cand
    return None


def change_number(sentence: str, evidence: str, rng: random.Random) -> Optional[Perturbation]:
    banned = _numbers_in(evidence)
    cands = []
    for m in _NUM.finditer(sentence):
        s = m.group(1)
        if re.fullmatch(r"(19|20)\d\d", s):                # years
            continue
        if s in ("0", "1"):                                 # "1 year" -> "2 year": agreement breaks
            continue
        if _NUM_SKIP_BEFORE.search(sentence[:m.start()]):
            continue
        if _CI_AFTER.search(sentence[m.end():]):          # "95% CI"
            continue
        if re.search(r"[\-\u2013]\s*$", sentence[:m.start()]):   # second half of a range
            continue
        if _MONTH_BEFORE.search(sentence[:m.start()]):     # dates: "December 31"
            continue
        cands.append(m)
    if not cands:
        return None
    m = rng.choice(cands)
    is_pct = sentence[m.end():].lstrip().startswith("%")
    is_p = bool(_P_BEFORE.search(sentence[:m.start()]))
    cap = 1.0 if is_p else 100.0 if is_pct else None      # p-values stay below 1
    new = _new_value(m.group(1), rng, banned, max_value=cap)
    if new is None:
        return None
    rule = ("numerical:p_value" if is_p
            else "numerical:decimal" if "." in m.group(1) else "numerical:integer")
    return Perturbation(_replace_span(sentence, m.start(1), m.end(1), new), rule, m.group(1), new)


# ================================================================ hedging
_HEDGE_ADVERBS = {"possibly", "potentially", "probably", "presumably", "perhaps"}
# "indicate" is NOT treated as a hedge: in results sections it reports a finding
# ("Results indicated no difference") and is equivalent to "showed".
_SUGGEST = {"suggest": "show", "suggests": "shows", "suggested": "showed"}
_EVIDENCE_SUBJECTS = {"result", "finding", "data", "datum", "study", "analysis", "evidence",
                      "observation", "trial", "experiment", "outcome", "we", "author", "this", "these"}
_APPEAR = {"appear": ("are", "is"), "appears": ("is", "is"), "appeared": ("were", "was"),
           "seem": ("are", "is"), "seems": ("is", "is"), "seemed": ("were", "was")}


def _main_clause(tok) -> bool:
    """Token is the root verb, or a verb coordinated with it."""
    return tok.dep_ == "ROOT" or (tok.dep_ == "conj" and tok.head.dep_ == "ROOT")


def dehedge(sentence: str, nlp) -> Optional[Perturbation]:
    """Hedged evidence sentence -> definitive claim. One main-clause hedge removed.
    'could' is excluded: in abstracts it usually reports ability, not uncertainty."""
    doc = nlp(sentence)
    toks = list(doc)
    # 1) modal + base verb: "may be associated" -> "is associated"
    for t in toks:
        if t.lower_ in ("may", "might") and t.tag_ == "MD" and t.i + 1 < len(doc):
            nxt = doc[t.i + 1]
            if nxt.tag_ != "VB" or not _main_clause(t.head):
                continue                                      # "may not", subordinate clauses
            number = _subject_number(t.head)
            if number is None:
                continue                                      # agreement ambiguous: skip
            new = _match_case(t.text, _finite_present(nxt, number == "pl"))
            start, end = t.idx, nxt.idx + len(nxt.text)
            return Perturbation(_replace_span(sentence, start, end, new),
                                "hedging:modal", sentence[start:end], new)
    # 2) appear/seem to be
    for t in toks:
        if t.lower_ in _APPEAR and t.i + 2 < len(doc) and doc[t.i + 1].lower_ == "to" \
                and doc[t.i + 2].lower_ == "be" and _main_clause(t):
            pl, sg = _APPEAR[t.lower_]
            number = _subject_number(t)
            if number is None:
                continue
            new = pl if number == "pl" else sg
            new = _match_case(t.text, new)
            start, end = t.idx, doc[t.i + 2].idx + 2
            return Perturbation(_replace_span(sentence, start, end, new),
                                "hedging:appear_to_be", sentence[start:end], new)
    # 3) suggest/indicate -> show, only in the epistemic sense:
    #    a "that"-clause complement, or a results-type subject ("These data suggest a role")
    for t in toks:
        epistemic = any(c.dep_ == "ccomp" for c in t.children) or any(
            c.dep_ in ("nsubj", "nsubjpass") and c.lemma_.lower() in _EVIDENCE_SUBJECTS
            for c in t.children)
        if t.lower_ in _SUGGEST and t.pos_ == "VERB" and _main_clause(t) and epistemic:
            word = "shown" if t.tag_ == "VBN" else _SUGGEST[t.lower_]   # "have suggested" -> "have shown"
            new = _match_case(t.text, word)
            return Perturbation(_replace_span(sentence, t.idx, t.idx + len(t.text), new),
                                "hedging:suggest_to_show", t.text, new)
    # 4) hedge adverb deletion
    for t in toks:
        if t.lower_ in _HEDGE_ADVERBS and t.pos_ == "ADV" and _main_clause(t.head):
            start, end = t.idx, t.idx + len(t.text) + (1 if t.whitespace_ else 0)
            out = _replace_span(sentence, start, end, "")
            if t.i == 0:
                out = out[:1].upper() + out[1:]
            return Perturbation(out, "hedging:drop_adverb", t.text + t.whitespace_, "")
    return None


# ================================================================ entity control
MESH_CHECK_TAGS = {
    "humans", "male", "female", "adult", "aged", "aged, 80 and over", "middle aged",
    "young adult", "adolescent", "child", "child, preschool", "infant", "infant, newborn",
    "animals", "retrospective studies", "prospective studies", "cohort studies",
    "follow-up studies", "treatment outcome", "time factors", "risk factors",
    "cross-sectional studies", "questionnaires", "surveys and questionnaires",
    "case-control studies", "prognosis", "incidence", "prevalence", "pregnancy",
    "reproducibility of results", "sensitivity and specificity", "severity of illness index",
}


# Lexical semantic-type heuristic over MeSH headings (documented in the methods):
# only diseases are swapped for diseases and drugs for drugs; places, organs,
# procedures and general concepts are never used.
_DISEASE_STEM = re.compile(
    r"\b(disease|syndrome|disorder|cancer|carcinoma|neoplasm|tumou?r|infection|diabetes|"
    r"hypertension|failure|injur|fracture|depressi|anemia|obesity|stroke|asthma|sepsis|"
    r"dementia|schizophreni|autism|epilep|hepatitis|cirrhosis|fibrosis|ischemi|infarction|"
    r"hernia|ulcer|arrhythmi|insufficiency|deficiency|pneumonia|leukemia|lymphoma|melanoma)",
    re.I)
_DISEASE_SUFFIX = re.compile(r"\w(itis|osis|emia|oma|pathy|plegia|algia)s?\b", re.I)
_DRUG = re.compile(
    r"(\w(mab|statin|cillin|mycin|cycline|azole|pril|sartan|olol|dipine|vir|parin|oxacin|"
    r"tidine|platin|taxel|rubicin)s?\b|\b(insulin|vitamin [a-z0-9]+|metformin|aspirin|"
    r"warfarin|morphine|opioid|analgesic|anesthetic|antibiotic|corticosteroid|glucocorticoid|"
    r"vaccine)s?\b|\bagents$)",
    re.I)
_NOT_ENTITY = {"stroke volume", "diagnosis", "prognosis", "neoplasm staging", "neoplasm invasiveness",
               "neoplasm recurrence", "disease progression", "disease-free survival",
               "disease models", "chronic disease", "acute disease", "comorbidity",
               # generic one-word headings: they match inside longer names ("TUR syndrome")
               "syndrome", "disease", "diseases", "neoplasms", "neoplasm", "carcinoma",
               "infection", "infections", "pain", "tumor", "tumors", "injuries", "ulcer",
               "fractures", "insufficiency", "hypertension"}


_NOT_ENTITY_WORDS = re.compile(r"\b(score|scale|index|resistance|test|testing|measurement|"
                               r"questionnaire|status|rate|count|level|group|diagnos\w*|susceptibility|"
                               r"predisposition|protein|gene|receptor|antigen|marker)s?\b", re.I)


def semantic_type(term: str) -> Optional[str]:
    t = term.strip()
    if t.lower() in MESH_CHECK_TAGS or t.lower() in _NOT_ENTITY or len(t) < 4 or "," in t:
        return None
    if _NOT_ENTITY_WORDS.search(t):                     # "Injury Severity Score", "Methicillin Resistance"
        return None
    is_drug = bool(_DRUG.search(t))
    is_dis = bool(_DISEASE_STEM.search(t) or _DISEASE_SUFFIX.search(t))
    if is_drug and is_dis:   # decide by the head (last) word: "Vitamin D Deficiency" = disease
        last = t.split()[-1]
        return "disease" if (_DISEASE_STEM.search(last) or _DISEASE_SUFFIX.search(last)) else "drug"
    return "drug" if is_drug else "disease" if is_dis else None


def mesh_vocabulary(pub_df: pd.DataFrame) -> list[tuple[str, str, str]]:
    """(pubid, term, semantic_type) triples usable as replacements."""
    out = []
    for pid, terms in zip(pub_df["pubid"], pub_df["meshes"]):
        for t in terms:
            t = str(t).strip()
            st = semantic_type(t)
            if st:
                out.append((pid, t, st))
    return out


_GENERAL_MODIFIERS = {"acute", "chronic", "severe", "mild", "moderate", "early", "late", "advanced",
                      "recurrent", "primary", "secondary", "metastatic", "new", "known",
                      "suspected", "concomitant", "comorbid", "untreated", "treated", "active",
                      "persistent", "refractory", "uncontrolled", "stable", "established"}


def _span_is_free_standing(sentence: str, start: int, end: int, nlp) -> bool:
    """Reject matches inside a proper name, a noun compound or behind a
    domain-specific modifier: swapping there produces nonsense, not a clean control."""
    doc = nlp(sentence)
    span = doc.char_span(start, end, alignment_mode="expand")
    if span is None:
        return False
    # (a) proper-name context: >= 2 capitalised words within 3 tokens either side
    window = list(doc[max(0, span.start - 3):span.start]) + list(doc[span.end:span.end + 3])
    caps = [t for t in window if t.is_alpha and t.text[:1].isupper() and not t.is_upper and t.i != 0]
    if len(caps) >= 2:
        return False
    # (b) a noun compound continues after the match (optionally after "(ACRONYM)")
    j = span.end
    if j < len(doc) and doc[j].text == "(":
        while j < len(doc) and doc[j].text != ")":
            j += 1
        j += 1
    if j < len(doc) and doc[j].pos_ in ("NOUN", "PROPN"):
        return False
    # (c) a domain-specific adjective, or a noun ("ST elevation", "low grade"), directly before
    if span.start > 0:
        prev = doc[span.start - 1]
        if prev.pos_ == "ADJ" and prev.lower_ not in _GENERAL_MODIFIERS:
            return False
        if prev.pos_ in ("NOUN", "PROPN"):
            return False
    # (d) glued to a slash or hyphen ("Vitamin D deficiency/insufficiency")
    if (start > 0 and sentence[start - 1] in "/-") or (end < len(sentence) and sentence[end] in "/-"):
        return False
    return True


def _is_plural_term(term: str) -> bool:
    """Grammatical number of a MeSH-style term, judged by its head (last) word."""
    last = term.split()[-1].lower()
    if last in _SINGULAR_S_NOUNS or re.search(r"(sis|itis|us|ss|ics)$", last):
        return False
    return last.endswith("s")


def _lower_keep_acronyms(term: str) -> str:
    """'ST Elevation Myocardial Infarction' -> 'ST elevation myocardial infarction'."""
    return " ".join(w if (w.isupper() and len(w) <= 4) else w.lower() for w in term.split())


def swap_entity(sentence: str, evidence: str, pubid: str, meshes: list[str],
                vocab: list[tuple[str, str, str]], rng: random.Random,
                nlp=None) -> Optional[Perturbation]:
    present = []
    for term in meshes:
        st = semantic_type(str(term))
        if not st:
            continue
        m = re.search(rf"\b{re.escape(str(term))}\b", sentence, re.I)
        if m:
            present.append((m, st))
    if not present:
        return None
    m, st = max(present, key=lambda x: len(x[0].group(0)))    # longest match
    if nlp is not None and not _span_is_free_standing(sentence, m.start(), m.end(), nlp):
        return None
    # no swap after "a"/"an": the article would have to change with the replacement
    if re.search(r"\b(a|an)\s+$", sentence[:m.start()], re.I):
        return None
    # replacement must match the grammatical number of the original ("vaccines were", "warfarin increases")
    plural = _is_plural_term(m.group(0))
    pool = [v for v in vocab if v[2] == st and v[0] != pubid and _is_plural_term(v[1]) == plural]
    if not pool:
        return None
    ev_low = evidence.lower()
    for _ in range(50):
        other_pid, repl, _ = rng.choice(pool)
        if repl.lower() in ev_low:
            continue
        repl = repl if m.group(0)[:1].isupper() else _lower_keep_acronyms(repl)
        return Perturbation(_replace_span(sentence, m.start(), m.end(), repl),
                            f"entity:{st}_swap", m.group(0), repl)
    return None


# ================================================================ validity
def validity_checks(original: str, p: Perturbation, evidence: str, ptype: str) -> list[str]:
    """Return a list of failure reasons (empty = valid)."""
    fails = []
    pert = p.perturbed
    if pert.strip() == original.strip():
        fails.append("unchanged")
    if pert in evidence:
        fails.append("perturbed_text_in_evidence")
    a, b = original.split(), pert.split()
    ops = [o for o in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes()
           if o[0] != "equal"]
    if len(ops) != 1:
        fails.append(f"edit_regions={len(ops)}")
    elif max(ops[0][2] - ops[0][1], ops[0][4] - ops[0][3]) > 4:
        fails.append("edit_too_large")
    ratio = len(pert) / max(len(original), 1)
    if not 0.8 <= ratio <= 1.25:
        fails.append("length_ratio")
    art = re.compile(r"\s{2,}|\s[.,;:]")
    if len(art.findall(pert)) > len(art.findall(original)):
        fails.append("spacing_artifact")
    if ptype == "numerical" and p.span_after in _numbers_in(evidence):
        fails.append("new_number_in_evidence")
    if ptype == "negation":
        n0 = sum(w.lower() in _NEG_WORDS for w in re.findall(r"[\w']+", original))
        n1 = sum(w.lower() in _NEG_WORDS for w in re.findall(r"[\w']+", pert))
        if abs(n0 - n1) != 1:
            fails.append("negation_count_not_changed_by_one")
    return fails


# ================================================================ split
def pubid_split(pubids, dev_frac: float = 0.3, seed: int = 42) -> pd.DataFrame:
    """Deterministic hash split by pubid; shared by the probe and MedHallu."""
    rows = []
    for p in sorted(set(map(str, pubids))):
        h = int(hashlib.sha256(f"{seed}:{p}".encode()).hexdigest(), 16) % 10_000
        rows.append({"pubid": p, "split": "dev" if h < dev_frac * 10_000 else "test"})
    return pd.DataFrame(rows)


# ================================================================ builder
def _eligible(sent: str) -> bool:
    n = len(sent.split())
    return 8 <= n <= 60 and sent.rstrip().endswith((".", "!", "?")) and not sent.isupper()


def build_probe(pub_df: pd.DataFrame, nlp, n_per_type: int = 130, seed: int = 42,
                types=TYPES) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (pairs, exclusions). pairs has two rows per pair (original/perturbed).

    At most one pair per (pubid, type) for diversity. n_per_type includes
    headroom for manual spot-check rejections (target >= 80 valid per type).
    """
    rng = random.Random(seed)
    vocab = mesh_vocabulary(pub_df)
    sent_cache = {}

    def sents(row):
        if row.pubid not in sent_cache:
            sent_cache[row.pubid] = [s.text.strip() for s in nlp(row.evidence).sents]
        return sent_cache[row.pubid]

    order = list(pub_df.itertuples(index=False))
    rows, excl = [], []
    for ptype in types:
        rng.shuffle(order)
        made = 0
        for row in order:
            if made >= n_per_type:
                break
            ss = [(i, s) for i, s in enumerate(sents(row)) if _eligible(s)]
            rng.shuffle(ss)
            for idx, s in ss:
                if ptype == "negation":
                    p = negate(s, nlp)
                elif ptype == "numerical":
                    p = change_number(s, row.evidence, rng)
                elif ptype == "hedging":
                    p = dehedge(s, nlp)
                else:
                    p = swap_entity(s, row.evidence, row.pubid, list(row.meshes), vocab, rng, nlp)
                if p is None:
                    continue
                fails = validity_checks(s, p, row.evidence, ptype)
                if fails:
                    excl.append({"pubid": row.pubid, "perturbation_type": ptype,
                                 "original": s, "perturbed": p.perturbed, "rule": p.rule,
                                 "reason": ";".join(fails), "stage": "automatic"})
                    continue
                pair_id = f"probe_{row.pubid}_{ptype}"
                common = {"pair_id": pair_id, "pubid": row.pubid, "perturbation_type": ptype,
                          "rule": p.rule, "source_sentence_idx": idx,
                          "span_before": p.span_before, "span_after": p.span_after,
                          "evidence": row.evidence, "question": row.question}
                rows.append({**common, "record_type": "original", "claim_id": pair_id + "_orig",
                             "claim": s, "expected_label": 0})
                rows.append({**common, "record_type": "perturbed", "claim_id": pair_id + "_pert",
                             "claim": p.perturbed, "expected_label": 1})
                made += 1
                break
    return pd.DataFrame(rows), pd.DataFrame(excl)


# ================================================================ spot-check
def make_spot_check_sheet(pairs: pd.DataFrame, frac: float = 0.2, seed: int = 42) -> pd.DataFrame:
    pert = pairs[pairs.record_type == "perturbed"]
    orig = pairs[pairs.record_type == "original"].set_index("pair_id")["claim"]
    sample = pd.concat(
        [g.sample(frac=frac, random_state=seed) for _, g in pert.groupby("perturbation_type")]
    )
    sheet = sample[["pair_id", "perturbation_type", "rule"]].copy()
    sheet["original"] = sample["pair_id"].map(orig).values
    sheet["perturbed"] = sample["claim"].values
    sheet["accept"] = ""          # fill Y / N
    sheet["reason"] = ""          # required when N: ungrammatical / still_supported / meaning_unclear / other
    return sheet.reset_index(drop=True)


def apply_spot_check(pairs: pd.DataFrame, sheet: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    s = sheet.copy()
    s["accept"] = s["accept"].astype(str).str.strip().str.upper()
    if not s["accept"].isin(["Y", "N"]).all():
        raise ValueError("Every spot-check row needs accept = Y or N")
    rate = (s.groupby("perturbation_type")["accept"]
             .agg(checked="count", accepted=lambda x: (x == "Y").sum()))
    rate["acceptance"] = (rate["accepted"] / rate["checked"]).round(3)
    rejected = s[s.accept == "N"]
    excl = rejected[["pair_id", "perturbation_type", "rule", "original", "perturbed", "reason"]].assign(stage="manual")
    kept = pairs[~pairs.pair_id.isin(set(rejected.pair_id))].copy()
    return kept, excl, rate.reset_index()
