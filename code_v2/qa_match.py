"""Shared answer-matching helpers (copied from run_eval.py so tools can import them)."""
import json
import math
import re

STOP = set("""a an the and or of to in on for with by from at as is are was were be been this that these those
it its into than then there their they we you he she our your not no yes can will would should could may might
do does did have has had which what when where who how why all any each more most other some such only own same
so too very just also but if about over under between per via vs""".split())
NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")
TOK_RE = re.compile(r"\d+(?:[.,]\d+)*|[a-z]+")


def norm_num(tok):
    if re.fullmatch(r"\d{1,3}(,\d{3})+", tok):
        return tok.replace(",", "")
    return tok.replace(",", ".") if re.fullmatch(r"\d+,\d+", tok) else tok


def tokens(text):
    return [norm_num(t) for t in TOK_RE.findall((text or "").lower())]


REFUSALS = ("not found", "not in transcript", "not on slide", "cannot", "can't", "unknown", "not provided",
            "not mentioned", "not shown", "no information", "unanswerable", "not visible", "not available")


def is_refusal(pred):
    p = (pred or "").strip().lower()
    return (not p) or p == "none" or any(p.startswith(r) or r in p[:40] for r in REFUSALS)


def _isfloat(x):
    try:
        float(x)
        return True
    except ValueError:
        return False


def norm_ans(s):
    s = (s or "").lower().strip()
    s = re.sub(r"^(the|a|an)\s+", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .,:;\"'`()[]{}$")


def same_answer(pred, gold):
    if is_refusal(pred):
        return False
    p, g = norm_ans(pred), norm_ans(gold)
    if not p or not g:
        return False
    if p == g:
        return True
    gn = [float(norm_num(x)) for x in NUM_RE.findall(g) if _isfloat(norm_num(x))]
    pn = [float(norm_num(x)) for x in NUM_RE.findall(p) if _isfloat(norm_num(x))]
    if gn:
        return all(any(math.isclose(a, b, rel_tol=1e-3, abs_tol=1e-9) for b in pn) for a in gn)
    gt, pt = set(tokens(g)) - STOP, set(tokens(p)) - STOP
    if not gt or not pt:
        return g in p or p in g
    inter = len(gt & pt)
    if inter == 0:
        return False
    prec, rec = inter / len(pt), inter / len(gt)
    return rec == 1.0 or (2 * prec * rec / (prec + rec)) >= 0.8


def parse_json(text):
    text = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return {"answer": text.splitlines()[0] if text else ""}


