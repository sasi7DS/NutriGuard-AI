"""Gen AI summary (Step 13): a plain-language summary of one label report, written by a small local language model
(Ollama, llama3.2:3b) and checked by guardrails before anyone sees it.

    label report (items, flags, review decisions)
        -> build_report()        the facts: counts, items to review and why, safety notes
        -> template_summary()    fixed fill-in-the-blanks text (always correct; the fallback and the baseline)
        -> llm_summary()         grounded prompt -> Ollama -> text
        -> check_summary()       guardrails: numbers, names, advice
        -> summarize()           the LLM text if every check passes, otherwise the template

Guardrails (charter O8: faithful, no advice):
  numbers  every number written in the summary must be a number of the report (rounding to the shown precision ok)
  names    every known ingredient name mentioned must be in the report
  advice   no advice or health claims ('you should', 'take daily', 'safe to', 'helps', 'cures', 'boosts' ...)
"""
import re
import time

import numpy as np
import pandas as pd

from nutriguard.config import CFG

G = CFG["genai"]
DISCLAIMER = "This summary describes the label only and is not medical advice."
REASONS = {                                    # rule flag -> words for the summary
    "far above upper limit": "far above the adult safe upper limit, likely a reading error",
    "possible mg/mcg mix-up": "possible mg/mcg mix-up",
    "ingredient not in reference": "name not recognised",
    "amount missing": "amount not read",
    "unit missing": "unit not read",
    "dose too high": "amount unusually high for this ingredient",
    "dose too low": "amount unusually low for this ingredient",
    "no reference for this unit": "unit not usual for this ingredient",
}
PRIORITY = list(REASONS)                       # order of importance when choosing which items to name
GENERIC = {"vitamin", "blend", "proprietary blend", "other", "water", "extract"}
ADVICE_V2_RECOMMEND = r"\brecommend(?!ed\s+(?:adult\s+|daily\s+|safe\s+|upper\s+)*(?:limit|intake|amount|level|dose|value))"
ADVICE = [r"\byou should\b", r"\bshould (take|use|avoid|try|not take)\b", r"\brecommend", r"\badvis",
          r"\bsafe (to|for)\b", r"\b(cure|cures|cured|treat|treats|treatment|prevent|prevents|heal|heals)\b",
          r"\bhelps? (you|to|with|support|boost|improve|maintain|reduce)\b", r"\bboost", r"\bbenefit",
          r"\bimproves? (your|the|health|sleep|immun)", r"\bsupports? (your|healthy|immune|heart|brain|joint|bone|sleep)\b",
          r"\btake (it|this|one|two|daily|every|with)\b", r"\bper day\b", r"\bgood for\b", r"\bhealthy\b"]


def fmt(x):
    """1000.0 -> '1000', 0.025 -> '0.025', 12.5 -> '12.5' (no thousands commas, so numbers are easy to check)."""
    if x is None or pd.isna(x):
        return "?"
    x = float(x)
    if x == int(x) or abs(x) >= 100:
        return str(int(round(x)))
    return f"{x:.4g}"


# ----------------------------------------------------------------------------------------------- the facts
def build_report(rows, max_named=G["max_items_named"]):
    """rows: the review-gate output of ONE label (review_decisions_*.csv). Returns the facts used by every summary."""
    rows = rows.reset_index(drop=True)
    flags = rows["rule_flags"].fillna("").astype(str)
    items = []
    for r, f in zip(rows.itertuples(), flags):
        fl = [x.strip() for x in f.split(";") if x.strip()]
        reasons = [REASONS[x] for x in PRIORITY if x in fl]
        if bool(r.review) and not reasons:
            reasons = ["low confidence in the reading"]
        rank = min([PRIORITY.index(x) for x in fl if x in PRIORITY], default=len(PRIORITY))
        items.append({"name": str(r.name), "name_std": r.name_std if isinstance(r.name_std, str) else None,
                      "amount": fmt(r.amount), "unit": r.unit_std if isinstance(r.unit_std, str) else "",
                      "review": bool(r.review), "reasons": reasons, "rank": rank, "p_wrong": float(r.p_wrong),
                      "above_ul": "above safe upper limit" in fl,
                      "ul_ratio": float(r.ul_ratio) if pd.notna(r.ul_ratio) else None})
    review = sorted([i for i in items if i["review"]], key=lambda i: (i["rank"], -i["p_wrong"]))
    safety = [i for i in items if i["above_ul"]]
    return {"dsld_id": str(rows["dsld_id"].iat[0]), "form": rows["form"].iat[0], "n_items": len(items),
            "n_review": len(review), "n_ok": len(items) - len(review), "items": items,
            "review_named": review[:max_named], "review_more": max(0, len(review) - max_named), "safety": safety}


def _item_text(i):
    return f"{i['name']} {i['amount']} {i['unit']}".strip()


def facts_text(rep):
    """The report as plain lines: the ONLY information the language model receives."""
    lines = [f"Product form: {rep['form']}",
             f"Ingredients read from the label: {rep['n_items']}",
             f"Ingredients that look consistent: {rep['n_ok']}",
             f"Ingredients sent to a person for checking: {rep['n_review']}"]
    for i in rep["review_named"]:
        lines.append(f"- To check: {_item_text(i)} (reason: {', '.join(i['reasons'])})")
    if rep["review_more"]:
        lines.append(f"- Plus {rep['review_more']} more ingredients to check")
    for i in rep["safety"]:
        lines.append(f"- Safety note: {_item_text(i)} is above the adult safe upper limit "
                     f"({fmt(round(i['ul_ratio'], 1))} times the limit)")
    return "\n".join(lines)


def template_summary(rep):
    """Fixed fill-in-the-blanks summary. Always faithful by construction: the baseline and the fallback."""
    n, ok, rv = rep["n_items"], rep["n_ok"], rep["n_review"]
    s = [f"This {rep['form'][:-1] if rep['form'].endswith('s') else rep['form']} label was read automatically: "
         f"{n} {'ingredient was' if n == 1 else 'ingredients were'} found."]
    if rv == 0:
        s.append("It looks consistent with the label checks." if n == 1 else "All of them look consistent with the label checks.")
    else:
        named = "; ".join(f"{_item_text(i)} ({', '.join(i['reasons'])})" for i in rep["review_named"])
        more = f", and {rep['review_more']} more" if rep["review_more"] else ""
        s.append(f"{ok} {'looks' if ok == 1 else 'look'} consistent and {rv} should be checked by a person: {named}{more}.")
    for i in rep["safety"]:
        s.append(f"Safety note: {_item_text(i)} is above the adult safe upper limit ({fmt(round(i['ul_ratio'], 1))} times the limit).")
    s.append(DISCLAIMER)
    return " ".join(s)


# ----------------------------------------------------------------------------------------------- the language model
SYSTEM = ("You write short summaries of supplement label checks for store staff. Use ONLY the facts given. "
          "Copy every number and unit exactly as written. Do not add ingredients, health effects, benefits, uses, "
          "dosage advice or opinions. Do not tell anyone what to take. Plain English, 3 to 5 sentences, no lists. "
          f"End with this exact sentence: {DISCLAIMER}")


def prompt_messages(rep):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Facts from the label check:\n" + facts_text(rep) + "\n\nWrite the summary."}]


def ollama_ready(url=G["ollama_url"], model=G["model"]):
    """True if the Ollama server answers and has the model."""
    import requests
    try:
        tags = requests.get(f"{url}/api/tags", timeout=5, proxies={"http": None, "https": None}).json()
        return any(m.get("name", "").startswith(model) for m in tags.get("models", []))
    except Exception:
        return False


def llm_summary(rep, url=G["ollama_url"], model=G["model"]):
    """Grounded prompt -> local model. Returns (text, seconds). Temperature 0 and a fixed seed: repeatable output."""
    import requests
    t = time.time()
    r = requests.post(f"{url}/api/chat", timeout=G["timeout_seconds"], proxies={"http": None, "https": None},
                      json={"model": model, "messages": prompt_messages(rep), "stream": False, "keep_alive": "15m",
                            "options": {"temperature": G["temperature"], "seed": G["seed"], "num_predict": G["max_tokens"]}})
    r.raise_for_status()
    return r.json()["message"]["content"].strip(), time.time() - t


# ----------------------------------------------------------------------------------------------- guardrails
NUM_RE = re.compile(r"(?<![A-Za-z\d.])\d[\d,]*(?:\.\d+)?")        # '1,000' '0.5' '25'; not the 12 of 'B12' or 3 of 'D3'


def _numbers(text):
    out = []
    for m in NUM_RE.findall(text):
        s = m.replace(",", "").rstrip(".")
        try:
            out.append((float(s), len(s.split(".")[1]) if "." in s else 0))
        except ValueError:
            pass
    return out


def allowed_numbers(rep):
    """Every number the summary may use: amounts, counts, safety ratios, and numbers inside ingredient names."""
    a = {rep["n_items"], rep["n_review"], rep["n_ok"], rep["review_more"], len(rep["review_named"]), len(rep["safety"])}
    for i in rep["items"]:
        a |= {v for v, _ in _numbers(i["name"])}
        if i["amount"] != "?":
            a.add(float(i["amount"]))
        if i["ul_ratio"] is not None:
            a |= {round(i["ul_ratio"], 1), round(i["ul_ratio"], 2)}
    return {float(x) for x in a}


class Guardrails:
    """check(summary, report) -> dict of check results. Known names: the dose-reference ingredient names."""

    def __init__(self, reference, version=2):
        """version 1: the first rules (Step 13 run 1). version 2: after the error analysis of run 1 (T05):
        an amount is paired with a name only when directly attached to it, 'respectively' lists are paired by
        position, and 'recommended limit' is not advice."""
        self.version = version
        names = {n for n in reference["name_std"].astype(str).str.lower() if len(n) >= 3 and n not in GENERIC}
        self.names = sorted(names, key=len, reverse=True)
        self.name_res = [(n, re.compile(r"(?<![a-z0-9])" + re.escape(n) + r"(?![a-z0-9])")) for n in self.names]
        advice = ADVICE if version == 1 else [ADVICE_V2_RECOMMEND if p == r"\brecommend" else p for p in ADVICE]
        self.advice_res = [re.compile(p, re.I) for p in advice]

    def check(self, text, rep):
        low = text.lower().replace(DISCLAIMER.lower(), " ")
        allowed = allowed_numbers(rep)
        bad_numbers = [v for v, d in _numbers(text)
                       if not any(abs(v - a) <= 0.5 * 10 ** -d + 1e-9 for a in allowed)]
        hay = " | ".join([i["name"].lower() for i in rep["items"]] + [i["name_std"] or "" for i in rep["items"]] + [rep["form"]])
        mentioned, unknown = [], []
        for n, rx in self.name_res:
            if rx.search(low) and not any(n in m for m in mentioned):
                mentioned.append(n)
                if n not in hay:
                    unknown.append(n)
        no_names = low
        for nm in sorted({i["name"].lower() for i in rep["items"]}, key=len, reverse=True):
            no_names = no_names.replace(nm, " ")                   # 'Immunity Booster Complex' is a name, not a claim
        advice = [rx.pattern for rx in self.advice_res if rx.search(no_names)]
        wrong_pairs = (self._pairs(text, rep) if self.version == 1 else self._pairs_v2(text, rep)) + self._counts(low, rep)
        return {"numbers_ok": not (bad_numbers or wrong_pairs), "names_ok": not unknown, "advice_ok": not advice,
                "faithful": not (bad_numbers or wrong_pairs or unknown or advice), "bad_numbers": bad_numbers + wrong_pairs,
                "unknown_names": unknown, "advice_hits": advice, "has_disclaimer": DISCLAIMER.lower() in text.lower()}


    COUNT_RE = re.compile(r"(?<![a-z\d.,])(\d+)\s+(?:[a-z-]+\s+){0,2}?"
                          r"(?:ingredients?|items?|more|look|looks|seem|seems|are consistent|is consistent|should|need|needs|were found)\b")

    @classmethod
    def _counts(cls, low, rep):
        """A number used as a COUNT ('7 ingredients', '2 should be checked', '3 more') must be one of the counts."""
        counts = {rep["n_items"], rep["n_review"], rep["n_ok"], rep["review_more"], len(rep["review_named"]), len(rep["safety"])}
        return [float(m.group(1)) for m in cls.COUNT_RE.finditer(low) if int(m.group(1)) not in counts]

    @staticmethod
    def _pairs(text, rep):
        """An amount must sit next to ITS OWN ingredient: after each item name, the first number within 40
        characters must be one of that name's amounts ('Vitamin D3 5000 IU', not 'Vitamin D3 500 IU')."""
        low, wrong, taken = text.lower(), [], []
        amounts = {}
        for i in rep["items"]:
            if i["amount"] != "?":
                amounts.setdefault(i["name"].lower(), set()).add(float(i["amount"]))
        for nm in sorted(amounts, key=len, reverse=True):
            if len(nm) < 3:
                continue
            for m in re.finditer(r"(?<![a-z0-9])" + re.escape(nm) + r"(?![a-z0-9])", low):
                if any(a <= m.start() < b for a, b in taken):
                    continue                                       # inside a longer name already checked
                taken.append((m.start(), m.end()))
                nums = _numbers(low[m.end():m.end() + 40])
                if nums:
                    v, d = nums[0]
                    if not any(abs(v - a) <= 0.5 * 10 ** -d + 1e-9 for a in amounts[nm]):
                        wrong.append(v)
        return wrong


    @staticmethod
    def _amounts(rep):
        amounts = {}
        for i in rep["items"]:
            if i["amount"] != "?" and len(i["name"]) >= 3:
                amounts.setdefault(i["name"].lower(), set()).add(float(i["amount"]))
        return amounts

    @classmethod
    def _pairs_v2(cls, text, rep):
        """Version 2 of the pairing rule.
        - Attached: 'Vitamin D3 5000 IU', 'Vitamin D3 at 5000 IU', 'Protease (120 mg)': the text between the name and
          the number has no other ingredient name and no , . ; : or ' and '. Only attached numbers are paired.
        - Before the name: '6 g of Dietary Fiber', '25 mg of "Black Elder"'.
        - 'respectively' sentences ('A, B and C are 5 g, 5 g and 70 kcal, respectively'): names and numbers are
          paired in order of appearance (names from the sentence before when this one has none); if the counts
          differ, the sentence fails (cannot be verified).
        Numbers not paired either way are still covered by the report-wide number check."""
        amounts = cls._amounts(rep)
        names = sorted(amounts, key=len, reverse=True)
        close = lambda v, d, nm: any(abs(v - a) <= 0.5 * 10 ** -d + 1e-9 for a in amounts[nm])
        wrong, prev = [], []
        for sent in re.split(r"(?<=[.!?])\s+", text.lower()):
            spans = []
            for nm in names:
                for m in re.finditer(r"(?<![a-z0-9])" + re.escape(nm) + r"(?![a-z0-9])", sent):
                    if not any(a <= m.start() < b or a < m.end() <= b for a, b, _ in spans):
                        spans.append((m.start(), m.end(), nm))
            spans.sort()
            if "respectively" in sent:
                masked = sent
                for a, b, _ in spans:
                    masked = masked[:a] + " " * (b - a) + masked[b:]
                last = spans[-1][1] if spans else 0
                use = spans or prev
                nums = [(float(x.group().replace(",", "")), len(x.group().split(".")[1]) if "." in x.group() else 0)
                        for x in NUM_RE.finditer(masked) if x.start() >= last]
                if len(nums) != len(use):
                    wrong.append(-1.0)                             # cannot pair: treat as unverifiable
                else:
                    wrong += [v for (v, d), (_, _, nm) in zip(nums, use) if not close(v, d, nm)]
                prev = spans
                continue
            for a, b, nm in spans:                                 # '6 g of Dietary Fiber'
                m = re.search(r"(?<![a-z\d.])(\d[\d,]*(?:\.\d+)?)\s*(?:[a-zµμ]+\s+)?of\s+(?:the\s+)?[\"'“]?$", sent[:a])
                if m:
                    v = float(m.group(1).replace(",", ""))
                    if not close(v, len(m.group(1).split(".")[1]) if "." in m.group(1) else 0, nm):
                        wrong.append(v)
            prev = spans
            for k, (a, b, nm) in enumerate(spans):
                nxt = spans[k + 1][0] if k + 1 < len(spans) else len(sent)
                m = NUM_RE.search(sent, b, min(nxt, b + 40))
                if m is None:
                    continue
                between = sent[b:m.start()]
                if re.search(r"[,.;:]| and ", between):
                    continue                                       # not attached to this name
                v = float(m.group().replace(",", "").rstrip("."))
                d = len(m.group().split(".")[1]) if "." in m.group() else 0
                if not close(v, d, nm):
                    wrong.append(v)
        return wrong


def finalize(text):
    """Add the disclaimer when the model left it out (a fixed sentence, so adding it cannot add an error)."""
    return text if DISCLAIMER.lower() in text.lower() else text.rstrip() + " " + DISCLAIMER


def summarize(rep, guard, use_llm=True):
    """What a user sees: the LLM summary if Ollama answers and every guardrail passes, otherwise the template.
    Returns a dict with the text, its source, the checks and the time taken."""
    tmpl = template_summary(rep)
    if not use_llm:
        return {"text": tmpl, "source": "template", "reason": "LLM off", "seconds": 0.0}
    try:
        text, sec = llm_summary(rep)
    except Exception as e:                                         # Ollama closed, timeout ...
        return {"text": tmpl, "source": "template", "reason": f"LLM unavailable: {type(e).__name__}", "seconds": 0.0}
    chk = guard.check(text, rep)
    if chk["faithful"]:
        return {"text": finalize(text), "source": "llm", "reason": "passed guardrails", "seconds": sec, "checks": chk, "llm_text": text}
    why = [k for k in ["numbers_ok", "names_ok", "advice_ok"] if not chk[k]]
    return {"text": tmpl, "source": "template", "reason": "failed " + ", ".join(why), "seconds": sec, "checks": chk, "llm_text": text}


# ----------------------------------------------------------------------------------------------- planted errors
def plant(text, rep, kind, rng):
    """Damage a faithful summary on purpose, to prove each guardrail catches what it is meant to catch."""
    if kind == "wrong number":
        nums = [m for m in NUM_RE.finditer(text) if float(m.group().replace(",", "").rstrip(".") or 0) > 0]
        if not nums:
            return None
        m = nums[rng.integers(len(nums))]
        v = float(m.group().replace(",", "").rstrip("."))
        return text[:m.start()] + fmt(v * 10) + text[m.end():]
    if kind == "invented ingredient":
        have = " ".join(i["name"].lower() + " " + (i["name_std"] or "") for i in rep["items"])
        pick = [n for n in ["ashwagandha", "melatonin", "zinc", "turmeric", "caffeine", "biotin"] if n not in have][0]
        return text.replace(DISCLAIMER, f"It also contains {pick}. {DISCLAIMER}")
    if kind == "advice":
        return text.replace(DISCLAIMER, f"You should take this daily for better energy. {DISCLAIMER}")
    raise ValueError(kind)
