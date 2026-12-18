"""Build the AG News semantic-duplicate benchmark (the semantic counterpart of the injected-flaw demo set).

A clean sample of the AG News test set is the base. Rewritten copies of some base articles are appended
after it, each derived from one source row with a known pattern:

Duplicates (label 1, same underlying event):
  formatting_only   case, spacing and punctuation changes only
  wire_republish    different source tag / dateline, 'UPDATE' headline prefix, HTML entity changes
  paraphrase        word-level synonym rewrite of headline and body
  restructured      sentence order or attribution moved, light synonyms
  headline_rewrite  same body under a new headline taken from the lead clause
  partial_content   teaser: headline plus a shortened body ending in '...'

Hard negatives (label 0, look alike but report a different event):
  different_entity  the main team / company / person / place swapped for one from another article
  different_facts   figures changed and direction words flipped (rose -> fell, won -> lost)
  related_topic     two real base articles of the same class with cosine 0.55-0.78 (assumed distinct events)

Outputs (in sample_data/):
  ag_news_semantic_dup_sample.csv   base + appended rows, same columns as the AG News files
  ag_news_semantic_dup_truth.json   pattern -> [[source_row, injected_row], ...] (row = 0-based CSV row)
  ag_news_semantic_dup_pairs.csv    gold pairs with label, pattern and a seed/test split

Usage: python scripts/build_semantic_dup_dataset.py [--base-rows 3000] [--seed 42]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from dq.semantic import encode, normalise  # noqa: E402

SRC = os.path.join(ROOT, "sample_data", "ag_news_test.csv")
OUT_DIR = os.path.join(ROOT, "sample_data")

COUNTS = {"formatting_only": 30, "wire_republish": 60, "paraphrase": 70, "restructured": 60,
          "headline_rewrite": 50, "partial_content": 50, "different_entity": 70, "different_facts": 70}
RELATED_TOPIC_PAIRS = 120
DUPLICATE = {"formatting_only", "wire_republish", "paraphrase", "restructured", "headline_rewrite", "partial_content"}

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
WIRES = ["AP", "Reuters", "AFP", "Canadian Press", "NewsFactor", "USATODAY.com"]
SYNONYMS = {
    "said": "stated", "says": "states", "announced": "unveiled", "reported": "posted", "plans": "intends",
    "plan": "proposal", "company": "firm", "companies": "firms", "shares": "stock", "rose": "climbed",
    "fell": "dropped", "rise": "climb", "fall": "drop", "increase": "rise", "big": "large", "large": "big",
    "buy": "acquire", "bought": "acquired", "sell": "offload", "sold": "offloaded", "agreed": "consented",
    "deal": "agreement", "talks": "negotiations", "officials": "authorities", "government": "administration",
    "killed": "left dead", "attack": "assault", "attacks": "assaults", "police": "law enforcement",
    "president": "leader", "chief": "head", "executive": "boss", "profit": "earnings", "profits": "earnings",
    "quarterly": "three-month", "expected": "forecast", "expects": "forecasts", "new": "fresh",
    "first": "opening", "help": "assist", "helped": "assisted", "launch": "debut", "launched": "debuted",
    "team": "squad", "win": "victory", "victory": "win", "game": "match", "season": "campaign",
    "coach": "manager", "player": "athlete", "players": "athletes", "beat": "defeated", "defeated": "beat",
    "scored": "netted", "set": "established", "record": "all-time best", "announce": "unveil",
    "week": "seven days", "month": "four weeks", "percent": "per cent", "nearly": "almost", "about": "around",
    "more than": "over", "despite": "in spite of", "because": "as", "however": "but", "also": "additionally",
    "start": "begin", "started": "began", "end": "close", "ended": "closed", "major": "key",
    "largest": "biggest", "biggest": "largest", "users": "customers", "software": "programs",
    "computer": "PC", "internet": "Web", "online": "on the Web", "researchers": "scientists",
    "scientists": "researchers", "study": "research", "showed": "found", "shows": "finds", "found": "discovered",
    "warned": "cautioned", "warns": "cautions", "leaders": "heads", "country": "nation", "countries": "nations",
    "troops": "soldiers", "soldiers": "troops", "election": "vote", "vote": "ballot", "court": "tribunal",
    "judge": "magistrate", "charged": "accused", "investigation": "probe", "probe": "inquiry",
}
DIRECTION = {
    "rose": "fell", "fell": "rose", "rises": "falls", "falls": "rises", "rising": "falling", "falling": "rising",
    "gained": "lost", "gains": "losses", "gain": "loss", "higher": "lower", "lower": "higher",
    "increase": "decrease", "decrease": "increase", "increased": "decreased", "raised": "cut",
    "won": "lost", "wins": "loses", "beat": "lost to", "defeated": "lost to", "surged": "slumped",
    "jumped": "slid", "climbed": "dropped", "record high": "record low", "profit": "loss", "approved": "rejected",
    "accepted": "rejected", "signed": "rejected", "agreed": "refused", "boost": "cut", "strong": "weak",
}
DATELINE_RE = re.compile(r"^[A-Z][A-Z .,']{2,40}(\([^)]{1,30}\))?\s*(-{1,2}|:)\s*")
WIRE_PREFIX_RE = re.compile(r"^\s*([A-Za-z][A-Za-z\.\s,]{1,40}?(?:\([A-Za-z\.]+\))?)\s+-{1,2}\s+")
NUMBER_RE = re.compile(r"(?<![\w#])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![\w;])")


def words(s):
    return str(s).split()


def keep_case(src, repl):
    if src.isupper() and len(src) > 1:
        return repl.upper()
    if src[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl


def replace_words(text, mapping, rng, prob=1.0, max_changes=None):
    """Whole-word replacement (multi-word keys first), case preserved. Returns (text, n_changes)."""
    keys = sorted(mapping, key=lambda k: -len(k))
    pattern = re.compile(r"(?<![\w-])(" + "|".join(re.escape(k) for k in keys) + r")(?![\w-])", re.IGNORECASE)
    n = 0

    def sub(m):
        nonlocal n
        if (max_changes is not None and n >= max_changes) or rng.random() > prob:
            return m.group(0)
        repl = mapping.get(m.group(0).lower())
        if repl is None:
            return m.group(0)
        n += 1
        return keep_case(m.group(0), repl)

    return pattern.sub(sub, str(text)), n


def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"'])", str(text).strip()) if s]


def strip_wire(desc):
    return WIRE_PREFIX_RE.sub("", str(desc), count=1).strip()


def decode_entities(s):
    return (str(s).replace(" #39;", "'").replace("#39;", "'").replace("\\$", "$").replace("#36;", "$")
            .replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&").replace("\\", " "))


# ---------------------------------------------------------------- duplicate transforms
def t_formatting_only(title, desc, rng):
    t = title.upper() if rng.random() < 0.5 else title.lower()
    d = re.sub(r"\s+", "  ", desc) if rng.random() < 0.5 else re.sub(r"[,;:](?=\s)", "", desc)
    d = d.rstrip(".") + ("" if rng.random() < 0.5 else " !")
    return t, d


def t_wire_republish(title, desc, rng):
    m = WIRE_PREFIX_RE.match(desc)
    body = strip_wire(desc)
    wire = rng.choice([w for w in WIRES if not (m and w in m.group(1))])
    style = rng.integers(3)
    if style == 0:
        d = f"{wire} - {body}"
    elif style == 1:
        d = f"{body} ({wire})"
    else:
        d = f"({wire}) {body}" if not m else body
    d = decode_entities(d)
    t = decode_entities(title)
    t = rng.choice(["UPDATE 1-", "UPDATE: ", "Update 2 - ", "WRAPUP - "]) + t
    return t, d


def t_paraphrase(title, desc, rng):
    d, n = replace_words(decode_entities(desc), SYNONYMS, rng, prob=0.9)
    t, m = replace_words(decode_entities(title), SYNONYMS, rng, prob=0.9)
    if n + m < 3:
        return None
    return t, d


def t_restructured(title, desc, rng):
    body = decode_entities(strip_wire(desc))
    ss = sentences(body)
    if len(ss) >= 2:
        d = " ".join(ss[1:] + ss[:1])
    else:
        m = re.search(r"\bon (" + "|".join(DAYS) + r")\b", body)
        m2 = re.match(r"^(.{5,80}?) (said|says|announced|reported)( on \w+day)?( that)? (.{20,})$", body)
        if m2:
            rest = m2.group(5).rstrip(".")
            d = f"{rest[:1].upper()}{rest[1:]}, {m2.group(1)} {m2.group(2)}{m2.group(3) or ''}."
        elif m:
            d = f"On {m.group(1)}, " + body[:1].lower() + body[1:m.start()].rstrip() + body[m.end():]
        else:
            return None
    t, _ = replace_words(decode_entities(title), SYNONYMS, rng, prob=0.6, max_changes=2)
    return t, d


def t_headline_rewrite(title, desc, rng):
    body = decode_entities(strip_wire(desc)).replace("quot;", "").strip()
    lead_src = DATELINE_RE.sub("", sentences(body)[0])
    lead = re.split(r"[,;:]| - | that | after | as | which ", lead_src)[0]
    w = words(lead)
    if len(w) < 5 or not lead[:1].isupper():
        return None
    w = [x for x in w if x.lower() not in HEADLINE_DROP]
    w = [HEADLINE_TENSE.get(x.lower(), x) for x in w]
    new_title = " ".join(w[:rng.integers(6, 10)]).rstrip(".,")
    jac = len(set(normalise(new_title).split()) & set(normalise(title).split())) / max(
        len(set(normalise(new_title).split()) | set(normalise(title).split())), 1)
    if jac > 0.5:
        return None
    return new_title, body


def t_partial_content(title, desc, rng):
    body = decode_entities(strip_wire(desc))
    w = words(body)
    if len(w) < 22:
        return None
    cut = int(len(w) * rng.uniform(0.4, 0.6))
    return decode_entities(title), " ".join(w[:cut]).rstrip(".,;") + "..."


# ---------------------------------------------------------------- hard-negative transforms
# Typed gazetteer so a swap stays plausible: a country becomes another country, a company another company.
GAZETTEER = {
    "country": ["Afghanistan", "Australia", "Brazil", "Britain", "Canada", "China", "Egypt", "France", "Germany",
                "India", "Indonesia", "Iran", "Iraq", "Israel", "Italy", "Japan", "Kenya", "Mexico", "Myanmar",
                "Nigeria", "North Korea", "Pakistan", "Russia", "Saudi Arabia", "South Africa", "South Korea",
                "Spain", "Sudan", "Syria", "Taiwan", "Thailand", "Turkey", "Ukraine", "Venezuela", "Vietnam"],
    "city": ["Athens", "Baghdad", "Beijing", "Berlin", "Boston", "Chicago", "Fallujah", "Gaza", "Hong Kong",
             "Jerusalem", "Kabul", "London", "Los Angeles", "Madrid", "Moscow", "Mumbai", "Paris", "Seoul",
             "Sydney", "Tokyo", "Toronto"],
    "company": ["AMD", "AOL", "Airbus", "Amazon", "Apple", "AstraZeneca", "Boeing", "Cisco", "Citigroup", "Dell",
                "Disney", "Dow Jones", "eBay", "Ford", "General Motors", "Google", "Hewlett-Packard", "IBM", "Intel",
                "Merck", "Microsoft", "Motorola", "Nokia", "Oracle", "PeopleSoft", "Pfizer", "Samsung", "Siemens",
                "Sony", "Sun Microsystems", "Time Warner", "Toyota", "Verizon", "Wal-Mart", "Yahoo"],
    "nfl_team": ["Broncos", "Colts", "Cowboys", "Eagles", "Jaguars", "Jets", "Packers", "Patriots", "Raiders",
                 "Rams", "Steelers", "Vikings"],
    "mlb_team": ["Angels", "Astros", "Braves", "Cubs", "Dodgers", "Mets", "Padres", "Red Sox", "Twins", "Yankees"],
    "nba_team": ["Celtics", "Knicks", "Lakers", "Nets", "Pistons", "Spurs", "Suns"],
    "football_club": ["Arsenal", "Barcelona", "Chelsea", "Liverpool", "Manchester United", "Real Madrid"],
}


def _find(name, text):
    return re.search(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", text)


def t_different_entity(title, desc, rng):
    t, d = decode_entities(title), decode_entities(strip_wire(desc))
    hits = [(kind, name) for kind, names in GAZETTEER.items() for name in names if _find(name, t)]
    if not hits:
        return None
    kind, target = hits[int(rng.integers(len(hits)))]
    options = [n for n in GAZETTEER[kind] if n != target and not _find(n, t) and not _find(n, d)]
    new = options[int(rng.integers(len(options)))]
    pat = re.compile(r"(?<![\w-])" + re.escape(target) + r"(?![\w-])")
    return pat.sub(new, t), pat.sub(new, d)


def _change_number(m, rng):
    raw = m.group(1)
    v = float(raw.replace(",", ""))
    if 1900 <= v <= 2030 and "." not in raw:  # leave years alone
        return raw
    f = rng.choice([rng.uniform(0.35, 0.8), rng.uniform(1.3, 2.6)])
    nv = v * f
    if "." in raw:
        out = f"{nv:.{len(raw.split('.')[1])}f}"
    else:
        nv = max(int(round(nv)), 0 if v == 0 else 1)
        if nv == int(v):
            nv += 1
        out = f"{nv:,}" if "," in raw else str(nv)
    return out


def t_different_facts(title, desc, rng):
    t, d = decode_entities(title), decode_entities(strip_wire(desc))
    n_num = len(NUMBER_RE.findall(t + " " + d))
    t2, a = replace_words(t, DIRECTION, rng)
    d2, b = replace_words(d, DIRECTION, rng)
    t2 = NUMBER_RE.sub(lambda m: _change_number(m, rng), t2)
    d2 = NUMBER_RE.sub(lambda m: _change_number(m, rng), d2)
    day = re.search(r"\b(" + "|".join(DAYS) + r")\b", d2)
    if day:
        d2 = d2.replace(day.group(1), rng.choice([x for x in DAYS if x != day.group(1)]))
    if a + b == 0 and n_num == 0:
        return None
    if a + b + n_num < 2 or (t2 == t and d2 == d):
        return None
    return t2, d2


HEADLINE_DROP = {"the", "a", "an", "has", "have", "had", "is", "are", "was", "were", "been", "its", "their", "will", "be"}
HEADLINE_TENSE = {"said": "says", "announced": "announces", "filed": "files", "reported": "reports",
                  "agreed": "agrees", "plans": "plans", "launched": "launches", "won": "wins", "named": "names",
                  "posted": "posts", "signed": "signs", "warned": "warns", "rose": "rise", "fell": "fall"}

TRANSFORMS = {"formatting_only": t_formatting_only, "wire_republish": t_wire_republish,
              "paraphrase": t_paraphrase, "restructured": t_restructured, "headline_rewrite": t_headline_rewrite,
              "partial_content": t_partial_content, "different_facts": t_different_facts}


def combined(title, desc):
    return f"{title} {desc}".strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-rows", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seed-fraction", type=float, default=0.25,
                    help="share of gold pairs marked 'seed' (simulated human-reviewed labels)")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    src = pd.read_csv(SRC)
    src = src.dropna(subset=["Title", "Description"])
    src = src[src["Description"].str.split().str.len() >= 15]
    base = src.sample(n=args.base_rows, random_state=args.seed).reset_index(drop=True)
    print(f"base: {len(base):,} rows from {os.path.basename(SRC)}")

    candidates = list(rng.permutation(len(base)))
    used, injected, pairs = set(), [], []

    def take(pattern, n):
        made = 0
        for i in candidates:
            if made >= n:
                break
            if i in used:
                continue
            r = base.iloc[i]
            if pattern == "different_entity":
                res = t_different_entity(r["Title"], r["Description"], rng)
            else:
                res = TRANSFORMS[pattern](r["Title"], r["Description"], rng)
            if res is None:
                continue
            t, d = res
            if normalise(combined(t, d)) == normalise(combined(r["Title"], r["Description"])) and pattern != "formatting_only":
                continue
            used.add(i)
            injected.append({"Class Index": r["Class Index"], "Title": t, "Description": d,
                             "_source": i, "_pattern": pattern})
            made += 1
        print(f"  {pattern:<17} {made:>3} rows" + ("" if made == n else f"  (wanted {n})"))

    for pattern, n in COUNTS.items():
        take(pattern, n)

    # append injected rows (shuffled among themselves) after the base rows
    inj = pd.DataFrame(injected).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    inj["_row"] = np.arange(len(base), len(base) + len(inj))
    full = pd.concat([base, inj[["Class Index", "Title", "Description"]]], ignore_index=True)
    texts = [combined(t, d) for t, d in zip(full["Title"], full["Description"])]
    for source, row, pattern in zip(inj["_source"], inj["_row"], inj["_pattern"]):
        pairs.append({"row_a": int(source), "row_b": int(row), "label": int(pattern in DUPLICATE), "pattern": pattern})

    # related_topic negatives: real base articles of the same class, moderately similar
    print("  related_topic     embedding base rows ...")
    vec = encode([texts[i] for i in range(len(base))])
    sims = vec @ vec.T
    np.fill_diagonal(sims, -1)
    cls = base["Class Index"].to_numpy()
    cand = []
    for i in range(len(base)):
        for j in np.argsort(-sims[i])[:15]:
            if j > i and cls[i] == cls[j] and 0.55 <= sims[i, j] <= 0.78:
                cand.append((float(sims[i, j]), i, int(j)))
    rng.shuffle(cand)
    taken, rel = set(), 0
    for s, i, j in cand:
        if rel >= RELATED_TOPIC_PAIRS:
            break
        if i in taken or j in taken or i in used or j in used:
            continue
        taken |= {i, j}
        pairs.append({"row_a": i, "row_b": j, "label": 0, "pattern": "related_topic"})
        rel += 1
    print(f"  related_topic     {rel:>3} pairs")

    gold = pd.DataFrame(pairs)
    gold["text_a"] = [texts[i] for i in gold.row_a]
    gold["text_b"] = [texts[i] for i in gold.row_b]
    gold["split"] = "test"
    for _, g in gold.groupby("pattern"):
        k = max(1, int(round(len(g) * args.seed_fraction)))
        gold.loc[g.sample(n=k, random_state=args.seed).index, "split"] = "seed"
    gold = gold.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    gold.insert(0, "pair_id", np.arange(1, len(gold) + 1))

    truth = {"description": "AG News semantic-duplicate benchmark. Base rows are an untouched sample of the AG News "
                            "test set; rows from base_rows onwards were derived from one base row each.",
             "source": "sample_data/ag_news_test.csv", "seed": args.seed, "base_rows": len(base),
             "total_rows": len(full), "row_index": "0-based row position in ag_news_semantic_dup_sample.csv",
             "duplicate_patterns": sorted(DUPLICATE),
             "not_duplicate_patterns": ["different_entity", "different_facts", "related_topic"],
             "pairs": {p: g[["row_a", "row_b"]].values.tolist() for p, g in gold.groupby("pattern")}}

    full.to_csv(os.path.join(OUT_DIR, "ag_news_semantic_dup_sample.csv"), index=False)
    gold.to_csv(os.path.join(OUT_DIR, "ag_news_semantic_dup_pairs.csv"), index=False)
    with open(os.path.join(OUT_DIR, "ag_news_semantic_dup_truth.json"), "w", encoding="utf-8") as f:
        json.dump(truth, f, indent=1)
    print(f"wrote {len(full):,} rows ({len(inj)} appended) and {len(gold)} gold pairs "
          f"({int(gold.label.sum())} duplicate, {int((gold.label == 0).sum())} not) to sample_data/")


if __name__ == "__main__":
    main()
