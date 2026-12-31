"""Sector personas: how each GICS sector hedges, and about what.

Two measured layers, written to results/sector_language.json for the
explorer's "sector personas" section:

OUTCOMES (2013+ panel + price/EPS outcomes, same filters and winsorizing
as scripts/export_web_data.py): per sector, next-quarter TTM EPS growth
after that sector's heaviest-hedging calls (top quintile of the
within-company density z) vs its calmest (bottom quintile), and the
demeaned next-quarter return gap for the same split. This is the
headline decile story re-cut per sector.

LANGUAGE (recent executive Q&A only — the committed RAG index,
data/processed/rag_index/chunks.jsonl.gz, last ~6 quarters): sentences
where an executive uses a hedging term, mined for what the hedging is
ABOUT. Topics are unigrams/bigrams of content words inside hedged
sentences, ranked by lift vs other sectors' hedged sentences, and each
topic keeps real example sentences with ticker/quarter attribution. A
topic must appear across several distinct companies so single-company
vocabulary (product names, executives) cannot rank.

Usage: python -m scripts.analyze_sector_language
"""

import gzip
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from earnings_signals.lexicon import load_uncertainty_terms

PANEL = "data/processed/sp500_uncertainty_features.parquet"
PRICES = "data/processed/price_outcomes.parquet"
RECENT = "data/processed/recent_uncertainty_signals.parquet"
CHUNKS = "data/processed/rag_index/chunks.jsonl.gz"
META = "data/processed/rag_index/meta.json"
OUT = "results/sector_language.json"

MIN_QA_TOKENS = 500
WINSOR_PCT = 0.01
QUINTILE = 0.2
TOP_TOPICS = 12
MIN_TOPIC_TICKERS = 5  # a topic must be hedged about by >= this many companies
MIN_TOPIC_COUNT = 12
EXAMPLES_PER_TOPIC = 3

# Industry drill-down: a GICS industry is shown when it has real breadth
# (a single-company "industry" is just that company renamed), and its
# thresholds are looser because cells are smaller.
MIN_IND_CALLS = 60
MIN_IND_COMPANIES = 2
MIN_IND_SPLIT = 15  # min obs in each of heavy/calm before quoting the split
IND_TOP_TOPICS = 8
MIN_IND_TOPIC_COUNT = 8
MIN_IND_TOPIC_TICKERS = 2
IND_EXAMPLES_PER_TOPIC = 2

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
# Safe-harbor / disclaimer boilerplate: legally mandated hedging, not an
# executive's own. Sentences matching these are excluded from topic mining.
SAFE_HARBOR = re.compile(
    r"forward-looking|safe harbor|sec filing|risk factors|press release"
    r"|undertake no obligation|actual results|non-gaap|reconciliation"
)
TOKEN = re.compile(r"[a-z][a-z-]*")  # no apostrophes: contractions are never topics

# Earnings-call boilerplate and function words. Hedging terms themselves are
# excluded separately (they are the trigger, not the topic).
_STOP_TEXT = """
a about above after again all also am an and any are as at be because been
before being below between both but by can did do does doing down during each
few for from further had has have having he her here hers him his how i if in
into is it its itself just me more most my no nor not now of off on once only
or other our ours out over own same she so some such than that the their them
then there these they this those through to too under until up very was we
were what when where which while who whom why will with you your yours
think thinking thought know really going go goes gone get gets getting got
want wanted say said saying see seen look looking looked make makes making
made take takes taking took give given right okay yeah yes thanks thank
question questions answer guys bit lot little kind sort terms side point
number numbers level levels time times way ways thing things obviously
course talked talk talking mentioned mention call calls today yesterday
quarter quarters year years half fourth third second first q1 q2 q3 q4
fiscal month months week weeks day days ahead forward prior next last
one two three four five six seven eight nine ten lots couple
business businesses company companies team teams folks people customer
customers client clients market markets guidance outlook results result
revenue revenues earnings growth margin margins basis percent percentage
billion million dollars dollar
good great strong strongly well better best positive nice pleased happy
continue continued continuing continues still able come comes coming came
new big small high higher low lower long short full part lots overall
across around through versus relative compared compare driven drive drives
driving start started starting end ended ending work working worked
important key focus focused focusing area areas opportunity opportunities
would could should like back expect expected expecting expectations even
much many pretty actually certainly basically essentially generally
don didn doesn isn aren wasn weren couldn wouldn shouldn won hasn haven
ain gonna wanna
potentially materially subject upon cause statements filings remarks
recall happen happens happened slightly minus plus
indeed something anything everything somewhat perhaps earlier later
additional actions regarding certain especially specifically frankly
honestly candidly broadly largely always let stuff beginning
conversations confident comfortable
jeff jim john mike michael dave david scott steve steven tom bob bill
rich richard andrew brian kevin chris matt mark paul gary greg doug dan
larry ken jen jennifer karen mary sue lisa nick tony joe jason ryan eric
"""
STOP = set(_STOP_TEXT.split())


def winsorize(s: pd.Series) -> pd.Series:
    lo, hi = s.quantile([WINSOR_PCT, 1 - WINSOR_PCT])
    return s.clip(lo, hi)


def sector_outcomes() -> tuple[dict[str, dict], dict[str, list[dict]]]:
    """Per-sector (and per-industry) EPS growth and demeaned return after
    heavy vs calm hedging. Returns (sector stats, sector -> industry rows)."""
    df = pd.read_parquet(PANEL)
    df = df[df["qa_isolated"] & (df["total_tokens_qa"] >= MIN_QA_TOKENS)].copy()
    df["eps_w"] = winsorize(df["eps_ttm_growth_next_q"])
    prices = pd.read_parquet(PRICES)
    m = prices.merge(
        df[["ticker", "sector", "industry", "datacqtr", "uncertainty_density_qa", "eps_w"]].dropna(
            subset=["uncertainty_density_qa", "sector"]
        ),
        on=["ticker", "datacqtr"],
        how="inner",
    )
    m["density_z"] = m.groupby("ticker")["uncertainty_density_qa"].transform(
        lambda s: (s - s.mean()) / s.std(ddof=0)
    )
    m = m.dropna(subset=["density_z"])
    m["ret_w"] = winsorize(m["ret_fwd_q"])
    m["ret_dm"] = m["ret_w"] - m.groupby("datacqtr")["ret_w"].transform("mean")
    out: dict[str, dict] = {}
    for sector, g in m.groupby("sector"):
        lo_cut, hi_cut = g["density_z"].quantile([QUINTILE, 1 - QUINTILE])
        heavy, calm = g[g["density_z"] >= hi_cut], g[g["density_z"] <= lo_cut]
        he, ce = heavy["eps_w"].dropna(), calm["eps_w"].dropna()
        hr, cr = heavy["ret_dm"].dropna(), calm["ret_dm"].dropna()
        out[sector] = {
            "calls": int(len(g)),
            "companies": int(g["ticker"].nunique()),
            "epsHeavy": round(float(he.mean()), 2) if len(he) > 30 else None,
            "epsCalm": round(float(ce.mean()), 2) if len(ce) > 30 else None,
            "retHeavy": round(float(hr.mean()), 2) if len(hr) > 30 else None,
            "retCalm": round(float(cr.mean()), 2) if len(cr) > 30 else None,
            "medianDensity": round(float(g["uncertainty_density_qa"].median()), 2),
        }

    industries: dict[str, list[dict]] = defaultdict(list)
    for (sector, industry), g in m.dropna(subset=["industry"]).groupby(["sector", "industry"]):
        n_cos = g["ticker"].nunique()
        if len(g) < MIN_IND_CALLS or n_cos < MIN_IND_COMPANIES:
            continue
        lo_cut, hi_cut = g["density_z"].quantile([QUINTILE, 1 - QUINTILE])
        he = g.loc[g["density_z"] >= hi_cut, "eps_w"].dropna()
        ce = g.loc[g["density_z"] <= lo_cut, "eps_w"].dropna()
        ok = len(he) >= MIN_IND_SPLIT and len(ce) >= MIN_IND_SPLIT
        industries[sector].append(
            {
                "name": industry,
                "calls": int(len(g)),
                "companies": int(n_cos),
                "epsHeavy": round(float(he.mean()), 2) if ok else None,
                "epsCalm": round(float(ce.mean()), 2) if ok else None,
                "medianDensity": round(float(g["uncertainty_density_qa"].median()), 2),
            }
        )
    for rows in industries.values():
        rows.sort(key=lambda r: -r["calls"])
    return out, dict(industries)


def sector_timeline() -> dict[str, list[dict]]:
    """Per-sector quarterly series: average hedging z (each call scored
    against its own company's history) and the average next-quarter EPS
    growth that followed those calls. This is the "communication leads
    performance over time" view — descriptive, aligned by calendar quarter.

    Panel rows (2013–2025Q1) carry both sides; recent-layer rows (dated by
    their actual call dates) extend the hedging side to the present, with
    EPS shown only once realized in the panel convention (so the newest
    bars have hedging but no outcome yet — honestly incomplete).
    """
    df = pd.read_parquet(PANEL)
    df = df[df["qa_isolated"] & (df["total_tokens_qa"] >= MIN_QA_TOKENS)].copy()
    df = df.dropna(subset=["sector", "uncertainty_density_qa"])
    df["eps_w"] = winsorize(df["eps_ttm_growth_next_q"])
    stats = df.groupby("ticker")["uncertainty_density_qa"].agg(["mean", "std"])
    df = df.join(stats, on="ticker")
    df["dz"] = (df["uncertainty_density_qa"] - df["mean"]) / df["std"]
    df = df.dropna(subset=["dz"])
    rows = df[["sector", "datacqtr", "dz", "eps_w"]].copy()
    panel_max = rows["datacqtr"].max()

    recent = pd.read_parquet(RECENT).dropna(subset=["earnings_date"])
    sec_lk = df.drop_duplicates("ticker").set_index("ticker")["sector"]
    recent = recent.join(stats, on="ticker").join(sec_lk.rename("sector"), on="ticker")
    recent = recent.dropna(subset=["sector", "mean", "std"])
    recent["dz"] = (recent["uncertainty_density_qa"] - recent["mean"]) / recent["std"]
    d = pd.to_datetime(recent["earnings_date"])
    recent["datacqtr"] = d.dt.year.astype(str) + "Q" + d.dt.quarter.astype(str)
    recent = recent[recent["datacqtr"] > panel_max]
    recent["eps_w"] = pd.NA
    rows = pd.concat([rows, recent[["sector", "datacqtr", "dz", "eps_w"]]])

    out: dict[str, list[dict]] = {}
    for sector, g in rows.groupby("sector"):
        series = []
        for q, gq in sorted(g.groupby("datacqtr"), key=lambda kv: kv[0]):
            if len(gq) < 8:  # too few calls for a sector-quarter average
                continue
            eps = gq["eps_w"].dropna()
            series.append(
                {
                    "q": q,
                    "z": round(float(gq["dz"].mean()), 2),
                    "eps": round(float(eps.mean()), 2) if len(eps) >= 8 else None,
                    "n": int(len(gq)),
                }
            )
        out[sector] = series
    return out


def iter_sentences(hedge_terms: set[str]):
    """Yield (hedged, sector, ticker, company, qlabel, speaker, sentence, tokens)
    for every executive-Q&A sentence in the index."""
    with gzip.open(CHUNKS, "rt", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            sector = c.get("sector")
            if not sector:
                continue
            qlabel = f"Q{c['quarter']} '{c['year'] % 100:02d}"
            for sent in SENT_SPLIT.split(c["text"]):
                low = sent.lower()
                if SAFE_HARBOR.search(low):
                    continue
                toks = TOKEN.findall(low)
                if len(toks) < 6:
                    continue
                hedged = bool(hedge_terms.intersection(toks))
                yield (
                    hedged,
                    sector,
                    c["ticker"],
                    c.get("company", ""),
                    qlabel,
                    c.get("speaker", ""),
                    sent.strip(),
                    toks,
                )


def topic_grams(toks: list[str], skip: set[str]) -> set[str]:
    """Content unigrams and truly-adjacent bigrams of a sentence (deduped).

    toks carries every word, short function words included, so a bigram is
    formed only from words that were actually next to each other — "persist
    in china" yields "china" but never the false bigram "persist china"."""
    ok = lambda t: len(t) >= 3 and t not in skip  # noqa: E731
    grams = {t for t in toks if ok(t)}
    for a, b in zip(toks, toks[1:], strict=False):
        if ok(a) and ok(b):
            grams.add(f"{a} {b}")
    return grams


def mine_topics(hedge_terms: set[str], industry_of: dict[str, str]):
    skip = STOP | hedge_terms
    count: dict[str, Counter] = defaultdict(Counter)  # sector -> hedged gram counts
    tickers: dict[tuple[str, str], set] = defaultdict(set)  # (sector, gram) -> tickers
    examples: dict[tuple[str, str], list[dict]] = defaultdict(list)
    sent_total: Counter = Counter()  # hedged sentences per sector
    gram_all: Counter = Counter()  # gram counts over ALL sentences (hedged or not)
    ind_count: dict[tuple[str, str], Counter] = defaultdict(Counter)
    ind_tickers: dict[tuple[str, str, str], set] = defaultdict(set)
    ind_examples: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    ind_sents: Counter = Counter()  # hedged sentences per (sector, industry)
    n_sent_all = 0
    for hedged, sector, ticker, company, qlabel, speaker, sent, toks in iter_sentences(hedge_terms):
        n_sent_all += 1
        grams = topic_grams(toks, skip)
        gram_all.update(grams)
        if not hedged:
            continue
        sent_total[sector] += 1
        industry = industry_of.get(ticker)
        if industry:
            ind_sents[(sector, industry)] += 1
        for g in grams:
            count[sector][g] += 1
            tickers[(sector, g)].add(ticker)
            ex = examples[(sector, g)]
            if len(ex) < 24 and 60 <= len(sent) <= 300:
                ex.append(
                    {
                        "t": ticker,
                        "co": company,
                        "q": qlabel,
                        "sp": speaker.title(),
                        "text": sent,
                    }
                )
            if industry:
                ind_count[(sector, industry)][g] += 1
                ind_tickers[(sector, industry, g)].add(ticker)
                iex = ind_examples[(sector, industry, g)]
                if len(iex) < 8 and 60 <= len(sent) <= 300:
                    iex.append(
                        {
                            "t": ticker,
                            "co": company,
                            "q": qlabel,
                            "sp": speaker.title(),
                            "text": sent,
                        }
                    )
    total_by_gram: Counter = Counter()
    for sector in count:
        total_by_gram.update(count[sector])
    grand_total = sum(sent_total.values())

    def propensity(g: str) -> float:
        return total_by_gram[g] / max(gram_all[g], 1)

    topics: dict[str, list[dict]] = {}
    for sector in count:
        rows = []
        for g, n in count[sector].items():
            if n < MIN_TOPIC_COUNT or len(tickers[(sector, g)]) < MIN_TOPIC_TICKERS:
                continue
            # lift of the gram's rate in this sector's hedged sentences vs
            # the rest of the corpus (add-one smoothed)
            rest_n = total_by_gram[g] - n
            rest_sents = grand_total - sent_total[sector]
            rate = n / sent_total[sector]
            rest_rate = (rest_n + 1) / max(rest_sents, 1)
            lift = rate / rest_rate
            rows.append((g, n, lift))
        # prefer distinctive topics; bigrams get a nudge (more interpretable)
        rows.sort(
            key=lambda r: (math.log(r[2]) + (0.35 if " " in r[0] else 0)) * math.log1p(r[1]),
            reverse=True,
        )
        picked, used_stems = [], set()
        for g, n, lift in rows:
            stems = {w.rstrip("s") for w in g.split()}
            if stems & used_stems:  # avoid "tariff" + "tariff impact" + "tariffs"
                continue
            used_stems |= stems
            exs = sorted(examples[(sector, g)], key=lambda e: len(e["text"]))
            # spread examples across companies
            seen, keep = set(), []
            for e in exs:
                if e["t"] in seen:
                    continue
                seen.add(e["t"])
                keep.append(e)
                if len(keep) == EXAMPLES_PER_TOPIC:
                    break
            picked.append(
                {
                    "term": g,
                    "n": n,
                    "companies": len(tickers[(sector, g)]),
                    "lift": round(lift, 1),
                    "examples": keep,
                }
            )
            if len(picked) == TOP_TOPICS:
                break
        topics[sector] = picked

    # Industry drill-down topics: what makes an industry's hedging distinctive
    # WITHIN its own sector (lift vs the rest of that sector's hedged
    # sentences), so "aircraft" belongs to Aerospace & Defense rather than to
    # Industrials at large.
    ind_topics: dict[str, dict[str, list[dict]]] = defaultdict(dict)
    for (sector, industry), grams_c in ind_count.items():
        n_ind = ind_sents[(sector, industry)]
        rest_sents = sent_total[sector] - n_ind
        if n_ind < 40 or rest_sents < 40:
            continue
        rows = []
        for g, n in grams_c.items():
            if n < MIN_IND_TOPIC_COUNT:
                continue
            if len(ind_tickers[(sector, industry, g)]) < MIN_IND_TOPIC_TICKERS:
                continue
            rest_n = count[sector][g] - n
            lift = (n / n_ind) / ((rest_n + 1) / rest_sents)
            if lift < 1.5:
                continue
            rows.append((g, n, lift))
        rows.sort(
            key=lambda r: (math.log(r[2]) + (0.35 if " " in r[0] else 0)) * math.log1p(r[1]),
            reverse=True,
        )
        picked, used_stems = [], set()
        for g, n, lift in rows:
            stems = {w.rstrip("s") for w in g.split()}
            if stems & used_stems:
                continue
            used_stems |= stems
            exs = sorted(ind_examples[(sector, industry, g)], key=lambda e: len(e["text"]))
            seen, keep = set(), []
            for e in exs:
                if e["t"] in seen:
                    continue
                seen.add(e["t"])
                keep.append(e)
                if len(keep) == IND_EXAMPLES_PER_TOPIC:
                    break
            picked.append(
                {
                    "term": g,
                    "n": n,
                    "companies": len(ind_tickers[(sector, industry, g)]),
                    "lift": round(lift, 1),
                    "examples": keep,
                }
            )
            if len(picked) == IND_TOP_TOPICS:
                break
        if picked:
            ind_topics[sector][industry] = picked

    # Shared worries: topics hedged about across the whole market (>= 7
    # sectors), ranked by hedge propensity — of all the sentences where the
    # topic comes up, how often do executives hedge? This is where
    # economy-wide themes (tariffs, macro, fx) show up, which the per-sector
    # lift ranking rightly suppresses.
    sector_presence: Counter = Counter()
    for sector in count:
        for g in count[sector]:
            if count[sector][g] >= 5:
                sector_presence[g] += 1
    shared_rows = sorted(
        ((g, n) for g, n in total_by_gram.items() if sector_presence[g] >= 7 and n >= 60),
        key=lambda r: propensity(r[0]) * math.log1p(r[1]),
        reverse=True,
    )
    shared, used_stems = [], set()
    for g, n in shared_rows:
        stems = {w.rstrip("s") for w in g.split()}
        if stems & used_stems:
            continue
        used_stems |= stems
        all_ex = []
        for sector in count:
            all_ex.extend(examples.get((sector, g), [])[:1])
        all_ex.sort(key=lambda e: len(e["text"]))
        shared.append(
            {
                "term": g,
                "n": n,
                "hedgeRate": round(propensity(g), 2),
                "examples": all_ex[:EXAMPLES_PER_TOPIC],
            }
        )
        if len(shared) == TOP_TOPICS:
            break
    return topics, dict(sent_total), shared, dict(ind_topics), dict(ind_sents)


def main() -> None:
    hedge_terms = load_uncertainty_terms()
    outcomes, industries = sector_outcomes()
    timeline = sector_timeline()
    panel = pd.read_parquet(PANEL)[["ticker", "industry"]].dropna()
    industry_of = panel.drop_duplicates("ticker").set_index("ticker")["industry"].to_dict()
    topics, hedged_sents, shared, ind_topics, ind_sents = mine_topics(hedge_terms, industry_of)
    scope = json.loads(Path(META).read_text(encoding="utf-8")).get("scope", "recent quarters")
    sectors = []
    for sector in sorted(outcomes):
        inds = []
        for row in industries.get(sector, []):
            inds.append(
                {
                    **row,
                    "hedgedSentences": ind_sents.get((sector, row["name"]), 0),
                    "topics": ind_topics.get(sector, {}).get(row["name"], []),
                }
            )
        sectors.append(
            {
                "name": sector,
                **outcomes[sector],
                "hedgedSentences": hedged_sents.get(sector, 0),
                "topics": topics.get(sector, []),
                "timeline": timeline.get(sector, []),
                "industries": inds,
            }
        )
    payload = {"languageScope": scope, "sectors": sectors, "shared": shared}
    Path(OUT).write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"wrote {OUT}: {len(sectors)} sectors")
    print("  shared worries:", ", ".join(t["term"] for t in shared))
    for s in sectors:
        tops = ", ".join(t["term"] for t in s["topics"][:5])
        n_ind = len(s["industries"])
        n_ind_topics = sum(1 for i in s["industries"] if i["topics"])
        print(
            f"  {s['name']:<24} calls={s['calls']:>5} hedgedSents={s['hedgedSentences']:>6} "
            f"epsHeavy={s['epsHeavy']} epsCalm={s['epsCalm']} "
            f"inds={n_ind}({n_ind_topics} w/topics) | {tops}"
        )


if __name__ == "__main__":
    main()
