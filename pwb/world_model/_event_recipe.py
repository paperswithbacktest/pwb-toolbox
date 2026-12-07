"""Dated issuer links from 8-K filings and realised earnings surprises."""

from base64 import b32encode
from hashlib import sha256

import pandas as pd

from ._pit import NEW_YORK
from ._recipes import EVENT_RECIPE_METHOD

DISCLOSURES = "Stocks-Daily-Disclosures8K"
TEXT = "Stocks-Daily-Text8K"
EARNINGS = "Stocks-Weekly-EarningSurprise"


def _event_id(kind, key):
    digest = sha256(f"pwb_event:{kind}:{key}".encode("utf-8")).digest()
    return "E" + b32encode(digest).decode("ascii")[:12]


def _publication(series):
    day = pd.to_datetime(series, errors="coerce").dt.normalize()
    return (day + pd.Timedelta(hours=23, minutes=59, seconds=59)).dt.tz_localize(NEW_YORK).dt.tz_convert("UTC")


def _disclosure_records(disclosures, text, cutoff):
    by_doc = {}
    for source, frame in ((TEXT, text), (DISCLOSURES, disclosures)):
        if frame.empty:
            continue
        frame = frame.dropna(subset=["accession_number", "cik", "date"]).copy()
        frame["known_at"] = _publication(frame["date"])
        for accession, records in frame[frame["known_at"] <= cutoff].groupby("accession_number"):
            target = by_doc.setdefault(accession, [])
            target.append((source, records))
    for accession, groups in by_doc.items():
        ciks = {str(cik).zfill(10) for _, part in groups for cik in part["cik"]}
        days = {pd.Timestamp(value).normalize() for _, part in groups for value in part["date"]}
        if len(ciks) != 1 or len(days) != 1:
            continue
        source, part = groups[-1]
        date, = days
        known_at = max(p["known_at"].max() for _, p in groups)
        paths = []
        if source == DISCLOSURES:
            keys = ["primary_category", "secondary_category", "tertiary_category"]
            for row in part.reindex(columns=keys).itertuples(index=False, name=None):
                path = "/".join(str(value) for value in row if pd.notna(value) and value)
                if path and path not in paths:
                    paths.append(path)
        symbols = sorted({str(s) for s in part["symbol"].dropna() if s})
        ticker = f"ticker{'s' if len(symbols) > 1 else ''} {' '.join(symbols)}" if symbols else "no ticker"
        evidence = f"8-K filed {date.date().isoformat()}, {ticker}: " + "; ".join(paths)
        yield dict(key=accession, date=date, observation=known_at, identity=next(iter(ciks)),
                   evidence=evidence, source=source, kind="8k", scheme="cik")


def _earnings_records(frame, cutoff):
    if frame.empty:
        return
    values = frame.dropna(subset=["symbol", "date_pub", "datetime", "eps_surprise"]).copy()
    values["announcement_at"] = _publication(values["date_pub"])
    values["snapshot_at"] = _publication(values["datetime"])
    available = values[(values["announcement_at"] <= cutoff) & (values["snapshot_at"] <= cutoff)]
    available = available.sort_values("snapshot_at", kind="stable").drop_duplicates(["symbol", "date_pub"], keep="last")
    for row in available.itertuples(index=False):
        day = pd.Timestamp(row.date_pub).normalize()
        yield dict(key=f"{row.symbol}:{day.date().isoformat()}", date=day,
                   observation=max(row.announcement_at, row.snapshot_at), identity=row.symbol,
                   evidence=f"Earnings announced {day.date().isoformat()}, EPS surprise {row.eps_surprise}.",
                   source=EARNINGS, kind="earnings", scheme="ticker_us")


def recipe(disclosures, text, earnings, cutoff, resolve_panel, first_known):
    """Date each edge by the observation, identity link and entity registration."""
    disclosures = list(_disclosure_records(disclosures, text, cutoff))
    earnings = list(_earnings_records(earnings, cutoff))
    linked = []
    for scheme, events in (("cik", disclosures), ("ticker_us", earnings)):
        if not events:
            continue
        resolved = resolve_panel([r["identity"] for r in events], [r["date"] for r in events],
                                 scheme=scheme, pairs=True, as_of=cutoff, details=True)
        for event, destination in zip(events, resolved.itertuples(index=False)):
            if pd.isna(destination.entity_id) or pd.isna(destination.known_at):
                continue
            linked.append((event, destination))
    if not linked:
        return pd.DataFrame()
    registered = first_known(sorted({dest.entity_id for _, dest in linked}))
    rows = []
    for event, destination in linked:
        registration = registered.get(destination.entity_id)
        if pd.isna(registration):
            continue
        # The exclusive next-day bound follows from the reported event date.
        known_at = max(event["observation"], destination.known_at, registration)
        if known_at > cutoff:
            continue
        evidence = event["evidence"]
        rows.append(dict(src=_event_id(event["kind"], event["key"]), dst=destination.entity_id,
                         relation="concerns", weight=1.0, sign=None, valid_from=event["date"],
                         valid_to=event["date"] + pd.Timedelta(days=1), known_at=known_at,
                         source=event["source"], source_doc=event["key"],
                         confidence=destination.confidence, method=EVENT_RECIPE_METHOD,
                         evidence=evidence if len(evidence) <= 300 else evidence[:299].rstrip() + "…"))
    return pd.DataFrame.from_records(rows)
