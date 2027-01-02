"""Per-symbol trading costs for the backtest harness.

Costs are read from measured data where it exists, and only estimated where it
does not. That order matters: the estimator this module used to rely on is
unusable on liquid names, and it was the only source.

What was wrong with estimating
------------------------------
The previous version ran Roll (1984) on daily returns inside what it called a
Gibbs sampler, then divided the result by ten. Three things were wrong, each
measured:

* **The sampler was not one.** It drew trade directions from
  ``np.random.normal(loc=c, scale=sqrt(sigma_u))`` -- a law that does not depend
  on the data. The regression on those random signs returns a slope of ~0, the
  residuals are the raw returns again, and ``c`` is recomputed identically every
  iteration. On a 2 000-point simulation Roll gives 0.001577 and the "Gibbs"
  0.001576: a 0.10 % difference for 1 000 iterations.

* **Roll cannot work on daily bars for liquid names.** The quantity sought is
  ``-(s/2)^2`` and the noise in estimating a lag-1 autocovariance is ``σ²/√n``.
  For a 2 %-daily-vol stock with a 2 bp spread the noise is six times the
  signal, and ``sqrt(max(0, -cov))`` then returns exactly zero. Measured on the
  9 060 US names with 240+ sessions in 2024: **54.7 % of names above $50 priced
  at zero**, and where it did return a number it said 32 bp against 12 bp
  actually measured from quotes. Below $5 it lands on 176.5 bp against 175 --
  right, but only because that is the one regime where the spread dominates
  volatility.

* **A zero estimate was kept as a zero cost.** ``0.0`` is finite, so it was
  stored rather than replaced by the pool median: half the liquid universe
  traded free. "No estimate" and "no cost" are different statements and are now
  kept apart -- ``roll_half_spread`` returns ``None``.

The division by ten had no justification anywhere in the code and is gone.

What replaces it
----------------
``paperswithbacktest/Stocks-Yearly-TransactionCostParams`` carries a spread per
symbol **and per year**, measured on trades and quotes. That fixes the zeros,
the factor of three, and the staleness: one estimate computed on 2020+ data was
being applied to thirty-five years of history, across the 2001 decimalisation
that changed spreads by an order of magnitude.

Coverage, measured: **99.4 %** of the symbols in the merged daily panel, and
**94.4 %** of symbol mentions weighted by how often strategies cite them. Roll
is now a genuine fallback rather than the main path.

Every lookup reports which source answered, so a backtest can say whether a
break-even rests on a measurement or on an estimate.
"""

from __future__ import annotations

from collections import namedtuple
import os
import re

import numpy as np
import pandas as pd

from ..datasets import get_pricing, superset_reads
from ..datasets import prepared_cache as _prepared
from ..datasets import revisions as _revisions
from ..datasets.revisions import DatasetRevisionError
from ..engine import load as _load_engine

bt = _load_engine()  # Tradewind by default, backtrader on request; see pwb.engine

_MIN_OBS = 5  # need at least this many returns to attempt Roll
_EPS = 1e-12

# Spread source, cheapest and most trustworthy first.
SOURCE_MEASURED = "measured"      # from the per-year dataset
SOURCE_ROLL = "roll"              # estimated from daily closes
SOURCE_DEFAULT = "default"        # pool median, or the floor below
SOURCE_EXTRAPOLATED = "extrapolated"  # nearest vintage, more than max_gap away

# Used when nothing else answers: one basis point each way.
FALLBACK_HALF_SPREAD = 1e-4

COST_PARAMS_REPO = "paperswithbacktest/Stocks-Yearly-TransactionCostParams"
FUTURES_PARAMS_REPO = "paperswithbacktest/Futures-Yearly-FrontMonthCostParams"
FOREX_PARAMS_REPO = "paperswithbacktest/Forex-Yearly-TransactionCostParams"
CRYPTO_PARAMS_REPO = "paperswithbacktest/Cryptocurrencies-Yearly-TransactionCostParams"

# The two currency tables, keyed by the price repository whose legs they price.
# Forex is measured from quotes over London and New York hours; crypto is the
# Roll estimate on consolidated prints (the vendor has no crypto quotes). Both
# are keyed by pair, base then quote (``EURUSD``, ``BTCUSD``), see
# ``_currency_keys`` for how a PWB symbol is spelled against them.
CURRENCY_REPOS = {
    "Forex-Daily-Price": FOREX_PARAMS_REPO,
    "Cryptocurrencies-Daily-Price": CRYPTO_PARAMS_REPO,
}

# PWB's futures tickers carry Bloomberg-style roots; the measured table is keyed
# by the exchange's own. Same contract, different code -- and that is checked on
# the 2022 average price, not on the codes looking alike:
#
#   W1   904.69 / ZW   874.91  (+3.4 %)   S1  1513.66 / ZS 1513.51  (+0.0 %)
#   C1   683.99 / ZC   677.82  (+0.9 %)   O1   536.30 / ZO  532.30  (+0.8 %)
#   RR1   16.71 / ZR    16.72  (-0.1 %)   LC1  142.45 / LE  144.64  (-1.5 %)
#   LH1   97.15 / HE    98.04  (-0.9 %)   FC1  173.65 / GF  174.85  (-0.7 %)
#   CO1   96.73 / BZ    97.37  (-0.7 %)   XB1    2.86 / RB    2.99  (-4.3 %)
#
# Without this, every one of those legs fell through to the off-class floor:
# **661 of the 2 086 futures symbol uses in the strategy corpus**, charged 2 bp
# round trip against 6.29 bp measured for wheat, 7.89 for RBOB, 35.00 for rough
# rice and 60.61 for oats -- three to thirty times too little, and worst exactly
# where it matters most, on the thin contracts a backtest can appear to trade
# freely.
#
# Not mapped, on purpose:
#   * the ICE softs -- SB sugar, KC coffee, CC cocoa, CT cotton, JO orange
#     juice. The vendor's futures feed is CME-only, so they are absent from the
#     table under any code; they keep the floor and keep the `default` label,
#     which is the honest reading.
#   * LB lumber. PWB's series averages 786.82 in 2022 against 682.91 for LBR,
#     a 15.2 % gap: the contract was respecified and the two are not the same
#     instrument. A plausible code is not a measurement.
#   * P palladium, which PWB's commodity set does not carry at all.
FUTURES_ROOT_ALIASES = {
    "W": "ZW",    # Chicago wheat
    "S": "ZS",    # soybeans
    "C": "ZC",    # corn
    "O": "ZO",    # oats
    "RR": "ZR",   # rough rice
    "LC": "LE",   # live cattle
    "LH": "HE",   # lean hogs
    "FC": "GF",   # feeder cattle
    "CO": "BZ",   # Brent
    "XB": "RB",   # RBOB gasoline
}

# The cost table is measured on US equity venues -- the consolidated quotes of
# every US-listed security, preferred shares, warrants and structured products
# included -- so only these feeds may be answered from it. Every other class
# has to fall through.
EQUITY_REPOS = (
    "Stocks-Daily-Price",
    "ETFs-Daily-Price",
    "Preferreds-Daily-Price",
    "Warrants-Daily-Price",
    "StructuredProducts-Daily-Price",
)

# ``get_pricing``'s own suffix map, repeated rather than imported: the lookup
# has to agree with how the prices were actually routed, and a divergence here
# would be silent.
_SUFFIX_REPOS = {
    "CRP": "Cryptocurrencies-Daily-Price",
    "STK": "Stocks-Daily-Price",
    "CMD": "Commodities-Daily-Price",
    "IDX": "Indices-Daily-Price",
    "ETF": "ETFs-Daily-Price",
    "FXR": "Forex-Daily-Price",
    "BND": "Bonds-Daily-Price",
    "CRYPTO": "Cryptocurrencies-Daily-Price",
}

Cost = namedtuple("Cost", "symbol half_spread source year")


# --------------------------------------------------------------------------- #
# Estimation (fallback only)
# --------------------------------------------------------------------------- #

def roll_half_spread(price_changes) -> float | None:
    """Roll (1984) half-spread from the lag-1 autocovariance of price changes.

    Returns ``None`` -- not zero -- when the autocovariance is non-negative, so
    an absent estimate cannot be mistaken for a free trade. On daily bars that
    happens for roughly half of liquid names.
    """
    pc = np.asarray(price_changes, dtype=float)
    pc = pc[np.isfinite(pc)]
    if pc.size < max(3, _MIN_OBS):
        return None
    lead, lag = pc[1:], pc[:-1]
    cov = float(((lead - lead.mean()) * (lag - lag.mean())).mean())
    if not np.isfinite(cov) or cov >= 0:
        return None
    return float(np.sqrt(-cov))


# --------------------------------------------------------------------------- #
# Measured parameters
# --------------------------------------------------------------------------- #

def _read_hub_table(repo_id: str) -> pd.DataFrame:
    """Read a dataset's parquet shards straight from the Hub.

    Deliberately **not** via ``from datasets import load_dataset``. The papers
    repository carries its own ``datasets.py``, which shadows the Hugging Face
    package whenever a backtest runs from that directory -- the import then
    fails, this module falls back to Roll for every symbol, and the only trace
    is a printed warning. Going through ``huggingface_hub`` and pandas removes
    the name clash, and the table is one small parquet anyway.
    """
    import huggingface_hub

    token = os.getenv("HF_ACCESS_TOKEN")
    # A table pinned by ``PWB_DATASET_REVISIONS`` / ``dataset_revisions`` is read
    # at that commit; one that cannot be found raises, past the fallbacks below.
    from ..datasets import _hub_snapshot

    sha = _pinned_revision(repo_id, token)
    if sha is not None:
        sha, listed = _hub_snapshot(repo_id, token)
    else:
        listed = huggingface_hub.list_repo_files(repo_id, repo_type="dataset", token=token)
    files = [f for f in listed if f.startswith("data/") and f.endswith(".parquet")]
    if not files:
        raise FileNotFoundError(f"{repo_id} carries no parquet under data/")
    local = [
        huggingface_hub.hf_hub_download(repo_id, path, repo_type="dataset", token=token, revision=sha)
        for path in sorted(files)
    ]
    frames = [pd.read_parquet(path) for path in local]
    # The commit the files were read at, from the snapshot directory they sit
    # in: what the prepared-data cache keys the cost schedules on.
    shas = {m.group(1) for m in (_SNAPSHOT_SHA.search(p.replace(os.sep, "/")) for p in local) if m}
    _prepared.note_revision("table", repo_id, sha or (shas.pop() if len(shas) == 1 else None))
    return pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]


def _pinned_revision(repo_id: str, token):
    from ..datasets import _pinned_sha

    return _pinned_sha(repo_id, token)


_SNAPSHOT_SHA = re.compile(r"/snapshots/([0-9a-f]{40})/")


def _table_unavailable(repo_id: str, reason: str) -> None:
    """A cost table could not be read: the run is degraded (Roll, floor), and
    the prepared-data cache must neither serve it nor be fed by it."""
    _prepared.note_revision("table", repo_id, None)
    _prepared.note_degraded(f"{repo_id}: {reason}")


def _read_cost_table(repo_id: str) -> pd.DataFrame:
    """Read a cost table through the subscriber API when a key is set.

    Every other dataset in this package routes on ``PWB_API_KEY``; this module
    was the exception, and it was the exception in the one place where the
    consequence is not a missing table but a wrong price. A subscriber who sets
    ``PWB_API_KEY`` and no ``HF_ACCESS_TOKEN`` -- the documented way to use the
    API -- read nothing here, fell through to Roll on daily bars and then to
    ``FALLBACK_HALF_SPREAD``: **2 bp a round trip against the table's measured
    median of 37.8 bp**, charged silently. The cost of a missing token should be
    a failure to load, not a nineteen-fold discount.

    Nothing was needed on the backend: ``/v1/datasets/{name}`` is a generic
    proxy with no whitelist, so both tables were already being served -- the
    whole gap was this function.

    The Hub stays as the fallback rather than the other way round, and a failed
    API read falls back to it rather than raising, for the same reason: the
    alternative to a cost table is not an error the user sees, it is Roll on
    daily bars, which this module exists to replace.
    """
    if not os.getenv("PWB_API_KEY"):
        return _read_hub_table(repo_id)

    name = repo_id.split("/")[-1]
    try:
        from ..datasets import load_dataset

        frame = load_dataset(name)
        if frame is None or frame.empty:
            raise ValueError("the API returned an empty table")
        _prepared.note_revision("table", repo_id, _prepared.revision_of("api", name))
        return frame
    except Exception as exc:  # noqa: BLE001 - the Hub is still worth trying
        print(f"[costs] {name} unreachable through the API "
              f"({_redact(exc)}); trying the Hub")
        return _read_hub_table(repo_id)


# ``requests`` repeats the failing URL back inside its own exception message, and
# the API client passes the key as a query parameter, so an unredacted print puts
# the subscriber's key into every log and notebook that captured the warning.
_API_KEY_RE = re.compile(r"(pwb_api_key=)[^&\s]+")


def _redact(text) -> str:
    """The message with any ``pwb_api_key`` value replaced by stars."""
    return _API_KEY_RE.sub(r"\1***", str(text))


def _why_unreachable(repo_id: str, exc: Exception) -> str:
    """Why a Hub table could not be read, in terms the reader can act on.

    A gated dataset answers 401 without a token and 403 with one that has not
    accepted its terms, and ``huggingface_hub`` reports both as
    ``RepositoryNotFoundError: Repository Not Found``. Printed as-is, that reads
    as "this dataset does not exist", and the reader goes looking for a typo
    instead of visiting the dataset page -- while every spread silently falls
    back to Roll, the estimator this module exists to replace. The prices keep
    loading either way, so nothing else in the run looks wrong.
    """
    text = _redact(exc)
    gated = (type(exc).__name__ == "GatedRepoError"
             or "401" in text or "403" in text)
    if not gated:
        return f"{repo_id} unreachable ({text})"
    # Which of the two it is comes from whether a token was sent, not from the
    # status code: measured against the live gated repo, the refusal arrives as
    # ``GatedRepoError`` carrying a 401 either way, so reading the code would
    # tell a reader who has a token that they have none.
    if os.getenv("HF_ACCESS_TOKEN"):
        what = ("the token has not been granted access -- accept the terms at "
                f"https://huggingface.co/datasets/{repo_id}")
    elif os.getenv("PWB_API_KEY"):
        # The Hub is the second attempt in this case, so saying only "export a
        # token" would send a subscriber to fix the wrong credential.
        what = ("no token was sent, and the API refused the key that was -- "
                "check PWB_API_KEY, or accept the terms at "
                f"https://huggingface.co/datasets/{repo_id} and export "
                "HF_ACCESS_TOKEN")
    else:
        what = ("no token was sent -- accept the terms at "
                f"https://huggingface.co/datasets/{repo_id} and export "
                "HF_ACCESS_TOKEN")
    return f"{repo_id} is gated and {what}"


_PARAMS_CACHE: dict | None = None
_LAMBDA_CACHE: dict | None = None
_VINTAGE_CACHE: dict | None = None
_CURRENCY_CACHE: dict | None = None
_PIN_GENERATION = _revisions.generation()


def _forget_if_pins_changed() -> None:
    """Drop the tables read before the dataset pins last changed.

    The tables are read once per process; a pin set since (``run_strategy(
    dataset_revisions=...)``) or lifted must read them again at its revision.
    """
    global _PIN_GENERATION, _PARAMS_CACHE, _LAMBDA_CACHE, _VINTAGE_CACHE, _CURRENCY_CACHE
    global _UNIVERSE_CACHE, _FUTURES_CACHE
    generation = _revisions.generation()
    if generation != _PIN_GENERATION:
        _PIN_GENERATION = generation
        _PARAMS_CACHE = _LAMBDA_CACHE = _VINTAGE_CACHE = _CURRENCY_CACHE = None
        _UNIVERSE_CACHE = _FUTURES_CACHE = None


def load_cost_params(repo_id: str = COST_PARAMS_REPO) -> dict:
    """``{(symbol, year): spread_bps}`` from the Hub, loaded once per process.

    A missing or unreachable dataset is not fatal: the caller falls back to
    Roll, and says so.
    """
    global _PARAMS_CACHE
    _forget_if_pins_changed()
    if _PARAMS_CACHE is not None:
        _revisions.touch(repo_id)
        return _PARAMS_CACHE
    try:
        frame = _read_cost_table(repo_id)
        frame = frame[frame["spread_bps"].notna()]
        _PARAMS_CACHE = {
            (s, int(y)): float(v)
            for s, y, v in zip(frame["symbol"], frame["year"], frame["spread_bps"])
        }
    except DatasetRevisionError:
        raise  # a pin that cannot be honoured is not a degraded mode
    except Exception as exc:  # noqa: BLE001 - absence is a degraded mode, not a crash
        print(f"[costs] {_why_unreachable(repo_id, exc)}; falling back to Roll")
        _table_unavailable(repo_id, "falling back to Roll")
        _PARAMS_CACHE = {}
    return _PARAMS_CACHE


def measured_half_spread(symbol: str, year: int, params: dict | None = None):
    """Half of the measured spread, as a fraction of price, or ``None``.

    The dataset stores a full spread in basis points; a round trip crosses half
    of it on each side.
    """
    params = load_cost_params() if params is None else params
    spread_bps = params.get((symbol, int(year)))
    if spread_bps is None or not np.isfinite(spread_bps) or spread_bps <= 0:
        return None
    return float(spread_bps) / 2.0 / 1e4


def _nearest_year(symbol: str, year: int, params: dict, max_gap: int = 3):
    """Fall back to the closest year within ``max_gap`` for the same symbol.

    Spreads move slowly year to year; they do not survive a decade. Three years
    is close enough to be informative and short enough to stay on the same side
    of the 2001 decimalisation.
    """
    for gap in range(1, max_gap + 1):
        for candidate in (year - gap, year + gap):
            value = measured_half_spread(symbol, candidate, params)
            if value is not None:
                return value, candidate
    return None, None


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #

def get_cost_breakdown(symbols, start_date="2020-01-01", year=None) -> dict:
    """``{symbol: Cost}`` -- the half-spread and where it came from.

    ``year`` selects the measured vintage; it defaults to the year of
    ``start_date``. Pass the year of the slice being traded to get the spread
    that actually prevailed then, rather than today's.
    """
    if year is None:
        year = int(str(start_date)[:4])
    params = load_cost_params()

    out: dict[str, Cost] = {}
    needs_roll = []
    for symbol in symbols:
        value = measured_half_spread(symbol, year, params)
        if value is not None:
            out[symbol] = Cost(symbol, value, SOURCE_MEASURED, year)
            continue
        value, found_year = _nearest_year(symbol, year, params)
        if value is not None:
            out[symbol] = Cost(symbol, value, SOURCE_MEASURED, found_year)
        else:
            needs_roll.append(symbol)

    if needs_roll:
        out.update(_roll_for(needs_roll, start_date))

    # Anything still unresolved gets the median of what was resolved, which is
    # a statement about the universe rather than about the symbol -- so it is
    # labelled SOURCE_DEFAULT and never silently blended in.
    resolved = [c.half_spread for c in out.values() if c.source != SOURCE_DEFAULT]
    default = float(np.median(resolved)) if resolved else FALLBACK_HALF_SPREAD
    for symbol in symbols:
        if symbol not in out:
            out[symbol] = Cost(symbol, default, SOURCE_DEFAULT, year)
    return out


def _roll_for(symbols, start_date, period_years=None, extend=True) -> dict:
    """Estimate from daily closes, for the symbols the dataset does not cover.

    The prices are usually in memory already: ``run_strategy`` loaded them a
    moment ago with the same window, under a larger symbol set (the 249
    renamed tickers of a ``sp500`` universe are among its ~2 100 names).
    ``superset_reads`` lets this load take its rows from those shards instead
    of reading the 779 files a second time (4 s, measured on 0.1.49). The
    rows are the ones a fresh read gives; only the closes are used here, so
    an integer column changing dtype cannot reach the estimate.

    ``period_years`` -- the run read its panel one period at a time
    (``run_strategy(load_period_years=N)``), so the memo holds nothing to serve
    this load from: it is read by period too, the same rows. One read of the
    whole history of the 116 names a 1 422-stock universe leaves to Roll held
    +475 MB; by year, +83 MB (8 Dec 2026).
    """
    out: dict[str, Cost] = {}
    by_period = {"period_years": int(period_years)} if period_years else {}
    try:
        with superset_reads():
            df = get_pricing(
                symbol_list=list(symbols),
                fields=["open", "high", "low", "close"],
                start_date=start_date,
                extend=bool(extend),
                **by_period,
            )
    except Exception as exc:  # noqa: BLE001
        print(f"[costs] pricing unavailable for the Roll fallback ({exc})")
        _prepared.note_degraded("pricing unavailable for the Roll fallback")
        return out
    if df is None or df.empty:
        return out
    try:
        available = set(df.columns.get_level_values(0))
    except Exception:  # noqa: BLE001 - non-MultiIndex frame
        available = set(df.columns)

    for symbol in symbols:
        if symbol not in available:
            continue
        close = (
            pd.to_numeric(df[symbol].close, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        close = close[close > 0]
        if close.size < _MIN_OBS + 1:
            continue
        value = roll_half_spread(np.diff(np.log(close.values)))
        if value is not None and value > _EPS:
            out[symbol] = Cost(symbol, float(value), SOURCE_ROLL, None)
    return out


_UNIVERSE_CACHE: dict | None = None
_FUTURES_CACHE: dict | None = None


def _universe_repos() -> dict:
    """``{symbol: repo name}`` from the catalogue index, loaded once."""
    global _UNIVERSE_CACHE
    _forget_if_pins_changed()
    if _UNIVERSE_CACHE is not None:
        _revisions.touch("Universe-Daily-Price")
        return _UNIVERSE_CACHE
    try:
        from ..datasets import load_dataset

        frame = load_dataset("Universe-Daily-Price")
        _UNIVERSE_CACHE = {
            str(sym): str(repo).split("/")[-1]
            for sym, repo in zip(frame["symbol"], frame["repo_id"])
        }
    except DatasetRevisionError:
        raise
    except Exception as exc:  # noqa: BLE001
        print(f"[costs] catalogue index unavailable ({exc}); not filtering by class")
        _prepared.note_degraded("catalogue index unavailable")
        _UNIVERSE_CACHE = {}
    return _UNIVERSE_CACHE


def equity_symbols(symbols) -> set:
    """Base names the US equity cost table may answer for.

    Why a filter is needed at all
    -----------------------------
    ``get_pricing`` routes ``BTC.CRP`` to the crypto repository and then hands
    the feed back under the bare name ``BTC``. The suffix -- the only thing
    that said which asset this is -- is gone by the time costs are priced, and
    ``BTC`` is also a US-listed ETF that sits in the cost table at **119.6 bp**
    of median spread. ``XRP`` is there at 269 bp, ``SOL`` at 41, ``ETH`` at 17.

    Charging a crypto leg a micro-cap equity spread is not a small error: on
    the eight crypto strategies in the validation set it moved Sharpe by up to
    -0.433, and every one of those deltas was an artefact.

    The catalogue index cannot settle it on its own -- it resolves ``BTC`` to
    the ETF and ``ETH``, ``SOL``, ``XRP`` to stocks, which is the very
    ambiguity at issue. So the suffix wins where the caller gave one, and the
    index is consulted only for a bare symbol.
    """
    universe = _universe_repos()
    out = set()
    for symbol in symbols:
        name = str(symbol)
        if "." in name:
            base, _, suffix = name.rpartition(".")
            repo = _SUFFIX_REPOS.get(suffix.upper())
            if repo is not None:
                if repo in EQUITY_REPOS:
                    out.add(base)
                continue
            name = base or name
        repo = universe.get(name)
        # Absent from the index means no evidence either way. Allowing it keeps
        # an equity that the index has not caught up with on the measured path;
        # a non-equity that is absent has no prices either, so it never becomes
        # a feed.
        if repo is None or repo in EQUITY_REPOS:
            out.add(name)
    return out


def currency_symbols(symbols) -> dict:
    """``{base name: price repository}`` for the forex and crypto legs.

    The mirror of ``equity_symbols``: that one says which names the US equity
    table may answer for, this one says which names the two currency tables
    may answer for, and under which class. The suffix wins where the caller
    gave one (``BTC.CRP`` is the coin whatever the index says about ``BTC``),
    and the catalogue index decides a bare name. A name that is neither forex
    nor crypto is simply absent from the result.
    """
    universe = _universe_repos()
    out = {}
    for symbol in symbols:
        name = str(symbol)
        repo = None
        if "." in name:
            base, _, suffix = name.rpartition(".")
            repo = _SUFFIX_REPOS.get(suffix.upper())
            name = base or name
        if repo is None:
            repo = universe.get(name)
        if repo in CURRENCY_REPOS:
            out[name] = repo
    return out


def cost_classes(symbols) -> tuple[set, dict]:
    """``(equities, currencies)`` for the series a backtest actually loads.

    ``equity_symbols`` and ``currency_symbols`` judge the names they are given,
    and the harness used to give them the strategy's own list. That list holds
    a universe pseudo-symbol, not the names it stands for: ``["sp500"]``
    returned ``{"sp500"}``, none of the ~1 900 members ``get_pricing`` loaded
    under it was recognised as an equity, and every one was charged the 1 bp
    floor instead of its measured spread -- the run logs said so in plain
    sight, ``Commissions: 1936 symbols ... (1936 default)``.

    So the list is expanded first, with the same ``_resolve_universe`` that
    ``get_pricing`` uses, and each name is then judged by how it was routed:

    * a member a point-in-time universe (``"sp500"``, ``"liquid1000"``) brought
      in is an equity by construction -- the universe is built from US common
      stocks, and ``get_pricing`` routes it to ``Stocks-Daily-Price`` without
      consulting the index. It is never a currency leg.
    * every other name -- what the caller named itself, and the members of
      ``"sp500-frozen"``, which ``get_pricing`` routes like any bare ticker --
      goes through the suffix-then-index rule of ``equity_symbols``, unchanged.
      ``["sp500", "BTC.CRP"]`` still keeps the coin off the equity table.
    """
    if isinstance(symbols, str):
        symbols = [symbols]
    from ..datasets import _resolve_universe

    expanded, _spec, added, explicit = _resolve_universe(list(symbols))
    members = set(added) - set(explicit)
    named = [s for s in expanded if s not in members]
    return equity_symbols(named) | members, currency_symbols(named)


def _currency_keys(name: str, repo: str) -> list:
    """How a PWB symbol is spelled in its currency table, most likely first.

    Forex: the table holds ``EURUSD`` and ``USDJPY`` as the feed quotes them;
    PWB's feed may hand the pair back inverted (``JPYUSD`` once ``to_usd`` has
    flipped it), and a pair and its inverse have the same relative spread, so
    both orders are tried. Crypto: ``Cryptocurrencies-Daily-Price`` keys a coin
    by its bare symbol quoted in USD, so ``BTC`` is ``BTCUSD`` in the table.
    """
    name = str(name).upper()
    if repo == "Forex-Daily-Price":
        keys = [name]
        if len(name) == 6:
            keys.append(name[3:] + name[:3])
        return keys
    return [name + "USD", name]


def _currency_vintages() -> dict:
    """``{price repo: {pair: {year: half_spread}}}`` for the two currency tables.

    Loaded once per process. An absent or unreachable table is not an error:
    its legs fall through to the floor exactly as they did before the table
    existed, and the reason is printed once.
    """
    global _CURRENCY_CACHE
    _forget_if_pins_changed()
    if _CURRENCY_CACHE is not None:
        for params_repo in CURRENCY_REPOS.values():
            _revisions.touch(params_repo)
        return _CURRENCY_CACHE
    out: dict[str, dict] = {}
    for price_repo, params_repo in CURRENCY_REPOS.items():
        table: dict[str, dict[int, float]] = {}
        try:
            frame = _read_cost_table(params_repo)
            for symbol, year, spread_bps in zip(
                frame["symbol"], frame["year"], frame["spread_bps"]
            ):
                if not np.isfinite(spread_bps) or spread_bps <= 0:
                    continue
                table.setdefault(str(symbol).upper(), {})[int(year)] = (
                    float(spread_bps) / 2.0 / 1e4
                )
        except DatasetRevisionError:
            raise
        except Exception as exc:  # noqa: BLE001
            print(f"[costs] {_why_unreachable(params_repo, exc)}; using the floor")
            _table_unavailable(params_repo, "using the floor")
        out[price_repo] = table
    _CURRENCY_CACHE = out
    return out


def _currency_have(name: str, repo: str):
    """The ``{year: half_spread}`` vintages of a currency leg, or None."""
    table = _currency_vintages().get(repo) or {}
    for key in _currency_keys(name, repo):
        have = table.get(key)
        if have:
            return have
    return None


_FUTURES_ROOT_RE = re.compile(r"^([A-Z]{1,4})\d+$")


def futures_root(symbol: str):
    """``"CL"`` for ``"CL1"``, or None when the symbol is not a futures series.

    The trailing digit is required, and that is the whole safeguard. ``ES`` is
    the CME E-mini root *and* the ticker of a US utility; ``GC`` is gold and
    also a listed company. Demanding ``ES1`` rather than ``ES`` is what keeps
    this from repeating the ``BTC`` collision in the other direction -- see
    ``equity_symbols`` for that one.
    """
    m = _FUTURES_ROOT_RE.match(str(symbol).upper())
    return m.group(1) if m else None


def _front_month_vintages() -> dict:
    """``{root: {year: half_spread}}`` for the front-month futures table.

    Keyed by contract **root**, because the per-contract table cannot answer
    the question a backtest asks. A contract's liquidity has a lifecycle, so
    its yearly row averages the months it was far-dated and wide with the
    months it was the front month and tight: measured on 2020-08-05 the active
    gold contract quotes at 0.81 bp, while the *minimum* across every ``GC``
    contract of 2020 reads 7.92 bp and the median 39.90 bp.

    An absent repository is not an error -- it degrades to the explicit floor,
    exactly as before this table existed.
    """
    global _FUTURES_CACHE
    _forget_if_pins_changed()
    if _FUTURES_CACHE is not None:
        _revisions.touch(FUTURES_PARAMS_REPO)
        return _FUTURES_CACHE
    try:
        frame = _read_cost_table(FUTURES_PARAMS_REPO)
        out: dict[str, dict[int, float]] = {}
        for symbol, year, spread_bps in zip(
            frame["symbol"], frame["year"], frame["spread_bps"]
        ):
            if not np.isfinite(spread_bps) or spread_bps <= 0:
                continue
            out.setdefault(str(symbol).upper(), {})[int(year)] = (
                float(spread_bps) / 2.0 / 1e4
            )
        # An alias only ever fills a gap. If the vendor ever publishes a root
        # under one of PWB's own codes, that entry is the authority for that
        # code and the alias must not shadow it -- but silently declining to
        # alias would leave that root on a spread nobody chose, so say so.
        for pwb, vendor in FUTURES_ROOT_ALIASES.items():
            if vendor not in out:
                continue
            if pwb in out:
                print(f"[costs] the table now carries {pwb!r} itself; "
                      f"keeping it over the alias to {vendor!r}")
                continue
            out[pwb] = out[vendor]
        _FUTURES_CACHE = out
    except DatasetRevisionError:
        raise
    except Exception as exc:  # noqa: BLE001
        print(f"[costs] {_why_unreachable(FUTURES_PARAMS_REPO, exc)}; "
              f"using the floor")
        _table_unavailable(FUTURES_PARAMS_REPO, "using the floor")
        _FUTURES_CACHE = {}
    return _FUTURES_CACHE


def _symbol_vintages(params: dict) -> dict:
    """``{symbol: {year: half_spread}}`` -- invert the table once, not per lookup."""
    global _VINTAGE_CACHE
    _forget_if_pins_changed()
    if _VINTAGE_CACHE is not None:
        return _VINTAGE_CACHE
    out: dict[str, dict[int, float]] = {}
    for (symbol, year), spread_bps in params.items():
        if not np.isfinite(spread_bps) or spread_bps <= 0:
            continue
        out.setdefault(symbol, {})[int(year)] = float(spread_bps) / 2.0 / 1e4
    _VINTAGE_CACHE = out
    return out


@_prepared.cached("get_cost_schedules")
def get_cost_schedules(
    symbols,
    start_date="2020-01-01",
    end_date=None,
    max_gap: int = 3,
    measurable=None,
    active_years=None,
    currencies=None,
    period_years=None,
    extend=True,
) -> tuple[dict, dict]:
    """``({symbol: {year: half_spread}}, {symbol: Cost})`` over the traded span.

    ``currencies`` -- ``{symbol: price repository}`` from ``currency_symbols``
    -- names the forex and crypto legs, which are priced from their own tables
    (``FOREX_PARAMS_REPO``, ``CRYPTO_PARAMS_REPO``) instead of the floor. It is
    consulted only for a symbol already judged non-equity, like the futures
    table, and for the same reason.

    ``active_years`` -- ``{symbol: {year, ...}}``, the years in which the price
    series actually has a bar -- is what keeps a vintage from being bridged
    across a hole in the prices. A ticker is the only identity either table
    has, and tickers get reused: ``BTC`` in ``Stocks-Daily-Price`` is a 2003-2013
    micro cap, a 2021 listing and the Grayscale ETF since July 2024, with no
    bars 2014-2020 or 2022-2023, and the cost table mirrors it year for year
    (94-350 bp before 2013, 18 bp in 2021, 3 bp since 2024). Each row is right
    for its own era; what was wrong was the bridge -- ``2015-2017`` inherited
    the 2013 micro cap's 128 bp, and the harness, which forward-fills the hole,
    then charged a dead instrument's spread on a flat series at every
    rebalance. Measured on ``the_financialization_of_cryptocurrencies``:
    Sharpe −0.146 → −0.960 between the old engine and the new, in a class
    where nothing else moved. 2 027 symbols of the table (5.6 %) have a hole of
    three full years or more; 461 published strategies cite one whose earlier
    spread exceeds the later by 10×.

    So a year with no bar is charged ``FALLBACK_HALF_SPREAD`` and labelled
    nothing: it is an absent instrument, not an illiquid one, and the nearest
    vintage is the wrong instrument's. Only the priced years decide the
    ``measured``/``extrapolated`` label, and a symbol with no priced year in
    the span is ``default``. Without ``active_years`` the behaviour is as
    before -- the caller that has the prices is ``run_strategy``.

    ``extend`` -- ``False``: the Roll fallback reads observed prices only
    (``get_pricing(..., extend=False)``), as ``run_strategy(extend=False)``
    read its panel; no proxy series before a listing.

    ``period_years`` -- read the prices of the Roll fallback that many calendar
    years at a time, as ``run_strategy(load_period_years=N)`` read its panel
    (``get_pricing(..., period_years=N)``: the same rows, less memory).

    Why this exists, and why ``get_cost_breakdown`` was not enough
    -------------------------------------------------------------
    ``get_cost_breakdown`` resolves **one** vintage, the year of ``start_date``,
    and the harness then charged it across the whole backtest. Measured on the
    published corpus, that silently disabled the dataset: **5 802 of the
    strategies start at ``1990-01-01``**, the table begins in 2003, and a
    three-year tolerance cannot bridge thirteen years -- so every one of them
    fell through to Roll on daily bars, the estimator this module exists to
    replace. A 32-strategy validation run came back with *zero* measured
    spreads for exactly this reason.

    So the spread is resolved **per calendar year of the span**, and the scheme
    looks up the year of the bar it is pricing. A year the table does not hold
    takes the nearest vintage it does, labelled ``measured`` within ``max_gap``
    and ``extrapolated`` beyond it.

    The extrapolation is not free and the label is there to say so: spreads
    before the 2001 decimalisation were **wider** than anything in the table,
    so a 1990s leg priced off 2003 is charged too little. That is still the
    better error -- Roll put VBK at 33 bp against 12.5 bp measured -- but a
    break-even that rests on an extrapolated vintage is not a measurement.
    """
    start_year = int(str(start_date)[:4])
    end_year = int(str(end_date)[:4]) if end_date is not None else start_year
    if end_year < start_year:
        start_year, end_year = end_year, start_year
    span = range(start_year, end_year + 1)

    vintages = _symbol_vintages(load_cost_params())
    futures = _front_month_vintages()
    schedules: dict[str, dict[int, float]] = {}
    summary: dict[str, Cost] = {}
    uncovered = []

    offclass = []
    for symbol in symbols:
        # ``measurable`` is how a crypto or forex leg is kept out of a table
        # measured on US equity venues; see ``equity_symbols``.
        if measurable is not None and symbol not in measurable:
            # Off the equity universe there is one table left to try: the
            # front-month futures one, keyed by root. Reaching it only from
            # here is deliberate -- a symbol already judged non-equity cannot
            # be a stock that merely looks like a contract root.
            root = futures_root(symbol)
            have = futures.get(root) if root else None
            if not have and currencies and symbol in currencies:
                have = _currency_have(symbol, currencies[symbol])
            if not have:
                offclass.append(symbol)
                continue
        else:
            have = vintages.get(symbol)
            if not have:
                uncovered.append(symbol)
                continue
        years = sorted(have)
        active = active_years.get(symbol) if active_years else None
        schedule, worst_gap, at_start = {}, 0, None
        for year in span:
            if active is not None and year not in active:
                # No bar this year: the instrument is absent, not illiquid, and
                # the nearest vintage belongs to whatever else wore the ticker.
                schedule[year] = FALLBACK_HALF_SPREAD
                continue
            if year in have:
                schedule[year] = have[year]
                gap = 0
            else:
                nearest = min(years, key=lambda y: (abs(y - year), y))
                schedule[year] = have[nearest]
                gap = abs(nearest - year)
            worst_gap = max(worst_gap, gap)
            if at_start is None:
                # The rate at the first year the instrument trades, not at the
                # first year of the span: a 1990 start on a 2024 listing would
                # otherwise summarise as the floor.
                at_start = schedule[year]
        schedules[symbol] = schedule
        if at_start is None:
            at_start, source = FALLBACK_HALF_SPREAD, SOURCE_DEFAULT
        else:
            source = SOURCE_MEASURED if worst_gap <= max_gap else SOURCE_EXTRAPOLATED
        summary[symbol] = Cost(symbol, at_start, source, start_year)

    if uncovered:
        # Keywords only when asked for, so a fallback replaced in a test keeps
        # the signature it has always had.
        roll_kwargs = {}
        if period_years:
            roll_kwargs["period_years"] = period_years
        if not extend:
            roll_kwargs["extend"] = False
        summary.update(_roll_for(uncovered, start_date, **roll_kwargs))

    # A symbol outside the equity universe gets the floor, not Roll, and not
    # the equity pool median either.
    #
    # Roll is documented in this module as unusable on daily bars, and off the
    # equity universe it is worse than unusable. Measured on the stablecoin
    # strategy in the validation set, Roll on near-constant prices returned
    # **12 to 62 bp** for assets that trade inside 2 bp, and drove its Sharpe
    # from +0.42 to -1.14. The equity pool median is no better: it is a
    # statement about US stocks.
    #
    # So these are charged FALLBACK_HALF_SPREAD and labelled `default`, which
    # is the honest reading -- there is no cost table for bonds. Futures,
    # forex and crypto now have one each, so a leg reaches this line only when
    # its class table does not hold it: the ICE softs and anything whose root
    # PWB spells differently and ``FUTURES_ROOT_ALIASES`` does not map, a pair
    # or a coin the vendor never quoted, or a caller that gave no
    # ``currencies`` map. One basis point is roughly right for FX majors and
    # far too low for an emerging-market cross, a small altcoin or an illiquid
    # contract, which is why the count is printed rather than buried.
    for symbol in offclass:
        summary[symbol] = Cost(symbol, FALLBACK_HALF_SPREAD, SOURCE_DEFAULT, start_year)

    resolved = [c.half_spread for c in summary.values() if c.source != SOURCE_DEFAULT]
    default = float(np.median(resolved)) if resolved else FALLBACK_HALF_SPREAD
    for symbol in symbols:
        if symbol not in summary:
            summary[symbol] = Cost(symbol, default, SOURCE_DEFAULT, start_year)
    return schedules, summary


class SpreadImpactCommission(bt.CommInfoBase):
    """Half-spread always, the venue's fee on crypto, Kyle impact only when explicitly enabled.

    ``cost = notional * (half_spread + platform_fee) + book_avg_factor * lambda_bps *
    (notional / 1e6) * notional / 1e4``

    The second term is the average price concession from walking a linear book
    whose slope is ``lambda_bps`` basis points per $1M of net flow -- hence the
    one-half in ``book_avg_factor``: the terminal move is paid only by the last
    share.

    **It is off by default, and that is deliberate.** The notional here is real
    -- backtrader knows the order size -- but it is real relative to the ``cash``
    the strategy was handed, and most published backtests pass an arbitrary
    figure. Charging impact against an invented capital would produce a number
    that looks rigorous and means nothing. Turn it on when the capital is the
    one you actually intend to deploy.
    """

    params = (
        ("half_spread", FALLBACK_HALF_SPREAD),
        ("lambda_bps", 0.0),
        ("book_avg_factor", 0.5),
        # What the trading venue bills on top of the spread, as a share of the
        # notional (``run_strategy(crypto_commission_bps=...)``); 0 elsewhere.
        ("platform_fee", 0.0),
        # ``{year: (half_spread, lambda_bps)}`` plus the feed to read the bar's
        # year from. With both set the rate follows the calendar instead of
        # being frozen at the backtest's start -- see ``get_cost_schedules``.
        ("schedule", None),
        ("data", None),
        ("stocklike", True),
        ("commtype", bt.CommInfoBase.COMM_PERC),
        ("percabs", True),
    )

    def __init__(self):
        super().__init__()
        self._stamp = None
        self._rates = (self.p.half_spread, self.p.lambda_bps)
        # What the strategy itself asked for through ``broker.setcommission``
        # (see ``backtest_engine._strategy_commission_floor``). A strategy can
        # only make the fill dearer: the measured half-spread (plus the platform
        # fee, when there is one) is the floor of the rate, and a per-unit fee is
        # charged when it costs more than that on the same fill. The strategy's
        # rate is compared with the total, never added to it.
        self.floor_perc = 0.0
        self.floor_fixed = 0.0

    def _rates_now(self):
        """The pair in force on the bar being priced, cached per bar.

        ``_getcommission`` runs on every order and every margin pre-check, so
        the date is converted once per bar rather than once per call.
        """
        schedule, data = self.p.schedule, self.p.data
        if not schedule or data is None:
            return self.p.half_spread, self.p.lambda_bps
        try:
            stamp = data.datetime[0]
        except (IndexError, AttributeError):
            return self.p.half_spread, self.p.lambda_bps
        if stamp != self._stamp:
            self._stamp = stamp
            self._rates = schedule.get(
                bt.num2date(stamp).year, (self.p.half_spread, self.p.lambda_bps)
            )
        return self._rates

    def _getcommission(self, size, price, pseudoexec):
        half_spread, lambda_bps = self._rates_now()
        notional = abs(size) * price
        cost = notional * max(half_spread + self.p.platform_fee, self.floor_perc)
        if self.floor_fixed > 0:
            cost = max(cost, abs(size) * self.floor_fixed)
        if lambda_bps > 0:
            impact_bps = self.p.book_avg_factor * lambda_bps * (notional / 1e6)
            cost += notional * impact_bps / 1e4
        return cost

    def measured_rates(self):
        """Every rate this scheme can charge, across its schedule: half-spread plus platform fee."""
        fee = self.p.platform_fee
        if self.p.schedule:
            return [hs + fee for hs, _ in self.p.schedule.values()]
        return [self.p.half_spread + fee]


def load_lambda_params(repo_id: str = COST_PARAMS_REPO) -> dict:
    """``{(symbol, year): lambda_bps}`` -- Kyle's slope, for the impact term."""
    global _LAMBDA_CACHE
    _forget_if_pins_changed()
    if _LAMBDA_CACHE is not None:
        _revisions.touch(repo_id)
        return _LAMBDA_CACHE
    try:
        frame = _read_cost_table(repo_id)
        frame = frame[frame["lambda_bps"].notna()]
        _LAMBDA_CACHE = {
            (s, int(y)): float(v)
            for s, y, v in zip(frame["symbol"], frame["year"], frame["lambda_bps"])
            if float(v) > 0
        }
    except DatasetRevisionError:
        raise
    except Exception as exc:  # noqa: BLE001
        print(f"[costs] lambda unavailable ({exc}); impact term disabled")
        _table_unavailable(repo_id, "impact term disabled")
        _LAMBDA_CACHE = {}
    return _LAMBDA_CACHE


def get_commissions(symbols, start_date="2020-01-01", year=None) -> dict:
    """``{symbol: half_spread}`` as a fraction of price -- the harness's input.

    Backwards compatible in shape with the previous version, not in value: the
    unjustified division by ten is gone, measured spreads are preferred, and a
    symbol Roll cannot price no longer trades for free.
    """
    return {s: c.half_spread for s, c in get_cost_breakdown(symbols, start_date, year).items()}


def cost_sources(symbols, start_date="2020-01-01", year=None) -> dict:
    """``{source: count}`` -- what a backtest should report alongside its costs."""
    counts: dict[str, int] = {}
    for cost in get_cost_breakdown(symbols, start_date, year).values():
        counts[cost.source] = counts.get(cost.source, 0) + 1
    return counts


if __name__ == "__main__":
    for symbol, cost in get_cost_breakdown(
        ["AAPL", "MSFT", "GOOGL", "NOTATICKER"], year=2010
    ).items():
        print(f"{symbol:<12} {cost.half_spread * 1e4:>8.2f} bp  {cost.source} {cost.year or ''}")


# How the prepared-data cache re-reads a cost table's revision when it checks
# an entry: through the loader the cost model itself uses, so a table that
# cannot be read here (offline, gated) is unreadable for the check as well.
_prepared.register_table(COST_PARAMS_REPO, load_cost_params)
_prepared.register_table(FUTURES_PARAMS_REPO, _front_month_vintages)
for _params_repo in CURRENCY_REPOS.values():
    _prepared.register_table(_params_repo, _currency_vintages)
del _params_repo
