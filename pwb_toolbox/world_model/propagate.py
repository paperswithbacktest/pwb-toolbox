"""Point-in-time exposure scoring internals, without data access or publication."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import pandas as pd
import pyarrow as pa

from . import _pit

PRINCIPAL = {
    "country": ("geo",),
    "region": ("geo",),
    "sector": ("sector",),
    "company": ("supplier", "customer"),
}
CHANNEL_WEIGHT = {
    "geo": 1, "sector": 1, "supplier": 1, "customer": 1,
    "io": 0.5, "chain": 0.5, "comovement": 0.25,
}
FIRST_ORDER_CHANNELS = frozenset({"geo", "sector", "supplier", "customer"})
SHOCK_TYPES = {"demand_loss", "supply_disruption", "financial", "cost_shock"}
FRESHNESS_DAYS = 550
IMPUTED_SUPPLIER = 0.10
IMPUTED_CUSTOMER = 0.05
DAMPING = 0.5
PATH_CAP = 0.60
CAPPED_CHANNELS = ("chain", "io", "comovement")
BOOTSTRAP_DRAWS = 200
BOOTSTRAP_SEED = 29
BOOTSTRAP_HALF_LIFE_DAYS = 365
OWNERSHIP_NEIGHBORS = 10
FAMILY = {
    "geo": "Geography", "sector": "Sectors", "supplier": "SupplyChain",
    "customer": "SupplyChain", "chain": "SupplyChain", "io": "InputOutput",
    "comovement": "Ownership",
}


OUTPUT_COLUMNS = (
    "entity_id", "channel", "state", "order", "edge_family", "raw_score",
    "sign", "channel_rank", "score", "rank_p10", "rank_p90", "main_channel",
    "path", "path_hops", "path_relations", "evidence", "evidence_known_at", "confidence", "weight_imputed",
)


def method_id(reference_digests, *, top_k, unknown_k):
    """Hash canonical scoring parameters and the two reviewed reference tables."""
    if set(reference_digests) != {"shock_aliases.tsv", "region_membership.tsv"}:
        raise ValueError("both reviewed reference tables must be pinned")
    if any(len(digest) != 64 or set(digest) - set("0123456789abcdef") for digest in reference_digests.values()):
        raise ValueError("reference digests must be lowercase SHA-256")
    payload = {
        "channel_weights": CHANNEL_WEIGHT, "damping": DAMPING, "path_cap": PATH_CAP,
        "path_cap_basis": "before_clipping", "capped_channels": CAPPED_CHANNELS,
        "freshness_days": FRESHNESS_DAYS,
        "supplier_share": IMPUTED_SUPPLIER, "customer_share": IMPUTED_CUSTOMER,
        "top_k": top_k, "unknown_k": unknown_k, "draws": BOOTSTRAP_DRAWS,
        "seed": BOOTSTRAP_SEED, "half_life_days": BOOTSTRAP_HALF_LIFE_DAYS,
        "neighbors": OWNERSHIP_NEIGHBORS, "io_reading": "strict",
        "edge_selection": "period_then_publication", "as_of": "new_york_close_of_day",
        "tables": reference_digests,
    }
    data = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return "shock:v1:" + sha256(data).hexdigest()[:8]


@dataclass(frozen=True)
class Shock:
    node: str
    node_type: str
    kind: str
    as_of: object
    event_date: object


@dataclass(frozen=True)
class Edge:
    src: str
    dst: str
    relation: str
    weight: float | None
    known_at: pd.Timestamp
    confidence: float
    source_doc: str
    period: pd.Timestamp


@dataclass(frozen=True)
class Path:
    nodes: tuple[str, ...]
    edges: tuple[Edge, ...]
    weights: tuple[float, ...]
    imputed: tuple[bool, ...]
    sign: int = -1
    supports: tuple[Edge, ...] = ()
    adjustment: float = 1.0
    driver: Path | None = None

    @property
    def magnitude(self) -> float:
        driver = self.driver.magnitude if self.driver else 1.0
        return float(np.prod(self.weights)) * self.adjustment * driver

    @property
    def weighted_edges(self) -> tuple[Edge, ...]:
        driver = self.driver.weighted_edges if self.driver else ()
        return tuple(dict.fromkeys((*self.edges, *driver)))

    @property
    def uses_imputation(self) -> bool:
        return any(self.imputed) or (self.driver is not None and self.driver.uses_imputation)

    def prepend(self, entity: str, edge: Edge, weight: float, imputed: bool) -> Path:
        return Path(
            (entity, *self.nodes), (edge, *self.edges),
            (weight, *self.weights), (imputed, *self.imputed), self.sign, self.supports, self.adjustment, self.driver,
        )


def _usable_edges(edges: pd.DataFrame, cutoff, day) -> list[Edge]:
    rows = _pit.typed(edges)
    interval = rows[rows["relation"] == "in_sector"]
    interval = _pit.view(interval, ["src", "valid_from"], cutoff, day)
    if not interval.empty:
        newest = interval.groupby("src")["valid_from"].transform("max")
        interval = interval[interval["valid_from"].eq(newest)]
        if interval.groupby("src")["dst"].nunique().gt(1).any():
            raise ValueError("ambiguous sectors in the latest available interval")
    keys = ["src", "dst", "relation", "method"]
    rows = rows[rows["valid_from"] <= day]
    window = rows[rows["relation"].isin(("geo_exposure", "customer_of", "common_owner"))]
    window = _pit.latest_period(window, keys, cutoff)
    fiscal_close = window["valid_to"] - pd.Timedelta(days=1)
    age = day - fiscal_close
    fresh = (age >= pd.Timedelta(0)) & (age <= pd.Timedelta(days=FRESHNESS_DAYS))
    window = window[fresh | (window["relation"] == "common_owner")]
    io = rows[(rows["relation"] == "io_flow") & (rows["known_at"] <= cutoff)]
    if not io.empty:
        io = io[io["valid_from"] == io["valid_from"].max()]
        io = io[io["known_at"] == io["known_at"].max()]
    chosen = pd.concat([interval, window, io], ignore_index=True)
    values = [
        Edge(row.src, row.dst, row.relation, None if pd.isna(row.weight) else float(row.weight),
             row.known_at, float(row.confidence), row.source_doc, row.valid_from)
        for row in chosen.itertuples(index=False)
    ]
    if any(
        not np.isfinite(edge.confidence) or not 0 <= edge.confidence <= 1
        or edge.weight is not None and (not np.isfinite(edge.weight) or edge.weight < 0)
        or not isinstance(edge.source_doc, str) or not edge.source_doc
        for edge in values
    ):
        raise ValueError("shock exposure requires valid weights, confidences and evidence")
    # Parallel extraction methods cannot cause a company to be counted twice.
    # Compare reference periods before publication times for windowed families.
    distinct = {}
    for edge in sorted(values, key=lambda value: (
        value.period if value.relation != "in_sector" else pd.Timestamp.min,
        value.known_at, value.confidence, value.source_doc,
        -1 if value.weight is None else value.weight,
    )):
        distinct[edge.src, edge.dst, edge.relation] = edge
    return list(distinct.values())


def _first_order(shock, edges):
    paths = defaultdict(list)
    covered = defaultdict(set)
    sectors = {}
    for edge in edges:
        if edge.relation == "in_sector":
            sectors[edge.src, edge.dst] = edge

    for edge in edges:
        src, dst = edge.src, edge.dst
        if edge.relation == "geo_exposure" and shock.node_type in ("country", "region"):
            if edge.weight is None:
                continue
            covered[src].add("geo")
            if dst == shock.node:
                paths[src, "geo"].append(Path((src, dst), (edge,), (edge.weight,), (False,)))
        elif edge.relation == "in_sector" and shock.node_type == "sector":
            covered[src].add("sector")
            if dst == shock.node:
                sign = 1 if shock.kind == "cost_shock" else -1
                paths[src, "sector"].append(Path((src, dst), (edge,), (1.0,), (False,), sign))
        elif edge.relation == "customer_of" and shock.node_type == "company":
            covered[dst].add("supplier")
            covered[src].add("customer")
            if src == shock.node and shock.kind in ("demand_loss", "financial"):
                imputed = edge.weight is None
                weight = IMPUTED_SUPPLIER if imputed else edge.weight
                paths[dst, "supplier"].append(Path((dst, src), (edge,), (weight,), (imputed,)))
            if dst == shock.node and shock.kind in ("supply_disruption", "financial", "cost_shock"):
                paths[src, "customer"].append(Path((src, dst), (edge,), (IMPUTED_CUSTOMER,), (True,)))

    if shock.node_type == "company" and shock.kind == "financial":
        for edge in edges:
            other = sectors.get((shock.node, edge.dst))
            if edge.relation == "in_sector" and edge.src != shock.node and other is not None:
                paths[edge.src, "sector"].append(
                    Path((edge.src, edge.dst, shock.node), (edge, other), (1.0, 1.0), (False, False))
                )
    return paths, covered


def _add_geographic_fallback(paths, shock, edges, region_gdp, cutoff, day):
    if region_gdp is None or shock.node_type != "country":
        return
    weights = region_gdp[region_gdp["country"] == shock.node].copy()
    weights["known_at"] = pd.to_datetime(weights["known_at"], utc=True)
    weights = weights[
        (weights["known_at"] <= cutoff) & (weights["year"] == day.year - 1)
        & weights["share"].between(0, 1)
    ]
    weights = _pit.latest_publication(weights, ["region"], cutoff)
    if weights["region"].duplicated().any():
        raise ValueError("ambiguous GDP share in the latest reviewed edition")
    by_region = {row.region: row for row in weights.itertuples(index=False)}
    fallback = defaultdict(list)
    for edge in edges:
        if edge.relation != "geo_exposure" or edge.weight is None or edge.dst not in by_region:
            continue
        if (edge.src, "geo") in paths:
            continue
        weight = by_region[edge.dst]
        proof = Edge(shock.node, edge.dst, "region_gdp", float(weight.share),
                     weight.known_at, 1.0, weight.source_doc, pd.Timestamp(year=weight.year, month=1, day=1))
        fallback[edge.src].append((weight.share, Path(
            (edge.src, edge.dst, shock.node), (edge,), (edge.weight,), (False,),
            supports=(proof,), adjustment=float(weight.share),
        )))
    for entity, options in fallback.items():
        # A higher GDP share identifies the finer nested region. Direct
        # country exposure, when disclosed, already won above.
        chosen = min(options, key=lambda option: (-option[0], option[1].nodes))
        paths[entity, "geo"].append(chosen[1])


def _add_chain(paths, shock, edges):
    upstream = shock.kind == "demand_loss"
    if not upstream and shock.kind not in ("supply_disruption", "cost_shock"):
        return
    seeds = defaultdict(list)
    for (entity, _channel), alternatives in paths.items():
        seeds[entity].extend(alternatives)
    for edge in edges:
        if edge.relation != "customer_of":
            continue
        seed, target = (edge.src, edge.dst) if upstream else (edge.dst, edge.src)
        imputed = not upstream or edge.weight is None
        weight = (IMPUTED_SUPPLIER if edge.weight is None else edge.weight) if upstream else IMPUTED_CUSTOMER
        paths[target, "chain"].extend(
            path.prepend(target, edge, weight, imputed)
            for path in seeds[seed]
            if target not in path.nodes
        )


def _io_outputs(outputs, cutoff, period):
    if outputs is None:
        return {}
    dates = pd.to_datetime(outputs["period"])
    releases = pd.to_datetime(outputs["known_at"], utc=True)
    visible = outputs[(dates == period) & (releases <= cutoff)].copy()
    if visible.empty:
        return {}
    visible["known_at"] = releases.loc[visible.index]
    visible = visible[visible["known_at"] == visible["known_at"].max()]
    if visible["entity_id"].duplicated().any():
        raise ValueError("duplicate gross-output observations for BEA period")
    return {
        row.entity_id: Edge(
            row.entity_id, row.entity_id, "gross_output", float(row.gross_output),
            row.known_at, 1.0, row.source_doc, period,
        )
        for row in visible.itertuples(index=False)
        if np.isfinite(row.gross_output) and row.gross_output > 0
    }


def _sector_seed_paths(paths, shock, by_company, covered, revenues, cutoff, day):
    if revenues is None:
        return {}
    rows = revenues.copy()
    rows["known_at"] = pd.to_datetime(rows["known_at"], utc=True)
    rows["period_end"] = pd.to_datetime(rows["period_end"])
    rows = rows[rows["period_end"].between(day - pd.Timedelta(days=FRESHNESS_DAYS), day)]
    rows = rows[rows["known_at"] <= cutoff]
    latest = rows.groupby("entity_id")["period_end"].transform("max")
    rows = _pit.latest_publication(rows[rows["period_end"] == latest], ["entity_id"], cutoff)
    if rows["entity_id"].duplicated().any():
        raise ValueError("ambiguous revenue observation in the latest reporting period")
    principal = PRINCIPAL[shock.node_type]
    by_sector = defaultdict(list)
    for row in rows.itertuples(index=False):
        company = row.entity_id
        listing = by_company.get(company)
        if (listing is None or not covered[company].intersection(principal)
                or not np.isfinite(row.revenue) or row.revenue <= 0):
            continue
        amount = float(row.revenue)
        evidence = Edge(company, company, "revenue", amount, row.known_at, 1.0, row.source_doc, row.period_end)
        seeds = [path for channel in principal for path in paths.get((company, channel), ())]
        by_sector[listing.dst].append((listing, evidence, seeds))
    result = {}
    for sector, members in by_sector.items():
        denominator = sum(revenue.weight for _, revenue, _ in members)
        result[sector] = [
            (revenue.weight / denominator, path, (listing, revenue))
            for listing, revenue, seeds in members
            for path in seeds
        ]
    return result


def _add_io(paths, shock, edges, covered, outputs, revenues, cutoff, day):
    upstream = shock.kind == "demand_loss"
    if shock.kind == "financial":
        return
    inputs = [edge for edge in edges if edge.relation == "io_flow" and edge.weight]
    if not inputs:
        return
    output_by_sector = _io_outputs(outputs, cutoff, inputs[0].period) if upstream else {}
    by_sector = defaultdict(list)
    industries = {node for edge in inputs for node in (edge.src, edge.dst)}
    by_company = {}
    for edge in edges:
        if edge.relation == "in_sector" and edge.dst in industries:
            if edge.src in by_company:
                raise ValueError("ambiguous BEA sector for a company")
            by_company[edge.src] = edge
            by_sector[edge.dst].append(edge)
    if shock.node_type == "sector":
        signals = {shock.node: [(1.0, None, ())]}
    else:
        signals = _sector_seed_paths(paths, shock, by_company, covered, revenues, cutoff, day)
    for io in inputs:
        seed, target = (io.dst, io.src) if upstream else (io.src, io.dst)
        if target == seed or not signals.get(seed):
            continue
        weight = io.weight
        support = ()
        if upstream:
            if seed not in output_by_sector or target not in output_by_sector:
                continue
            support = (output_by_sector[seed], output_by_sector[target])
            if any(item.known_at != io.known_at for item in support):
                continue
            weight *= support[0].weight / support[1].weight
        for listing in by_sector[target]:
            for share, initial, origin in signals[seed]:
                path = (listing.src, target, shock.node)
                proof = (*support, *origin)
                adjustment = share
                if initial is not None:
                    if listing.src in initial.nodes:
                        continue
                    proof += (*initial.edges, *initial.supports)
                paths[listing.src, "io"].append(Path(
                    path, (listing, io), (1.0, weight), (False, False),
                    supports=proof, adjustment=adjustment, driver=initial,
                ))


def _add_comovement(paths, shock, edges, covered):
    neighbors = defaultdict(list)
    for edge in edges:
        if edge.relation == "common_owner" and edge.weight:
            neighbors[edge.src].append((edge.dst, edge))
            neighbors[edge.dst].append((edge.src, edge))
    principal = set(PRINCIPAL[shock.node_type])
    for target, pairs in neighbors.items():
        if target == shock.node or principal.intersection(covered[target]):
            continue
        top = sorted(pairs, key=lambda pair: (-pair[1].weight, pair[0]))[:OWNERSHIP_NEIGHBORS]
        total = sum(edge.weight for _, edge in top)
        for peer, edge in top:
            alternatives = [path for channel in principal
                            for path in paths.get((peer, channel), ()) if len(path.edges) == 1]
            paths[target, "comovement"].extend(
                path.prepend(target, edge, edge.weight / total, False)
                for path in alternatives
                if target not in path.nodes
            )


def _channel_scores(paths, values):
    totals = {}
    for key, paths_for_key in paths.items():
        if not paths_for_key:
            continue
        scores = values[key]
        total = sum(scores)
        if key[1] in CAPPED_CHANNELS:
            # Cap each contribution against the total before the cap, then damp.
            total = DAMPING * sum(min(score, PATH_CAP * total) for score in scores)
        totals[key] = total
    return totals


def _rank(totals, coverage, entities):
    rank = {}
    by_channel = defaultdict(dict)
    for key, score in totals.items():
        entity, channel = key
        if entity in entities:
            by_channel[channel][entity] = score
    for entity in entities:
        for channel in coverage[entity]:
            by_channel[channel].setdefault(entity, 0.0)
    for channel, members in by_channel.items():
        percentiles = pd.Series(members).rank(method="average", pct=True)
        rank.update({(entity, channel): value for entity, value in percentiles.items()})
    combined = {}
    for entity in entities:
        present = {channel: rank[entity, channel] for channel in CHANNEL_WEIGHT if (entity, channel) in rank}
        if present:
            weight = sum(CHANNEL_WEIGHT[channel] for channel in present)
            combined[entity] = 100 * sum(
                CHANNEL_WEIGHT[channel] * percentile for channel, percentile in present.items()
            ) / weight
    return rank, combined


def _sample_path(path, accepted, multipliers):
    value = path.adjustment
    for edge, weight, imputed in zip(path.edges, path.weights, path.imputed):
        if not accepted[edge]:
            return 0.0
        value *= weight * (multipliers[edge] if imputed else 1)
    if path.driver:
        value *= _sample_path(path.driver, accepted, multipliers)
    return value


def _bootstrap(paths, covered, scored, cutoff, draws, seed):
    if not scored:
        return {}
    rng = np.random.default_rng(seed)
    observations = defaultdict(list)
    edges = sorted(
        {edge for alternatives in paths.values() for path in alternatives for edge in path.weighted_edges},
        key=lambda edge: (edge.src, edge.dst, edge.relation, edge.known_at, edge.source_doc),
    )
    ages = {
        edge: (cutoff - edge.known_at).total_seconds() / (BOOTSTRAP_HALF_LIFE_DAYS * 86400)
        for edge in edges
    }
    for _ in range(draws):
        accepted = {
            edge: rng.random() < edge.confidence * (2 ** -age if age > 1 else 1.0)
            for edge, age in ages.items()
        }
        multipliers = {edge: rng.uniform(0.5, 2) for edge in edges}
        values = {
            key: [_sample_path(path, accepted, multipliers) for path in alternatives]
            for key, alternatives in paths.items()
        }
        _, combined = _rank(_channel_scores(paths, values), covered, scored)
        bands = pd.Series(combined, dtype=float).rank(method="max", ascending=False)
        for entity, rank in bands.items():
            observations[entity].append(rank)
    return {entity: tuple(np.quantile(ranks, [0.10, 0.90], method="nearest").astype(int))
            for entity, ranks in observations.items()}


def _path_fields(path):
    if path is None:
        return {}
    evidence = tuple(dict.fromkeys((*path.weighted_edges, *path.supports)))
    return {
        "sign": path.sign,
        "path": ">".join(path.nodes),
        "path_relations": ">".join(edge.relation for edge in path.edges),
        "path_hops": len(path.nodes) - 1,
        "evidence": ";".join(dict.fromkeys(edge.source_doc for edge in evidence))[:300],
        "evidence_known_at": max(edge.known_at for edge in evidence),
        "confidence": float(np.prod([edge.confidence for edge in path.weighted_edges])),
        "weight_imputed": path.uses_imputation,
    }


def _representative(alternatives):
    return min(alternatives, key=lambda path: (-path.magnitude, path.nodes), default=None)


def score_shock(
    shock: Shock, edges: pd.DataFrame, universe, *, gross_output=None, region_gdp=None, revenues=None,
    draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Score first-order routes and one supply-chain step in a dated universe.

    The supplied universe must already be resolved at the requested date.
    Non-sector IO uses disclosed direct exposures and dated issuer revenue.
    ``region_gdp`` and ``revenues`` are optional dated inputs; a missing input
    leaves that route unavailable.
    """
    if shock.node_type not in PRINCIPAL or shock.kind not in SHOCK_TYPES:
        raise ValueError("unsupported shock")
    if not isinstance(draws, int) or draws < 1:
        raise ValueError("draws must be a positive integer")
    day = _pit.world_dates([shock.as_of]).iloc[0]
    cutoff, _ = _pit.as_of_point(day)
    event_day = _pit.world_dates([shock.event_date]).iloc[0]
    if day >= event_day:
        raise ValueError("as_of must be before the shock date")
    companies = sorted(set(universe))
    selected = _usable_edges(edges, cutoff, day)
    paths, covered = _first_order(shock, selected)
    _add_geographic_fallback(paths, shock, selected, region_gdp, cutoff, day)
    _add_chain(paths, shock, selected)
    _add_io(paths, shock, selected, covered, gross_output, revenues, cutoff, day)
    _add_comovement(paths, shock, selected, covered)
    totals = _channel_scores(paths, {
        key: [path.magnitude for path in alternatives] for key, alternatives in paths.items()
    })
    scored = {company for company in companies if covered[company].intersection(PRINCIPAL[shock.node_type])}
    ranks, combined = _rank(totals, covered, scored)
    bands = _bootstrap(paths, covered, scored, cutoff, draws, seed)
    result = []
    for company in companies:
        applicable = [channel for channel in CHANNEL_WEIGHT
                      if channel in covered[company] or (company, channel) in totals]
        state = "unknown"
        if company in scored:
            state = "exposed" if any((company, channel) in totals for channel in FIRST_ORDER_CHANNELS) else "not_exposed"
        main = max(
            (channel for channel in applicable if (company, channel) in ranks),
            key=lambda channel: CHANNEL_WEIGHT[channel] * ranks[company, channel],
            default=None,
        )
        for channel in applicable:
            key = company, channel
            path = _representative(paths[key])
            result.append({
                "entity_id": company, "channel": channel, "edge_family": FAMILY[channel],
                "state": "exposed" if path else "not_exposed",
                "order": 1 if channel in FIRST_ORDER_CHANNELS else 2,
                "raw_score": totals.get(key, 0.0),
                "channel_rank": ranks.get(key),
                **_path_fields(path),
            })
        lower, upper = bands.get(company, (None, None))
        main_order = None if main is None else (1 if main in FIRST_ORDER_CHANNELS else 2)
        result.append({
            "entity_id": company, "channel": "combined", "order": main_order, "state": state,
            "score": combined.get(company), "rank_p10": lower, "rank_p90": upper,
            "main_channel": main, **_path_fields(_representative(paths[company, main])),
        })
    return pd.DataFrame(result, columns=OUTPUT_COLUMNS).assign(
        n_universe=len(companies), n_scored=len(scored), n_unknown=len(companies) - len(scored),
    )


_LIST_DTYPES = {
    "order": "Int8", "path_hops": "Int8", "sign": "Int8",
    "raw_score": "Float32", "channel_rank": "Float32", "score": "Float32", "confidence": "Float32",
    "rank_p10": "Int32", "rank_p90": "Int32",
    "n_universe": "Int32", "n_scored": "Int32", "n_unknown": "Int32",
    "weight_imputed": "boolean", "as_of": pd.ArrowDtype(pa.date32()),
    **dict.fromkeys(
        ("entity_id", "channel", "state", "edge_family", "main_channel", "path", "path_relations", "evidence",
         "shock_node", "shock_node_type", "shock_type", "universe", "method"),
        pd.ArrowDtype(pa.string()),
    ),
}


def build_shock_list(
    shock: Shock, edges, universe, *, universe_name, reference_digests, run_at,
    top_k, unknown_k, gross_output=None, region_gdp=None, revenues=None,
):
    """Build a unit list with full-universe ranks and separate unknown rows.

    `universe` is an ordered sequence of entity IDs from the point-in-time
    size ranking. `run_at` is a timezone-aware execution timestamp.
    """
    if universe_name not in {"liquid1000", "all"}:
        raise ValueError("unsupported ranking universe")
    if any(type(limit) is not int or limit < 0 for limit in (top_k, unknown_k)):
        raise ValueError("list limits must be nonnegative integers")
    run_at = pd.Timestamp(run_at)
    day = _pit.world_dates([shock.as_of]).iloc[0]
    cutoff, _ = _pit.as_of_point(day)
    if pd.isna(run_at) or run_at.tzinfo is None or run_at < cutoff:
        raise ValueError("run_at must be a timezone-aware timestamp at or after as_of")
    ordered = list(dict.fromkeys(universe))
    scores = score_shock(
        shock, edges, ordered, gross_output=gross_output, region_gdp=region_gdp, revenues=revenues,
    )
    combined = scores[scores.channel == "combined"]
    scored = combined[combined.state != "unknown"].sort_values(
        ["score", "entity_id"], ascending=[False, True],
    )
    unknown = set(combined.loc[combined.state == "unknown", "entity_id"])
    kept = list(scored.head(top_k).entity_id) + [entity for entity in ordered if entity in unknown][:unknown_k]
    order = {entity: slot for slot, entity in enumerate(kept)}
    output = scores[scores.entity_id.isin(kept)].copy()
    output["_company_order"] = output.entity_id.map(order)
    output = output.sort_values(["_company_order", "channel"]).drop(columns="_company_order")
    output["evidence_known_at"] = pd.to_datetime(output["evidence_known_at"], utc=True).astype("datetime64[us, UTC]")
    output["known_at"] = pd.Series(run_at.tz_convert("UTC"), index=output.index, dtype="datetime64[us, UTC]")
    return output.assign(
        shock_node=shock.node, shock_node_type=shock.node_type, shock_type=shock.kind,
        as_of=day.date(), universe=universe_name, method=method_id(reference_digests, top_k=top_k, unknown_k=unknown_k),
    ).astype(_LIST_DTYPES).reset_index(drop=True)
