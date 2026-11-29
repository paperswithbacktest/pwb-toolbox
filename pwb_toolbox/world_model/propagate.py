"""Point-in-time exposure scoring internals, without data access or publication."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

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
SHOCK_TYPES = {"demand_loss", "supply_disruption", "financial", "cost_shock"}
FRESHNESS_DAYS = 550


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

    @property
    def magnitude(self) -> float:
        return float(np.prod(self.weights))

    def prepend(self, entity: str, edge: Edge, weight: float, imputed: bool) -> Path:
        return Path(
            (entity, *self.nodes), (edge, *self.edges),
            (weight, *self.weights), (imputed, *self.imputed), self.sign, self.supports,
        )


def _usable_edges(edges: pd.DataFrame, cutoff, day) -> list[Edge]:
    rows = _pit.typed(edges)
    rows = rows[rows["valid_from"] <= day]
    interval = rows[rows["relation"] == "in_sector"]
    keys = ["src", "dst", "relation", "method"]
    interval = _pit.view(interval, keys, cutoff, day)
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
    # Choose the latest observation, then the strongest evidence, deterministically.
    distinct = {}
    for edge in sorted(values, key=lambda value: (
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
                weight = 0.10 if imputed else edge.weight
                paths[dst, "supplier"].append(Path((dst, src), (edge,), (weight,), (imputed,)))
            if dst == shock.node and shock.kind in ("supply_disruption", "financial", "cost_shock"):
                paths[src, "customer"].append(Path((src, dst), (edge,), (0.05,), (True,)))

    if shock.node_type == "company" and shock.kind == "financial":
        for edge in edges:
            other = sectors.get((shock.node, edge.dst))
            if edge.relation == "in_sector" and edge.src != shock.node and other is not None:
                paths[edge.src, "sector"].append(
                    Path((edge.src, edge.dst, shock.node), (edge, other), (1.0, 1.0), (False, False))
                )
    return paths, covered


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
        weight = (0.10 if edge.weight is None else edge.weight) if upstream else 0.05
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


def _add_sector_io(paths, shock, edges, outputs, cutoff):
    upstream = shock.kind == "demand_loss"
    if shock.node_type != "sector" or shock.kind == "financial":
        return
    inputs = [edge for edge in edges if edge.relation == "io_flow" and edge.weight]
    if not inputs:
        return
    output_by_sector = _io_outputs(outputs, cutoff, inputs[0].period) if upstream else {}
    by_sector = defaultdict(list)
    for edge in edges:
        if edge.relation == "in_sector":
            by_sector[edge.dst].append(edge)
    for io in inputs:
        seed, target = (io.dst, io.src) if upstream else (io.src, io.dst)
        if seed != shock.node or target == seed:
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
            paths[listing.src, "io"].append(Path(
                (listing.src, target, seed), (listing, io), (1.0, weight),
                (False, False), supports=support,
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
        top = sorted(pairs, key=lambda pair: (-pair[1].weight, pair[0]))[:10]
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
        if key[1] in ("chain", "io"):
            # Cap each contribution against the total before the cap, then damp.
            total = 0.5 * sum(min(score, 0.60 * total) for score in scores)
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


def _bootstrap(paths, covered, scored, cutoff, draws, seed):
    if not scored:
        return {}
    rng = np.random.default_rng(seed)
    observations = defaultdict(list)
    edges = sorted({edge for alternatives in paths.values() for path in alternatives for edge in path.edges},
                   key=lambda edge: (edge.src, edge.dst, edge.relation, edge.source_doc))
    for _ in range(draws):
        ages = {edge: (cutoff - edge.known_at).total_seconds() / (365 * 86400) for edge in edges}
        accepted = {
            edge: rng.random() < edge.confidence * (2 ** -age if age > 1 else 1.0)
            for edge, age in ages.items()
        }
        multipliers = {edge: rng.uniform(0.5, 2) for edge in edges}
        values = {
            key: [
                float(np.prod([
                    weight * accepted[edge] * (multipliers[edge] if imputed else 1)
                    for edge, weight, imputed in zip(path.edges, path.weights, path.imputed)
                ]))
                for path in alternatives
            ]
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
    evidence = (*path.edges, *path.supports)
    return {
        "sign": path.sign,
        "path": ">".join(path.nodes),
        "path_relations": ">".join(edge.relation for edge in path.edges),
        "order": len(path.edges),
        "evidence": ";".join(edge.source_doc for edge in evidence)[:300],
        "evidence_known_at": max(edge.known_at for edge in evidence),
        "confidence": float(np.prod([edge.confidence for edge in path.edges])),
        "weight_imputed": any(path.imputed),
    }


def _representative(alternatives):
    return min(alternatives, key=lambda path: (-path.magnitude, path.nodes), default=None)


def score_shock(shock: Shock, edges: pd.DataFrame, universe, *, gross_output=None, draws=200, seed=29) -> pd.DataFrame:
    """Score first-order routes and one supply-chain step in a dated universe.

    Internal draft: IO supports sector shocks. Geographic fallback and
    revenue-weighted non-sector IO seeds remain to be wired.
    The supplied universe must already be resolved at the requested date.
    """
    if shock.node_type not in PRINCIPAL or shock.kind not in SHOCK_TYPES:
        raise ValueError("unsupported shock")
    if not isinstance(draws, int) or draws < 1:
        raise ValueError("draws must be a positive integer")
    cutoff, day = _pit.as_of_point(shock.as_of)
    event_day = _pit.world_dates([shock.event_date]).iloc[0]
    if day >= event_day:
        raise ValueError("as_of must be before the shock date")
    companies = sorted(set(universe) - {shock.node})
    selected = _usable_edges(edges, cutoff, day)
    paths, covered = _first_order(shock, selected)
    _add_chain(paths, shock, selected)
    _add_sector_io(paths, shock, selected, gross_output, cutoff)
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
            state = "exposed" if any((company, channel) in totals for channel in PRINCIPAL[shock.node_type]) else "not_exposed"
        main = max(
            (channel for channel in applicable if (company, channel) in ranks),
            key=lambda channel: CHANNEL_WEIGHT[channel] * ranks[company, channel],
            default=None,
        )
        for channel in applicable:
            key = company, channel
            path = _representative(paths[key])
            result.append({
                "entity_id": company, "channel": channel,
                "state": "exposed" if path else "not_exposed",
                "raw_score": totals.get(key, 0.0),
                "channel_rank": ranks.get(key),
                **_path_fields(path),
            })
        lower, upper = bands.get(company, (None, None))
        result.append({
            "entity_id": company, "channel": "combined", "state": state,
            "score": combined.get(company), "rank_p10": lower, "rank_p90": upper,
            "main_channel": main, **_path_fields(_representative(paths[company, main])),
        })
    return pd.DataFrame(result).assign(
        n_universe=len(companies), n_scored=len(scored), n_unknown=len(companies) - len(scored),
    )
