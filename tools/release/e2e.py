"""Test de bout en bout d'une version, avant PyPI : de vrais backtests du catalogue.

    python tools/release/e2e.py --papers ../papers --wheels dist/ --work /tmp/e2e

Lancé par `.github/workflows/release.yml` sur le tag, et à la main sur un poste. Pour chaque
cas de `tools/release/e2e_cases.tsv` (une fiche par classe d'actifs), deux backtests le même
jour sur les mêmes données :

- **candidate** : les roues construites (`--wheels`, paperswithbacktest et l'alias pwb-toolbox)
  installées sans dépendances dans un venv propre qui suit `runtime.lock` de papers (toutes les
  autres versions du catalogue) ;
- **précédente** : la dernière version publiée (`--previous`, par défaut celle que donne
  runtime.lock), dans un second venv identique par ailleurs.

Chaque run passe par le harnais de papers (`backtester.py`, la fiche inchangée), dans son
propre processus. Le script échoue (code 1) si :
- un run de la candidate échoue ou rend une NAV vide ;
- la version importée n'est pas `--expect-version` ;
- le Sharpe de la candidate s'écarte de celui de la précédente de plus de `--tolerance`
  (0,02 par défaut), sauf si la classe est listée, avec sa raison, dans
  `tools/release/e2e_expected_changes.txt` (fichier tenu dans la pull request de version).

Un test qui ne vérifie que « status ok » passe même quand le résultat est faux (0.1.43,
novembre 2026) : ce sont les chiffres qui sont comparés. Rapport : `report.md` et
`results.json` dans `--work` (et le résumé du job GitHub).

Accès aux données : comme le catalogue (`HF_ACCESS_TOKEN` ou `PWB_API_KEY` dans
l'environnement) ; le script ne lit aucun fichier `.env`. Futures-Daily-Price est à accès
restreint : le compte du jeton doit l'avoir accepté.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIBRARY_LINES = ("paperswithbacktest", "pwb-toolbox", "pwb_toolbox")

RUNNER = r'''
import json, sys, os, time
sys.path.insert(0, os.getcwd())
import importlib.metadata as md
from backtester import Backtester
code = open(sys.argv[1], encoding="utf-8").read()
t0 = time.time()
b = Backtester()
b.backtest(code)
nav = [row["value"] for row in b.strategy.log_data]
import pwb
print("E2E " + json.dumps({
    "version": getattr(pwb, "__version__", None),
    "tradewind": md.version("tradewind"),
    "sharpe": float(b.metrics.get("sharpeRatio", float("nan"))),
    "annual_return": float(b.metrics.get("annualReturn", float("nan"))),
    "max_drawdown": float(b.metrics.get("maxDrawdown", float("nan"))),
    "bars": len(nav),
    "final_nav": float(nav[-1]) if nav else None,
    "first_date": b.strategy.log_data[0]["date"] if nav else None,
    "last_date": b.strategy.log_data[-1]["date"] if nav else None,
    "seconds": round(time.time() - t0, 1),
}))
'''


def sh(*cmd, **kw):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], check=True, **kw)


def read_tsv(path: Path) -> list[list[str]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            rows.append(line.split("\t"))
    return rows


def make_venv(where: Path, python: str, lock: Path, library: list[str]) -> Path:
    """Un venv : runtime.lock sans la bibliothèque, puis `library` sans dépendances, le fork en dernier."""
    sh(python, "-m", "venv", where)
    py = where / "bin" / "python"
    sh(py, "-m", "pip", "install", "-q", "--upgrade", "pip")
    constraints = where / "runtime-without-library.txt"
    kept = [
        line for line in lock.read_text(encoding="utf-8").splitlines()
        if not line.strip().lower().replace("_", "-").startswith(LIBRARY_LINES)
    ]
    constraints.write_text("\n".join(kept) + "\n", encoding="utf-8")
    sh(py, "-m", "pip", "install", "-q", "-r", constraints)
    sh(py, "-m", "pip", "install", "-q", "--no-deps", *library)
    fork = [line.strip() for line in kept if line.strip().startswith("pwb-backtrader==")]
    if fork:
        sh(py, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", fork[0])
    subprocess.run([str(py), "-m", "pip", "check"], check=False)  # informatif
    return py


def run_case(py: Path, papers: Path, strategy: str, timeout: int) -> dict:
    env = {**os.environ, "TQDM_DISABLE": "1", "MPLBACKEND": "Agg", "PYTHONHASHSEED": "0"}
    start = time.time()
    try:
        proc = subprocess.run(
            [str(py), "-c", RUNNER, str(papers / strategy)],
            cwd=papers, capture_output=True, text=True, timeout=timeout, env=env,
        )
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "seconds": timeout}
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("E2E "):
            return {"status": "ok", **json.loads(line[4:])}
    return {"status": "error", "seconds": round(time.time() - start, 1),
            "error": (proc.stderr or proc.stdout).strip()[-1500:]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--papers", type=Path, required=True, help="checkout de papers (backtester.py, runtime.lock, fiches)")
    parser.add_argument("--wheels", type=Path, required=True, help="dossier des roues candidates")
    parser.add_argument("--work", type=Path, default=Path("/tmp/pwb-e2e"))
    parser.add_argument("--cases", type=Path, default=HERE / "e2e_cases.tsv")
    parser.add_argument("--expected-changes", type=Path, default=HERE / "e2e_expected_changes.txt")
    parser.add_argument("--previous", help="version publiée de référence (défaut : celle de runtime.lock)")
    parser.add_argument("--expect-version", help="la version que la candidate doit annoncer")
    parser.add_argument("--tolerance", type=float, default=0.02, help="écart de Sharpe toléré")
    parser.add_argument("--timeout", type=int, default=2400)
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args(argv)

    args.work.mkdir(parents=True, exist_ok=True)
    lock = args.papers / "runtime.lock"
    wheels = sorted(glob.glob(str(args.wheels / "*.whl")))
    if not wheels:
        print(f"aucune roue dans {args.wheels}", file=sys.stderr)
        return 1
    previous = args.previous
    if not previous:
        for line in lock.read_text(encoding="utf-8").splitlines():
            if line.startswith("paperswithbacktest=="):
                previous = line.split("==", 1)[1].strip()
    prev_reqs = [f"paperswithbacktest=={previous}", f"pwb-toolbox=={previous}"]
    if tuple(int(x) for x in previous.split(".")[:2]) < (0, 2):
        prev_reqs = [f"pwb-toolbox=={previous}"]

    candidate_py = make_venv(args.work / "venv-candidate", args.python, lock, wheels)
    previous_py = make_venv(args.work / "venv-previous", args.python, lock, prev_reqs)

    expected = {row[0] for row in read_tsv(args.expected_changes)} if args.expected_changes.exists() else set()
    results, failures = [], []
    for row in read_tsv(args.cases):
        cls, strategy = row[0], row[1]
        cand = run_case(candidate_py, args.papers, strategy, args.timeout)
        prev = run_case(previous_py, args.papers, strategy, args.timeout)
        verdict = "ok"
        if cand["status"] != "ok" or not cand.get("bars"):
            verdict = f"ÉCHEC : candidate {cand['status']}"
        elif args.expect_version and cand.get("version") != args.expect_version:
            verdict = f"ÉCHEC : version importée {cand.get('version')}, attendue {args.expect_version}"
        elif prev["status"] == "ok":
            delta = cand["sharpe"] - prev["sharpe"]
            if abs(delta) > args.tolerance:
                verdict = (f"écart attendu ({delta:+.3f})" if cls in expected
                           else f"ÉCHEC : Sharpe {delta:+.3f} contre {previous} (tolérance {args.tolerance})")
        else:
            verdict = f"référence {previous} : {prev['status']} (non comparé)"
        if verdict.startswith("ÉCHEC"):
            failures.append(cls)
        results.append({"class": cls, "strategy": strategy, "candidate": cand, "previous": prev, "verdict": verdict})
        print(f"{cls}: {verdict}", flush=True)

    def fmt(r, key):
        v = r.get(key)
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    lines = [f"# Bout en bout : candidate contre {previous}", "",
             "| classe | Sharpe candidate | Sharpe précédente | NAV finale cand. | barres | secondes | verdict |",
             "|---|---|---|---|---|---|---|"]
    for r in results:
        c, p = r["candidate"], r["previous"]
        lines.append(f"| {r['class']} | {fmt(c, 'sharpe')} | {fmt(p, 'sharpe')} | {fmt(c, 'final_nav')} "
                     f"| {c.get('bars')} | {c.get('seconds')} | {r['verdict']} |")
    for r in results:
        if r["candidate"].get("error"):
            lines += ["", f"## {r['class']} : erreur", "```", r["candidate"]["error"], "```"]
    report = "\n".join(lines) + "\n"
    (args.work / "report.md").write_text(report, encoding="utf-8")
    (args.work / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(report)
    print(report)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
