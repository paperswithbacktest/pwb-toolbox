# Publier une version

Ce dépôt publie deux distributions, toujours ensemble et au même numéro :

- **paperswithbacktest** (`import pwb`) : le code ;
- **pwb-toolbox** (`compat/pwb-toolbox`, `import pwb_toolbox`) : l'alias de dépréciation, qui
  exige `paperswithbacktest>=` la même version.

Une version est un tag `vX.Y.Z` sur `main`. `.github/workflows/release.yml` vérifie, teste,
construit, fait tourner de vrais backtests du catalogue, puis publie sur PyPI par *trusted
publishing*. Personne ne publie à la main (`twine upload` depuis un poste, c'est fini), et rien
n'est tagué sans l'accord d'Édouard.

## Politique de version (à partir de 0.2.0)

[SemVer](https://semver.org/lang/fr/) : `MAJEURE.MINEURE.CORRECTIF`.

| Changement | Numéro | Exemples |
|---|---|---|
| Rupture : une fonction, un paramètre ou un comportement par défaut retiré ou changé de façon incompatible ; un résultat de backtest qui change pour une fiche qui n'a rien demandé | **majeure** (`1.0.0`) | retirer `PWB_BACKTEST_ENGINE`, changer le moteur par défaut, changer la règle de roll par défaut |
| Nouvelle fonction, nouveau paramètre, nouveau jeu lu, ou **dépréciation** (l'ancien chemin marche encore et avertit) | **mineure** (`0.3.0`) | `load_futures_chain`, `run_strategy(futures=...)`, renommer en gardant un alias |
| Correction sans changement d'API (même signature, même défaut ; le résultat change seulement là où il était faux) | **correctif** (`0.2.1`) | une colonne mal lue, un plantage, un cache invalide |

Tant que la majeure vaut 0, une rupture se fait **seulement** après une dépréciation publiée dans
une mineure précédente et annoncée dans le CHANGELOG avec la version où elle tombera ; la
version qui la fait tomber est une mineure et le dit en tête de sa section (« Rupture »). À
partir de 1.0.0, une rupture est une majeure, sans exception.

Pourquoi c'est important : chaque fiche du catalogue déclare la version minimale dont elle a
besoin (`# requires: paperswithbacktest>=0.3.0`, contrôlé dans papers par
`tools/check_runtime.py` contre `runtime.lock`). Une nouvelle fonction dans un correctif ferait
mentir cette déclaration ; une rupture dans une mineure casserait des fiches qui ne demandaient
rien.

## CHANGELOG obligatoire

Toute pull request qui change le comportement ou l'API ajoute une ligne sous
`## Unreleased` dans `CHANGELOG.md`, dans la rubrique qui donne le numéro : **Rupture**,
**Ajouts**, **Dépréciations**, **Corrections**. La pull request de version renomme la section en
`## X.Y.Z (JJ mois AAAA)`. Le workflow refuse un tag dont la version n'a pas sa section datée.

Le CHANGELOG est aussi la source de la table « fonction → version d'introduction » de papers
(`tools/toolbox_api.py`, qui lit les roues publiées et recoupe le CHANGELOG) : un nom nouveau
doit y apparaître sous la version qui l'introduit.

## La pull request de version (`release/X.Y.Z`)

- [ ] `version` dans `setup.cfg` **et** `compat/pwb-toolbox/setup.cfg`, `__version__` dans
      `pwb/__init__.py`, et `paperswithbacktest>=X.Y.Z` dans `compat/pwb-toolbox/setup.cfg` (le
      workflow vérifie les quatre contre le tag).
- [ ] `CHANGELOG.md` : la section datée, rien d'oublié depuis le tag précédent
      (`git log vPRÉCÉDENT..main --first-parent`).
- [ ] La dépendance `tradewind>=` relevée si la version s'appuie sur un comportement nouveau du
      moteur (et ce dernier déjà sur PyPI).
- [ ] `tools/release/e2e_expected_changes.txt` : une ligne par classe d'actifs dont le Sharpe
      doit bouger, avec la raison ; vide sinon.
- [ ] CI verte.

## Tag et publication (accord d'Édouard)

1. Fusionner la pull request de version ; taguer le commit de fusion `vX.Y.Z` ; pousser le tag.
2. `release.yml` :
   - `check` : versions, CHANGELOG, tests, construction, `twine check`, import des roues ;
   - `e2e` : `tools/release/e2e.py`, une fiche par classe (actions, ETF, forex, futures) lancée
     par le harnais de papers dans l'environnement de `runtime.lock`, contre la version
     précédente le même jour. Échoue si un run échoue, si la version importée n'est pas
     X.Y.Z, ou si un Sharpe s'écarte de plus de 0,02 sans être déclaré ;
   - `publish` (environnement `pypi`) : paperswithbacktest, puis l'alias pwb-toolbox.
3. Après publication : papers, pull request qui relève `runtime.lock` ; website,
   `scripts/sync_runtime_lock.sh` puis reconstruction de l'image du worker **hors d'un run
   mensuel** (vérifier les DAG en cours avant).

## Ce qu'il faut configurer une fois (Édouard)

**PyPI**, pour chacun des deux projets (`paperswithbacktest` et `pwb-toolbox`) :
*Manage project → Publishing → Add a new publisher → GitHub*, avec

| Champ | Valeur |
|---|---|
| Owner | `paperswithbacktest` |
| Repository name | `pwb-toolbox` |
| Workflow name | `release.yml` |
| Environment name | `pypi` |

Ensuite, retirer les jetons d'API PyPI qui servaient à `twine upload` (*Account settings → API
tokens*), pour qu'il ne reste qu'un chemin de publication.

**GitHub**, dans `paperswithbacktest/pwb-toolbox` → *Settings* :

- *Environments → New environment* `pypi` ; y cocher *Required reviewers* (Édouard) et limiter
  *Deployment branches and tags* aux tags `v*` : la publication attend alors un clic.
- *Secrets and variables → Actions* :
  - `PAPERS_READ_TOKEN` : jeton fin (*fine-grained*), dépôt `paperswithbacktest/papers` seul,
    permission *Contents: Read-only* (le job `e2e` lit les fiches et le harnais ; le dépôt est
    privé, ce dépôt-ci public : aucun code de fiche n'est copié ici) ;
  - `HF_ACCESS_TOKEN` : jeton Hugging Face *read* d'un compte qui a accepté les jeux à accès
    restreint (Futures-Daily-Price compris).
- *Rules → Rulesets* (conseillé) : tags `v*` créables par les administrateurs seulement.

Rien n'est publié par la pull request qui introduit ce fichier : le workflow ne réagit qu'à un
tag `v*`.
