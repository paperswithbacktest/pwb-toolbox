# Calcul des expositions WM9

Le module `pwb.world_model.propagate` calcule une exposition unitaire
sur des entrées locales. Le contrat de sortie est défini dans
[data-api #188](https://github.com/paperswithbacktest/data-api/pull/188).
Le calcul reçoit un univers déjà résolu à la date d'observation et vérifie
que cette date précède la date du choc. Les preuves sont filtrées à la fin
de journée de New York. Pour les fenêtres, le calcul choisit d'abord la
période de référence la plus récente, puis sa publication connue, même
lorsque plusieurs méthodes documentent la même relation. Pour un secteur,
il applique l'intervalle à la dernière publication connue de la relation.

Le calcul couvre les relations géographiques directes, secteurs, clients
et fournisseurs, un pas de chaîne, le comouvement et le canal entrées-sorties.
Il lit des parts de PIB datées pour les replis géographiques et des chiffres
d'affaires datés pour amorcer l'entrées-sorties avec un choc non sectoriel. Le choc de demande dans ce dernier canal exige les
productions brutes de la même édition BEA. Les arguments du bootstrap sont
fixés par défaut à 200 tirages et une graine de 29. Les tests utilisent
exclusivement des graphes synthétiques.

Les sociétés sans donnée sur les canaux principaux conservent l'état
`unknown`. Leurs chemins au second ordre restent consultables et leurs rangs
restent vides. Le plafond de 60 % est actuellement appliqué à chaque chemin
par rapport à la somme brute du canal avant amortissement. C'est une
convention à confirmer pour le gel, puisqu'un chemin unique ne peut
représenter au plus 60 % de sa propre somme finale.

`build_shock_list` conserve les meilleurs scores et les plus grandes sociétés
inconnues après calcul sur l'univers complet. Il produit un identifiant de
méthode à partir des paramètres et des deux tables de référence relues.

Les preuves des replis géographiques et des amorces sectorielles incluent
les pièces qui justifient les coefficients utilisés. Le gel des paramètres
et le câblage des entrées réelles dans le lot L6 restent à faire.


Le champ `order` sert au filtre du lecteur et suit le canal. Le champ
`path_hops` compte séparément les étapes du chemin affiché. Pour un choc
financier, deux entreprises du même secteur ont un chemin à deux étapes
et un canal de premier ordre. La révision d'un secteur est lue par
entreprise et début d'intervalle, puis la date détermine l'intervalle actif.
Le plafond de 60 % et l'amortissement s'appliquent à la chaîne, à
l'entrées-sorties et au comouvement. Un chemin sectoriel financier reste
visible pour une société sans donnée client–fournisseur. Son état
combiné reste inconnu et elle ne reçoit aucun rang.

## Lire les listes précalculées et simuler un choc

Le lecteur prend les fichiers Parquet annuels d'une génération locale scellée.
Il choisit la dernière fin de mois commune à tous les composants demandés,
pour la méthode et l'univers de classement indiqués. Avec `available_at=None`,
il peut lire une liste publiée après `as_of`. Pour un backtest, renseigner la
date limite de publication avec `available_at` ou `--available-at`.
Les dates des preuves sont contrôlées par rapport à la date d'observation
retenue. Le lecteur renvoie `snapshot_age_days` et émet un avertissement
si l'âge dépasse `max_age_days` (45 jours par défaut, réglable avec
`--max-age-days`).

```bash
python -m pwb.world_model.shock_lists \
  --shards /path/to/generation/data \
  --as-of 2026-03-31 \
  --available-at 2026-04-03T15:00:00+00:00 \
  --max-age-days 45 \
  --method shock:v1:1234abcd \
  --components '[{"node":"EAAAAAAAAAAAA","kind":"demand_loss","intensity":1.0}]'
```

Un choc unitaire lu sur tous les canaux conserve le rang et la bande
bootstrap stockés. Un choc composé recalcule les rangs sur l'union des listes
stockées. Il somme les impacts signés par société et canal, classe leur
magnitude absolue, puis applique la pondération des canaux. La réponse
renvoie `net_impact_by_channel`, `channel_weights`, `ranked_on` et le
chemin de la plus forte contribution. Les unités restent propres à chaque
canal et les bandes du choc unitaire restent réservées à ce choc. Une
exposition nulle connue, un canal absent et une société inconnue restent
distincts. Les compteurs de couverture incluent les sociétés hors des
lignes classées conservées pour chaque liste unitaire.

La recette locale charge le producteur et sa fixture synthétique depuis
un checkout de [data-api #236](https://github.com/paperswithbacktest/data-api/pull/236).
Depuis un environnement de test où le paquet `paperswithbacktest` est installé,
lancer la commande suivante à la racine de ce dépôt.

```bash
PWB_DATA_API_CHECKOUT=/path/to/data-api \
  python -m pytest -q tests/test_world_model_shock_integration.py
```
