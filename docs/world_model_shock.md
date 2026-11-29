# Calcul des expositions WM9

Le module `pwb_toolbox.world_model.propagate` calcule une exposition unitaire
sur des entrées locales. Le contrat de sortie est défini dans
[data-api #188](https://github.com/paperswithbacktest/data-api/pull/188).
Le calcul reçoit un univers déjà résolu à la date d'observation et vérifie
que cette date précède la date du choc. Les preuves sont filtrées à la fin
de journée de New York.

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

Le brouillon attend le gel des paramètres, la mise en forme des preuves
pour les replis géographiques et les amorces sectorielles, et le câblage
des entrées réelles dans le lot L6.
