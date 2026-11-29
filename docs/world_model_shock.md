# Calcul des expositions WM9

Le module `pwb_toolbox.world_model.propagate` calcule une exposition unitaire
sur des entrées locales. Le contrat de sortie est défini dans
[data-api #188](https://github.com/paperswithbacktest/data-api/pull/188).
Le calcul reçoit un univers déjà résolu à la date d'observation et vérifie
que cette date précède la date du choc. Les preuves sont filtrées à la fin
de journée de New York.

Ce brouillon couvre les relations géographiques directes, secteurs, clients
et fournisseurs, un pas de chaîne, le comouvement et le canal entrées-sorties
pour les chocs sectoriels. Le choc de demande dans ce dernier canal exige les
productions brutes de la même édition BEA. Les arguments du bootstrap sont
fixés par défaut à 200 tirages et une graine de 29. Les tests utilisent
exclusivement des graphes synthétiques.

Les sociétés sans donnée sur les canaux principaux conservent l'état
`unknown`. Leurs chemins au second ordre restent consultables et leurs rangs
restent vides. Le plafond de 60 % est actuellement appliqué à chaque chemin
par rapport à la somme brute du canal avant amortissement. C'est une
convention à confirmer pour le gel, puisqu'un chemin unique ne peut
représenter au plus 60 % de sa propre somme finale.

Restent à intégrer les poids géographiques issus des éditions WDI, les
revenus point-in-time pour agréger un choc d'entreprise ou de pays par
secteur, puis la méthode versionnée et la sélection des lignes contractuelles.
