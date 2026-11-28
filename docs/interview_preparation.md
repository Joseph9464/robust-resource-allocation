# Préparation à l’entretien technique

1. **Qu’est-ce qui rend le problème combinatoire ?** Dans la variante opérationnelle, une activation est une décision discrète et l’isolation exclut certaines combinaisons d’arêtes. Le nominal sans isolation a une interprétation en flot continu.
2. **Pourquoi un MILP ?** Les bilans et coûts sont linéaires. Les activations binaires représentent les cohabitations interdites, tandis que les flux continus autorisent le partage.
3. **Comment fonctionne HiGHS ici ?** Pyomo transmet le modèle via APPSI. HiGHS présolve, résout des relaxations et mène une recherche avec coupes pour les modèles entiers. L’interface extrait son statut, son incumbent et sa borne disponibles.
4. **Pourquoi calculer la relaxation ?** Son optimum est une borne supérieure en maximisation. Dans les formulations nominales, chaque flot relaxé peut recevoir des activations entières, ce qui explique l’égalité des valeurs.
5. **Comment interpréter le MIP gap ?** L’écart relatif compare l’incumbent à la borne en divisant par la valeur absolue de l’incumbent lorsque ce ratio est défini. Il mesure l’incertitude restante du solveur.
6. **Quand peut-on annoncer un optimum ?** Quand le statut établit l’optimalité selon les tolérances du solveur. Une solution faisable sur limite de temps donne seulement un incumbent.
7. **Pourquoi cette borne de lien ?** Le flux ne dépasse ni la capacité de sa source ni la demande totale de sa destination. Leur minimum contrôle mieux la relaxation qu’une borne arbitraire.
8. **Pourquoi une égalité au bilan ?** Elle interdit de valoriser du service excédentaire et rend explicites les contributions du service et de la pénurie.
9. **Comment linéariser la réaffectation ?** Deux inégalités minorent la variation absolue. Lorsque son tarif est positif, l’optimisation choisit une variable auxiliaire égale à cette variation.
10. **Comment modéliser l’incertitude ?** Des intervalles, un budget de chocs ou une distribution discrète décrivent des informations différentes et conduisent à des garanties différentes.
11. **Pourquoi le coin supérieur suffit-il ?** La pénurie $\max(0,\xi-q)$ croît avec $\xi$, et le produit d’intervalles contient le point où toutes les demandes sont maximales.
12. **Que protège Gamma ?** La capacité est garantie lorsque la somme des amplitudes normalisées respecte le budget prévu pour la période, y compris pour les budgets fractionnaires.
13. **Comment choisir Gamma ?** Évaluer les pics conjoints plausibles, puis comparer le service, les dépassements et le coût sur des données de calibration séparées.
14. **Pourquoi dualiser ?** Une infinité de chocs admissibles est remplacée par un système linéaire fini. Le problème interne est un LP faisable et borné, donc les deux optima coïncident.
15. **Qu’est-ce que le Price of Robustness ?** Ici, c’est l’optimum nominal moins la valeur nominale du plan robuste, sous le même critère de maximisation.
16. **Robuste ou stochastique ?** Le robuste protège vis-à-vis d’un ensemble. Le stochastique optimise une espérance sous une distribution représentée par des scénarios.
17. **Qu’est-ce que la non-anticipativité ?** Les choix avant observation sont communs aux scénarios indiscernables. Le modèle impose une seule réservation commune.
18. **Quand choisir des scénarios équiprobables ?** Pour des tirages i.i.d. de la distribution de référence. Des événements rares suréchantillonnés ou des strates peuvent demander d’autres poids.
19. **Pourquoi limiter l’horizon ?** Cela réduit la taille des problèmes et permet de réviser les prévisions. Un horizon court peut toutefois ignorer des transitions coûteuses.
20. **Comment garantir la résilience ?** Je vérifie le service qui reste hors de chacun des domaines pris séparément. Cette garantie suppose une panne unique et des flux sans reroutage.
21. **L’élasticité augmente-t-elle la bande passante ?** Le projet modélise ces limites séparément. Leur relation dépendrait des matériels et des contrats.
22. **Complexité du glouton ?** Il trie $E$ liens compatibles de marge positive en $O(E\log E)$ après lecture du tableau dense, puis les parcourt une fois.
23. **Pourquoi la recherche locale peut-elle manquer l’optimum ?** Son voisinage n’explore qu’une période à la fois et des transferts maximaux. Une amélioration peut exiger des mouvements coordonnés.
24. **Comment passer à l’échelle ?** Mesurer construction, mémoire et résolution, puis comparer représentation creuse, décomposition, horizons plus courts et heuristiques.
25. **Comment intégrer les prévisions ?** Construire des variables connues avant décision, calibrer des intervalles sur une fenêtre séparée et fournir prévisions et rayons au modèle d’allocation.
26. **La plus faible MAE assure-t-elle la meilleure décision ?** Les pénuries et pondérations varient selon les demandes. Sur la graine 42, la régression a une meilleure MAE et le gradient boosting une meilleure valeur avec intervalles.
27. **Que signifie 90 % de couverture ?** C’est une cible marginale de calibration vérifiée empiriquement. Une garantie simultanée pour des séries dépendantes nécessiterait d’autres hypothèses.
28. **Comment valider les résultats ?** Séparer entraînement et test, partager les trajectoires, utiliser plusieurs graines et archiver les statuts, les métriques et les commandes.
29. **Pourquoi des dataclasses en Python ?** Elles rendent explicites les champs et les formes attendues. Le code valide dimensions et domaines aux points d’entrée.
30. **Que vérifiez-vous indépendamment du solveur ?** Les bilans, capacités, compatibilités, isolations et quantités survivantes sont recalculés à partir des flux. De petits cas donnent des objectifs calculables à la main.
31. **Comment structurer Git ?** Isoler les phases en commits cohérents, accompagnés de tests et d’une note de méthode pour retrouver les hypothèses en relisant les changements.
32. **Quelles sont vos limites principales ?** Données synthétiques, trois graines, coûts et pannes simplifiés, capacités connues et niveaux de recours différents entre politiques.
33. **Comment adapter le projet à Orange Innovation ?** Identifier d’abord les délais de décision, niveaux de service et domaines de panne. Ensuite confronter les hypothèses à des données autorisées et calibrer le compromis coût–risque.
34. **Qu’est-ce que le decision-focused learning ?** Il utilise la perte de décision en aval pour entraîner le prédicteur. Ici, les modèles sont ajustés sur les demandes puis évalués séparément sur les décisions.

## Pitch oral en français

Je suis étudiant en Master 2 Mathématiques et Applications, parcours
ACSYON à l’Université de Limoges. J’ai développé un projet personnel
sur l’allocation de ressources sous demande incertaine. Plusieurs
ressources peuvent servir une demande, et chacune peut servir
plusieurs demandes, avec un coût quand le plan change dans le temps.

J’ai formalisé le problème en optimisation linéaire mixte, puis comparé
le déterministe à des politiques robustes, stochastiques et à horizon
glissant. Le budget d’incertitude protège la charge agrégée des
ressources. Des tests indépendants reconstruisent les contraintes
sur les flux, notamment le service restant après la perte d’un domaine.

Sur des trajectoires synthétiques communes, j’ai comparé sept politiques
et mesuré séparément les dépassements de capacité. L’horizon glissant
obtient la meilleure moyenne dans ce protocole, où il connaît la
demande courante. J’ai ensuite étudié le lien entre qualité de prévision
et valeur de décision. Sur certaines graines, les deux critères
classent les méthodes différemment. En stage, je voudrais confronter
les garanties et les délais de décision à un cas réseau réel, puis
calibrer la protection avec les équipes et les données disponibles.

## Two-minute pitch in English

I am a second-year master's student in Mathematics and Applications in
the ACSYON track at the University of Limoges. I developed an independent
project on allocating shared resources under uncertain demand. A request
can draw on several resources, and each resource can serve several
requests, with a charge when allocations change over time.

I formulated the problem as a mixed-integer program and compared
deterministic, robust and stochastic policies with rolling-horizon
planning. The uncertainty budget protects aggregate resource loads,
while independent checks verify flow feasibility and surviving
service after a failure domain is lost.

I compared seven policies on common synthetic test trajectories.
Rolling horizon achieved the highest mean value in this protocol,
where it observes current demand before acting. I also assessed
forecasting models on predictive error and downstream allocation
quality. Those metrics ranked approaches differently on some seeds.
For an industrial extension, I would validate the timing and service
assumptions with domain experts and calibrate protection against
representative workloads and operational constraints.
