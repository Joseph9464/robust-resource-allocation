# Guide d’apprentissage

## 1. Du problème industriel au modèle

Imaginez trois serveurs et quatre services. En *one-to-one*, chaque
extrémité utilise au plus un lien. En *one-to-many*, un serveur peut
servir plusieurs demandes, chacune rattachée à un seul serveur. Ici les
deux extrémités peuvent avoir plusieurs liens. Capacité et bande
passante sont deux limites distinctes. Un domaine de panne regroupe des
ressources susceptibles de tomber ensemble.

Écrivez la quantité $y_{ij}\ge0$, l’activation binaire $x_{ij}$ et la
pénurie $u_j$. Les contraintes $\sum_jy_{ij}\le C_i$ et
$\sum_iy_{ij}+u_j=d_j$ contrôlent les bilans et les unités.
Une activation autorise une quantité d’au plus $\min(C_i,d_j)$.
Pour une unité servie, le gain marginal vaut $v_j+p_j-c_{ij}$.
Sur plusieurs périodes, $z\ge y_t-y_{t-1}$ et $z\ge y_{t-1}-y_t$
représentent une variation absolue quand $z$ est pénalisé.

## 2. MILP, relaxation et preuve

Dans un MILP, certaines variables sont entières et les contraintes et
l’objectif sont linéaires. L’isolation d’une paire impose
$x_{ij}+x_{ik}\le1$. La relaxation remplace les binaires par des variables
dans $[0,1]$. Son optimum borne l’optimum entier par le haut en maximisation.
Dans le modèle nominal, chaque flux relaxé peut recevoir des activations
binaires. Avec l’isolation, cette propriété peut disparaître.

Le branch-and-bound résout des relaxations, divise les sous-problèmes
fractionnaires et élimine ceux dont la borne ne bat pas le meilleur plan
réalisable. HiGHS emploie une approche branch-and-cut avec présolve et
coupes. Pour un incumbent $L\ne0$ et une borne supérieure $U$, l’écart
reporté vaut $\max(0,U-L)/|L|$. Une limite de temps peut laisser un
incumbent sans preuve d’optimalité.

## 3. Robustesse et dualité

Avec réservation totale $q$, la pénurie $(\xi-q)_+$ croît avec la demande
réalisée $\xi$. Vérifier le coin supérieur suffit sur le produit des
intervalles. Le service fourni peut s’ajuster dans la réservation.

Avec routage fixe, le flux réalisé vaut $r_{ij}\xi_j$. Pour protéger
une charge qui dépend de plusieurs demandes, maximisez
$\sum_j a_je_j$ sous $0\le e_j\le1$ et $\sum_je_j\le\Gamma$.
On utilise les plus grands coefficients, avec éventuellement une
fraction du suivant. Un prix $\lambda$ pour le budget et des prix
$\mu_j$ pour les bornes donnent le dual
$\min\Gamma\lambda+\sum_j\mu_j$ sous $\lambda+\mu_j\ge a_j$.
La dualité forte s’applique car le primal est faisable et borné.

## 4. Scénarios et information

La réservation stochastique est commune avant observation. Chaque
scénario choisit ses flux dans cette réservation. L’espérance pondère
les valeurs de recours par des probabilités de somme un. Partager les
réservations impose la non-anticipativité. En horizon glissant,
observez la demande courante, prolongez-la par persistance, optimisez
puis appliquez la première décision. Le modèle de prévision de phase 10
doit au contraire réserver avant de voir la demande courante.

## 5. Algorithmes, code et résultats

Le glouton trie les liens par priorité puis gain marginal. Chaque
choix peut rendre un meilleur choix futur impossible. La recherche
locale ajoute, retire, échange ou réaffecte du flux tout en préservant
les contraintes. Les modules `models` construisent les contraintes,
`algorithms` résout et `evaluation` reconstruit les bilans. Commencez
par les cas calculables à la main dans `tests`. Exécutez
`python -m pytest -v` et les expériences documentées dans le README.
Pour lire un tableau, vérifiez le statut, le critère, l’information
disponible à la décision et le nombre de graines.

## Exercices corrigés

1. **Capacité et coût.** Une demande de 5 vaut 4 par unité. La pénurie coûte 2 par unité. Deux capacités de 2 et 4 coûtent 1 et 3. **Correction.** Les gains 5 et 3 sont positifs. Allouer 2 puis 3. La valeur nette est $20-2-9=9$.
2. **Écart.** L’incumbent d’une maximisation vaut 80 et sa borne vaut 88. **Correction.** L’écart vaut 10 %, l’optimum est dans $[80,88]$.
3. **Intervalles.** Pour $q=7$ et $\xi\in[5,9]$, quelle pénurie garantir ? **Correction.** Au plus 2, atteints à $\xi=9$.
4. **Budget fractionnaire.** Pour $a=(5,3,1)$ et $\Gamma=1.5$, donnez un primal et un dual optimaux. **Correction.** $e=(1,0.5,0)$ et $(\lambda,\mu)=(3,(2,0,0))$ valent tous deux 6,5.
5. **Non-anticipativité.** Deux scénarios ont des besoins 1 et 4. Peut-on réserver 1 ou 4 selon le scénario avant observation ? **Correction.** Une réservation commune doit couvrir 4 si le service est obligatoire.
6. **Résilience.** Où placer deux unités pour garantir une unité après la perte de n’importe lequel de deux domaines ? **Correction.** Placez une unité dans chaque domaine.
7. **Valeur décisionnelle.** Une prévision corrige de petites erreurs aux heures creuses. Sa MAE baisse, mais les sous-estimations aux heures de pointe augmentent. **Correction.** Les coûts de pénurie peuvent augmenter et dégrader la décision.
8. **Fuite.** Comment tester la causalité à l’origine $t$ ? **Correction.** Figez le modèle, modifiez les demandes à partir de $t$ et comparez la prévision à $t$. Ses entrées s’arrêtent à $t-1$.
