# UrbanMap Gen : traduction d’images aériennes en cartes routières

Groupe G06 — Ettayeb BENCHEKROUNE, Taha EL BAL, Ilyass SEKOUNI | EMSI | Année universitaire 2026/2027

## Résumé

Nous comparons cinq variantes de génération et une référence classique sur 1 098 paires Maps. D_final, une extension de Pix2Pix intégrant attention, blocs résiduels et ASPP, obtient une IoU de 56,90 %, un F1 de 71,14 % et un rappel de connexion de 70,24 %. Les résultats mesurent l’accord avec des masques colorimétriques de cartes stylisées, et non une vérité terrain indépendante.

Mots-clés : traduction image-à-image, Pix2Pix, segmentation routière, topologie, télédétection, GAN.

## 1. Introduction

La traduction satellite vers carte routière doit préserver les intersections et limiter les routes inventées. Pix2Pix associe un générateur U-Net à un discriminateur PatchGAN. Nous étudions les pertes de contours et de topologie, puis des extensions architecturales.

## État de l’art (Related Work)

Les GAN [1] apprennent une distribution par compétition générateur-discriminateur. U-Net [2] préserve les détails spatiaux par connexions de saut. Pix2Pix [3] adapte les GAN conditionnels à la traduction appariée. DeepLabv3+ [4] exploite le contexte multi-échelle par ASPP ; Attention U-Net [5] module les caractéristiques pertinentes. clDice [6] cible la conservation topologique des structures tubulaires. Les blocs résiduels [8], la perte Tversky [9] et l’extraction de graphes routiers [10] complètent ces approches. UrbanMap combine ces idées pour limiter les ruptures routières, sans prétendre introduire chacune de ces techniques.

## 2. Données et méthode

## Architecture et pipeline

Figure 1. Schéma fonctionnel D_final : encodeur-décodeur résiduel, attention sur les connexions et contexte multi-échelle ASPP.

Figure 2. Le discriminateur conditionnel juge les patches des paires réelles et générées. Le générateur apprend simultanément la fidélité L1 et la cohérence locale.

Figure 3. Pipeline commun de génération et évaluation.

## Préparation des données et expérimentation

Les paires Maps sont séparées en image satellite et carte cible, redimensionnées conjointement à 256 pixels. Le partitionnement est figé avant entraînement ; les contrôles SHA256 et pHash recherchent les doublons exacts et perceptuels. Les augmentations spatiales doivent rester synchronisées entre entrée et cible. D_final utilise des recadrages 256 depuis 286 pixels, rotations à 90 degrés et augmentation photométrique. V10 utilise Maps, DeepGlobe et Massachusetts Roads : 6 985 train, 749 validation, 1 772 test après filtrage. Les masques des deux corpus routiers ne sont pas des cartes RGB Maps ; les scores multi-domaines ne sont donc pas directement interchangeables.

D_final : 200 epochs réalisées, batch 8, Adam 0,0002, beta1 0,5, EMA 0,999, graine 42. La perte combine GAN + 100 L1 + 10 contours + 5 clDice + 2 Tversky. clDice favorise le recouvrement des squelettes ; Tversky pondère faux positifs et faux négatifs. La meilleure valeur enregistrée du critère de sélection est 0,57721 à epoch 200. Les courbes de validation ci-dessous ne sont pas les résultats du test final.

Figure 4. Historique réel de validation D_final. [Figure withheld pending image rights review.]

Maps : 985 images train, 110 validation et 1 098 test officiel. Partitions figées, satellite à gauche, résolution commune 256 × 256. A : Pix2Pix standard, adversarial + L1. B : ajout de la perte de contours. C : ajout de soft-clDice sur probabilité routière différentiable. A/B/C : 100 epochs, Adam 0,0002, graine 42. V10 : entraînement multi-domaines à 512 px avec tête routière. D_final : U-Net résiduel, attention, ASPP, PatchGAN, L1, contours, clDice et Tversky. La référence classique applique CLAHE, Otsu et ouverture morphologique à l’image aérienne.

## Détail des modèles et probabilité routière différentiable

A : référence U-Net/PatchGAN, perte adversariale et 100 L1. B : ajoute 10 Ledge, somme des distances L1 entre différences horizontales et verticales. C : ajoute 5 Ltopologie. Dans losses.py, RGB = (x+1)/2, V = max(R,G,B), delta = V-min(R,G,B), S = 255 delta/(V+epsilon), H calculé par secteur RGB sur [0,180]. Pour chaque borne active a,b, la probabilité p multiplie sigmoid((z-a)/5) et sigmoid((b-z)/5). Les opérations sont différentiables presque partout. La squelettisation douce utilise min/max pooling, ouverture et ReLU sur 15 itérations. Avec sp=skeleton(p), st=skeleton(t), a=(sum(sp*t)+epsilon)/(sum(sp)+epsilon), b=(sum(st*p)+epsilon)/(sum(st)+epsilon), Ltopologie=1-2ab/(a+b+epsilon), epsilon=1e-6. Le gradient atteint ainsi le générateur sans seuillage binaire.

V10 : initialisation aléatoire, 512 px, trois domaines, 80 epochs, batch 4, U-Net avec blocs résiduels, attention, tête routière et deux discriminateurs PatchGAN à différentes échelles. La perte générateur associe adversarial, 20 L1 RGB pondérée, 14 perte routière et 5 contours. La perte routière combine focal, Tversky (0,4 FP / 0,6 FN) et topologie douce. Le post-traitement relie des extrémités compatibles selon distance, orientation et support probabiliste. Sur le protocole natif du masque Continuity, IoU 35,25 %, F1 51,19 % et rappel connexion 22,41 % ; ces chiffres ne sont pas directement comparables au tableau commun après stylisation.

D_final : U-Net résiduel avec attention sur les sauts et ASPP, PatchGAN, EMA et pertes GAN + 100 L1 + 10 contours + 5 clDice + 2 Tversky. Le gain mesuré ne permet pas d'isoler l'effet de chaque composant.

Les générateurs et discriminateurs A/B/C sont initialisés depuis zéro dans train.py, sans chargement de poids préentraînés. Les partitions train et validation interne proviennent du train officiel Maps ; le dossier val officiel est réservé au test. Le redimensionnement à 256 pixels limite la mémoire et le coût de calcul, au détriment des routes fines.

V10 RGB désigne la sortie brute du GAN, sans score commun distinct vérifié. V10 Road Head désigne la tête routière directe (IoU Maps 34,93 %, F1 50,89 % dans le protocole natif initial). V10 Continuity ajoute la reconnexion des extrémités : rappel de connexion 22,41 % sur le masque natif et 7,95 % après stylisation et extraction HSV V4. Les intervalles bootstrap correspondent exclusivement au second protocole.

## Formalisation des pertes

Dans les équations (1–12), x est le satellite, y la cible, et y chapeau la carte générée. D retourne les logits PatchGAN ; les chevrons désignent la moyenne des éléments, et B la moyenne sur le batch. A/B/C utilisent BCEWithLogitsLoss et des différences finies RGB. C applique soft-clDice aux deux probabilités HSV douces, avec cible détachée, 15 itérations et epsilon 10^-6, comme défini précédemment. D_final utilise MSE adversariale (LSGAN), Sobel sur luminance g=0,299R+0,587G+0,114B, noyau horizontal Sobel divisé par 4, noyau vertical transposé et padding répliqué. Sa perte clDice utilise 10 itérations, lissage 1 dans les deux rapports topologiques et une cible HSV binaire ; Tversky utilise les sommes par image puis la moyenne du batch. Les poids affichés sont les poids nominaux de configuration.

Equations (1–12). Pertes implémentées. [Figure withheld pending image rights review.]

## Comparaison à budget identique : état expérimental

A/B/C ont 100 epochs ; D_final 200 ; V10 80 avec échantillonnage multi-domaines. Le checkpoint D_final à epoch 100 n'est pas disponible dans le dossier de résultats. Une comparaison à budget égal nécessite un checkpoint intermédiaire ou un nouvel entraînement, puis une évaluation commune ; égaliser les epochs ne suffit pas à égaliser les mises à jour ou le temps GPU. Aucun résultat à budget identique n'est revendiqué.

## 3. Validation HSV

Les 30 masques routiers préannotés ont fait l’objet d’une vérification visuelle humaine, confirmée par Sekouni Ilyass le 13 décembre 2026. Les 30 fichiers ont été réenregistrés ; 29 restent identiques aux brouillons. La revue est déclarative. Les 20 premières tuiles servent à la calibration et les 10 autres au contrôle. Aucun ajustement sur le test officiel.

| Filtre / partition | IoU % | F1 % | Préc. % | Rappel % |
| --- | --- | --- | --- | --- |
| D_final HSV / calibration | 34.47 | 49.79 | 52.96 | 48.96 |
| D_final HSV / holdout | 33.53 | 49.42 | 52.37 | 47.41 |
| HSV V4 / calibration | 36.29 | 51.91 | 50.02 | 55.94 |
| HSV V4 / holdout | 34.36 | 50.38 | 47.54 | 53.99 |

La concordance limitée avec les annotations impose de considérer HSV comme une référence proxy. Les résultats sur le contrôle sont distincts des scores de génération.

## 4. Résultats sur le test officiel

Extraction HSV V4 commune sur les cartes RGB générées et cibles. Tolérance spatiale 3 pixels, 500 paires de points, graine 42. Les moyennes sont calculées par image, en excluant les valeurs indéfinies. Les six méthodes couvrent les mêmes 1 098 images.

| Modèle | IoU % | F1 % | Préc. % | Rappel % |
| --- | --- | --- | --- | --- |
| D_final | 56.90 | 71.14 | 78.07 | 68.08 |
| A | 40.08 | 55.27 | 67.61 | 50.74 |
| B | 38.85 | 54.85 | 50.80 | 65.91 |
| C | 36.61 | 52.55 | 52.52 | 59.92 |
| V10 Continuity | 29.35 | 44.13 | 60.37 | 39.30 |
| Classique | 11.87 | 20.71 | 16.59 | 32.45 |

| Modèle | Compos. | Rupt. % | Conn. P % | Conn. R % | Faux px |
| --- | --- | --- | --- | --- | --- |
| D_final | 1.54 | 29.76 | 99.04 | 70.24 | 139.56 |
| A | 3.21 | 60.01 | 99.16 | 39.99 | 254.16 |
| B | 2.23 | 45.17 | 98.53 | 54.83 | 796.88 |
| C | 2.68 | 54.68 | 99.22 | 45.32 | 672.54 |
| V10 Continuity | 8.19 | 92.05 | 99.60 | 7.95 | 233.67 |
| Classique | 241.38 | 95.79 | 98.69 | 4.21 | 3024.21 |

D_final améliore l’IoU de 16,82 points par rapport à A et réduit les ruptures de 50,41 % en relatif. V10 Continuity est évalué sur la carte stylisée issue de la tête routière après reconnexion, puis seuillée par HSV V4, et non sur la sortie RGB brute du GAN. Les scores historiques utilisant des protocoles différents sont conservés dans les archives et ne sont pas fusionnés.

## Définition des métriques topologiques

Les squelettes prédits S_p et de référence S_t sont étiquetés en connexité 8. Pour chaque image, 500 paires de points distincts du squelette de référence sont tirées avec une graine 42 réinitialisée par image. Une paire est réellement connectée si ses points appartiennent à la même composante de référence ; elle est prédite connectée si les deux points sont à au plus 3 pixels du squelette prédit et si leurs plus proches pixels prédits appartiennent à la même composante. TP_c, FP_c et FN_c comptent les décisions correspondantes. Si le squelette prédit est vide et la référence contient au moins deux points, le code fixe FN_c=1. Les rapports à dénominateur nul sont NaN et exclus des moyennes. Le taux de rupture est le complément du rappel de connexion, non une mesure indépendante. Les faux pixels sont des pixels du squelette prédit à distance euclidienne supérieure à 3 pixels de la référence.

Equations (13–15). Métriques topologiques. [Figure withheld pending image rights review.]

## Étude d’ablation et incertitude statistique

A constitue la référence GAN + L1. B ajoute les contours : IoU -1,23 point, rappel de connexion +14,84 points et davantage de faux pixels. C ajoute la régularisation de continuité : par rapport à B, IoU -2,24 points et rappel de connexion -9,51 points. Ces résultats ne démontrent pas un bénéfice systématique de chaque perte. D_final change plusieurs facteurs simultanément ; son gain ne peut être attribué à un seul composant. Une seule graine limite les conclusions.

Bootstrap percentile à 95 % [7] : 10 000 tirages avec remise de 1 098 tuiles, graine 42, moyennes ignorant les valeurs indéfinies. Les intervalles reflètent la variabilité des tuiles, pas celle des entraînements ni la dépendance géographique.

| Model | IoU IC95 % | F1 IC95 % | Conn. recall IC95 % |
| --- | --- | --- | --- |
| A | 39.16–40.98 | 54.19–56.32 | 38.35–41.63 |
| B | 38.17–39.52 | 54.05–55.64 | 53.45–56.20 |
| C | 35.96–37.24 | 51.75–53.32 | 43.88–46.73 |
| V10 Continuity | 28.69–30.00 | 43.28–44.97 | 7.28–8.62 |
| D_final | 56.02–57.75 | 70.21–72.01 | 68.79–71.64 |
| classic | 11.52–12.22 | 20.17–21.25 | 3.53–4.95 |

## Coût de calcul

A/B/C : durées historiques rapportées respectivement 6 052,8 s, 6 056,8 s et 6 194,5 s (100 époques chacune). Les journaux CSV originaux correspondants n’ont pas été retrouvés lors de la dernière recherche ; ces valeurs historiques ne sont donc pas revérifiées indépendamment.

D_final : 200 epochs, somme des durées enregistrées 5 562,3 s (1 h 32 min 42 s). V10 : 80 epochs, durée totale rapportée 6 711,8 s (1 h 51 min 52 s), GPU T4. Ces durées murales ne mesurent pas le temps GPU actif ; les heures GPU facturées et le nombre exact de GPU pour D_final ne sont pas établis par ces journaux. Aucun total GPU global fiable ne peut être annoncé.

## 5. Discussion et déploiement

Figure 5. Comparaison sur les 1 098 images du test commun. [Figure withheld pending image rights review.]

Analyse détaillée : D_final dépasse A de 16,82 points IoU et 15,87 points F1. B augmente le rappel par rapport à A mais produit davantage de faux pixels routiers. La précision de connexion élevée doit être interprétée avec le rappel : V10 Continuity conserve seulement 7,95 % des connexions de référence. IoU = TP/(TP+FP+FN), F1 = 2TP/(2TP+FP+FN). Les faux pixels correspondent au squelette prédit hors tolérance de la référence.

## Résultats visuels réels

Figure 6. Benguerir_rural: satellite, carte D_final, superposition (de gauche à droite). Exemples externes sans annotation indépendante. [Figure withheld pending image rights review.]

Figure 7. Fes: satellite, carte D_final, superposition (de gauche à droite). Exemples externes sans annotation indépendante. [Figure withheld pending image rights review.]

Figure 8. Valencia: satellite, carte D_final, superposition (de gauche à droite). Exemples externes sans annotation indépendante. [Figure withheld pending image rights review.]

Figure 9. Oujda: satellite, carte D_final, superposition (de gauche à droite). Exemples externes sans annotation indépendante. [Figure withheld pending image rights review.]

## Avantages et pistes d’amélioration

Avantages : génération automatique de cartes stylisées, meilleure continuité mesurée, moins de faux pixels et interface de comparaison reproductible. Priorités : annoter indépendamment les routes fines et intersections, améliorer la référence HSV, tester plusieurs graines avec intervalles de confiance appariés, séparer les zones géographiques, comparer la tête routière et la sortie RGB à protocole identique, calibrer les seuils uniquement sur validation et mesurer le temps de calcul. Une conversion en graphe routier avec vérification humaine est nécessaire avant toute exploitation SIG.

D_final est retenu pour Streamlit : import satellite, génération de carte, masque et superposition. Les exemples de Benguerir, Fès, Valencia et Oujda illustrent le fonctionnement, mais ne constituent pas une validation indépendante. Les limites comprennent les seuils HSV imparfaits, une seule graine, les différences de budgets et de corpus, et l’absence de vérité terrain indépendante sur le test Maps. La supériorité observée est descriptive, sans test statistique de significativité dans ce protocole final.

## Étude de mémorisation

60 tuiles test tirées sans remise (graine 42), comparées aux 985 cartes train par HOG normalisé (128 px, cellules 16 px, blocs 2 x 2). Distance cosinus au plus proche voisin. Seuil fixé au 5e percentile des distances des 110 cartes validation vers train : 0.06767.

| Model | Mean distance | Flags / 60 |
|---|---:|---:|
| A | 0.18019 | 0 |
| B | 0.17318 | 0 |
| C | 0.17537 | 0 |
| V10 Continuity | 0.26101 | 0 |
| D_final | 0.19407 | 0 |

Figure 11. Deux paires les plus proches par modèle : carte générée à gauche, cible du train à droite, distance cosinus et seuil calibré sur validation. [Figure withheld pending image rights review.]

Ce diagnostic de similarité structurelle ne prouve ni ne réfute la mémorisation ; il ne couvre que Maps, pas les autres corpus V10.

## Comparaison visuelle commune

Les quatre premières tuiles du tirage sont présentées sans sélection qualitative. V10 Continuity produit une carte stylisée à partir de sa tête routière, et non la sortie RGB brute du GAN.

Figure 10. Quatre tuiles du test : satellite, référence, A, B, C, V10 Continuity et D_final. [Figure withheld pending image rights review.]

Figure 12. Cartes d’erreurs des quatre tuiles de la figure 10 : référence blanche, vrais positifs verts, faux positifs rouges, faux négatifs bleus, fond noir. [Figure withheld pending image rights review.]

Les figures 10 et 12 montrent les omissions et les ajouts par rapport au masque HSV approximatif. Les ruptures et intersections incorrectes nécessitent une analyse du squelette ; le recouvrement des pixels ne suffit pas à établir la connectivité.

À titre descriptif, D_final à epoch 100 : IoU validation 44.10 %, F1 58.08 %. Ce ne sont pas des scores test à budget égal.

## 6. Conclusion

L’ablation principale A/B/C montre que B augmente le rappel de connexion de 39,99 % à 54,83 %, mais augmente les faux pixels. C ne confirme pas un bénéfice systématique de la perte de continuité. D_final constitue une extension expérimentale : IoU 56,90 %, F1 71,14 %, rappel de connexion 70,24 % sous le protocole commun. Ces gains descriptifs ne permettent pas d’isoler une contribution causale, faute de budget identique et de plusieurs graines. Une annotation indépendante du test et une validation géographique externe sont nécessaires avant un usage cartographique opérationnel.

## Contributions

Ettayeb BENCHEKROUNE : données et prétraitement. Taha EL BAL : architecture et contours. Ilyass SEKOUNI : topologie, évaluation et Streamlit. Code et rédaction assistés par ChatGPT.

Reproductibilité : outputs/final_science/strict_common_per_image.csv, strict_common_summary.csv, bootstrap95.csv, memorization_final.csv et hsv_review_split.csv. Lancer app.py avec Streamlit.

## Références

[1] I. Goodfellow et al., "Generative Adversarial Nets," NeurIPS, 2014.

[2] O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," MICCAI, 2015.

[3] P. Isola et al., "Image-to-Image Translation with Conditional Adversarial Networks," CVPR, 2017.

[4] L.-C. Chen et al., "Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation," ECCV, 2018.

[5] O. Oktay et al., "Attention U-Net: Learning Where to Look for the Pancreas," arXiv:1804.03999, 2018.

[6] S. Shit et al., "clDice: A Novel Topology-Preserving Loss Function for Tubular Structure Segmentation," CVPR, 2021.

[7] B. Efron and R. Tibshirani, An Introduction to the Bootstrap. Chapman & Hall, 1993.

[8] K. He et al., "Deep Residual Learning for Image Recognition," CVPR, 2016.

[9] S. S. M. Salehi, D. Erdogmus, and A. Gholipour, "Tversky Loss Function for Image Segmentation Using 3D Fully Convolutional Deep Networks," MLMI, 2017.

[10] F. Bastani et al., "RoadTracer: Automatic Extraction of Road Networks from Aerial Images," CVPR, 2018.
