# UrbanMap Gen v3 — Pix2Pix (U-Net + PatchGAN) : image aérienne → carte routière

Conforme à la **fiche 06 — UrbanMap Gen** : Pix2Pix U-Net + PatchGAN entraîné depuis zéro, jeu Maps (val officiel
= test), variantes **A** (référence), **B** (+ contours), **C** (+ continuité clDice sur probabilité HSV douce),
**référence classique**, extraction HSV validée sur ≥ 30 tuiles annotées, métriques IoU / F1 / composantes /
ruptures / connectivité / fausses routes, IC 95 % par bootstrap. Modèle final **D** = même approche Pix2Pix avec un
générateur U-Net résiduel attentionnel multi-échelle (voir `docs/ARTICLE_UrbanMap.md`).

## État actuel (12/12/2026) — à lire
| Élément | État |
|---|---|
| Code (modèles, pertes, HSV, métriques, entraînement, évaluation, app, notebook) | ✅ écrit, 15 tests unitaires OK, chaîne complète testée sur CPU avec données synthétiques |
| Reprise après interruption, budget horaire, AMP, EMA, early stopping | ✅ testés (reprise vérifiée) |
| Entraînement réel sur Maps (GPU) | ❌ **non lancé** : pas de GPU local, pas d'accès Kaggle/Colab configuré |
| Résultats, checkpoint final, rapport PDF | ❌ dépendent de l'entraînement ; aucun résultat n'est inventé |
| Anciens modèles V7/V8/V9/A/B/C/B_V2 | ❌ introuvables sur cette machine → à copier dans `checkpoints/legacy/` |
| Annotations manuelles HSV (≥ 30 tuiles) | ❌ à réaliser par le groupe (`scripts/export_annotation_tiles.py`) |

## Structure
```
urbanmap/      hsv.py (extraction dure + différentiable) · models.py · losses.py · metrics.py · data.py · infer.py · classical.py
scripts/       audit_and_split.py · export_annotation_tiles.py · calibrate_hsv.py · train.py · evaluate.py
               prepare_external.py · external_gallery.py · make_report.py · make_synthetic_maps.py (tests seulement)
configs/       A_pix2pix · B_edge · C_cldice · D_final · abl_* (ablations)   [+ hsv_params.json après calibration]
app/           streamlit_app.py · models_registry.json
notebooks/     UrbanMap_Kaggle_Colab.ipynb  (pipeline GPU complet, reprise automatique)
docs/          ARTICLE_UrbanMap.md · DIAGNOSTIC_V8_V9.md · DATA_CARD.md
tests/         test_core.py
checkpoints/   <modèle>/best.pt · legacy/ (anciens poids, jamais supprimés)
```

## Installation
```
pip install -r requirements.txt
python -m pytest -q tests
```

## Pipeline complet
1. **Données** : télécharger `maps.tar.gz` (dépôt Pix2Pix) dans `data/` et l'extraire → `data/maps/{train,val}`.
2. **Audit + partitions figées** : `python scripts/audit_and_split.py --root data/maps --out splits/splits.json`
3. **Annotation HSV** : `python scripts/export_annotation_tiles.py --root data/maps --splits splits/splits.json --out annotations/val30`
   puis peindre les routes (voir `annotations/val30/INSTRUCTIONS.txt`), puis
   `python scripts/calibrate_hsv.py --ann annotations/val30 --out configs/hsv_params.json`
4. **Test court** : `python scripts/train.py --config configs/D_final.json --data-root data/maps --splits splits/splits.json --hsv configs/hsv_params.json --out runs/smoke --smoke`
5. **Entraînement** (GPU) : même commande sans `--smoke`, avec `--out runs/D_final --max-hours 8`. Relancer la même
   commande reprend depuis `runs/D_final/last.pt`. Idem pour `A_pix2pix`, `B_edge`, `C_cldice`, puis `abl_*`.
6. **Évaluation** : calibration de l'échelle sur **validation**, puis test (le script refuse de calibrer sur le test) :
   ```
   python scripts/evaluate.py --split val  --calibrate --models A=runs/A_pix2pix/best.pt B=… C=… D=runs/D_final/best.pt --classical --data-root data/maps --splits splits/splits.json --out results/val_calibration
   python scripts/evaluate.py --split test --calib-file results/val_calibration/calibration.json --models … --classical --reference A --save-preds --data-root data/maps --splits splits/splits.json --out results/test
   ```
7. **Externe** : `python scripts/prepare_external.py --kind massachusetts --src <dossier> --out data/external/massachusetts`
   puis `evaluate.py --external data/external/massachusetts/val --calibrate …` et `--external …/test --calib-file …`.
8. **30 images réelles** : `python scripts/external_gallery.py --in data/real30 --main D=checkpoints/D_final/best.pt --compare V8=checkpoints/legacy/V8.pt V9=checkpoints/legacy/V9.pt --legacy V8:unet_256 V9:unet_256 --out results/real30`
9. **Rapport** : `python scripts/make_report.py --runs runs --out report` → `report/results_tables.md` à insérer dans l'article.

Le notebook `notebooks/UrbanMap_Kaggle_Colab.ipynb` enchaîne les étapes 1–9 sur Kaggle ou Colab.

## Application
```
streamlit run app/streamlit_app.py
```
Import d'image, choix de plusieurs modèles (nouveaux + anciens via `app/models_registry.json`), échelle d'entrée,
traitement par tuiles avec chevauchement, carte générée, masque, superposition, comparaison, métriques si une
référence (masque ou carte) est fournie, téléchargement ZIP.

## Code repris et assistance IA (exigence de la fiche)
* Architecture `UnetGenerator` / `NLayerDiscriminator` : réimplémentation fidèle de junyanz/pytorch-CycleGAN-and-pix2pix (BSD).
* Squelette souple clDice : d'après Shit et al. (2021), dépôt officiel jocpae/clDice (vérifier sa licence avant redistribution).
* Ce dépôt v3 (code, tests, notebook, documentation) a été rédigé avec l'assistance de **Claude (Anthropic)** ;
  le groupe reste responsable de la vérification, de l'exécution et de l'interprétation.
