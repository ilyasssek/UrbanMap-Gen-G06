# UrbanMap Gen: Translating Aerial Images into Road Maps

Group G06 - Ettayeb BENCHEKROUNE, Taha EL BAL, Ilyass SEKOUNI | EMSI | Academic year 2026/2027

## Abstract

We compare five generation variants and a classical baseline on 1,098 paired Maps images. D_final, an extension of Pix2Pix incorporating attention, residual blocks and ASPP, achieves an IoU of 56.90%, an F1-score of 71.14% and a connection recall of 70.24%. These results measure agreement with color-based masks extracted from stylized maps, rather than independent ground truth.

Keywords: image-to-image translation, Pix2Pix, road segmentation, topology, remote sensing, GAN.

## 1. Introduction

Satellite-to-road-map translation must preserve intersections and limit hallucinated roads. Pix2Pix combines a U-Net generator with a PatchGAN discriminator. We investigate edge and topology losses, followed by architectural extensions.

## Related Work

GANs [1] learn distributions through generator-discriminator competition. U-Net [2] preserves spatial detail through skip connections. Pix2Pix [3] adapts conditional GANs to paired translation. DeepLabv3+ [4] exploits multi-scale context through ASPP; Attention U-Net [5] modulates relevant features. clDice [6] targets topology preservation in tubular structures. Residual learning [8], Tversky loss [9] and graph-based road extraction [10] provide complementary approaches to structural fidelity. UrbanMap combines these ideas to reduce road breaks, without claiming novelty for each technique.

## 2. Data and Method

## Architecture and pipeline

Figure 1. D_final functional diagram: residual encoder-decoder, attention on skip connections and multi-scale ASPP context.

Figure 2. The conditional discriminator scores patches of real and generated pairs. The generator jointly learns L1 fidelity and local consistency.

Figure 3. Common generation and evaluation pipeline.

## Data preparation and experimentation

Maps pairs are split into satellite and target map images and jointly resized to 256 pixels. Splits are fixed before training; SHA256 and pHash checks search for exact and perceptual duplicates. Spatial augmentations must remain synchronized between input and target. D_final uses 256-pixel crops from 286-pixel images, 90-degree rotations and photometric augmentation. V10 uses Maps, DeepGlobe and Massachusetts Roads: 6,985 training, 749 validation and 1,772 test samples after filtering. Road masks from the latter datasets are not Maps RGB targets; multi-domain scores are therefore not directly interchangeable.

D_final: 200 completed epochs, batch 8, Adam 0.0002, beta1 0.5, EMA 0.999, seed 42. The loss combines GAN + 100 L1 + 10 edge + 5 clDice + 2 Tversky. clDice encourages skeleton overlap; Tversky weights false positives and false negatives. The best recorded selection criterion is 0.57721 at epoch 200. The validation curves below are not final test results.

Figure 4. Actual D_final validation history. [Figure withheld pending image rights review.]

Maps: 985 training images, 110 validation images and 1,098 official test images. Fixed splits, satellite image on the left, common resolution of 256 x 256 pixels. A: standard Pix2Pix, adversarial loss + L1. B: addition of edge loss. C: addition of soft-clDice applied to differentiable road probabilities. A/B/C: 100 epochs, Adam at 0.0002, seed 42. V10: multi-domain training at 512 pixels with a road prediction head. D_final: residual U-Net, attention, ASPP, PatchGAN, L1, edge loss, clDice and Tversky. The classical baseline applies CLAHE, Otsu thresholding and morphological opening to the aerial image.

## Model details and differentiable road probability

A: U-Net/PatchGAN baseline, adversarial loss and 100 L1. B adds 10 edge loss, the sum of L1 distances between horizontal and vertical differences. C adds 5 topology loss. In losses.py, RGB=(x+1)/2, V=max(R,G,B), delta=V-min(R,G,B), S=255 delta/(V+epsilon), H computed by RGB sector on [0,180]. For each active bound a,b, probability p multiplies sigmoid((z-a)/5) and sigmoid((b-z)/5). Operations are differentiable almost everywhere. Soft skeletonization uses min/max pooling, opening and ReLU for 15 iterations. With sp=skeleton(p), st=skeleton(t), a=(sum(sp*t)+epsilon)/(sum(sp)+epsilon), b=(sum(st*p)+epsilon)/(sum(st)+epsilon), topology loss=1-2ab/(a+b+epsilon), epsilon=1e-6. Gradients reach the generator without hard thresholding.

V10: random initialization, 512 pixels, three domains, 80 epochs, batch 4, residual U-Net with attention, road head and two multi-scale PatchGAN discriminators. Generator loss combines adversarial, 20 weighted RGB L1, 14 road loss and 5 edge loss. Road loss combines focal, Tversky (0.4 FP / 0.6 FN) and soft topology. Postprocessing reconnects compatible endpoints using distance, orientation and probability support. Native Continuity mask protocol yields IoU 35.25%, F1 51.19% and connection recall 22.41%; these figures are not directly comparable with the common table after stylization.

D_final: residual U-Net with skip attention and ASPP, PatchGAN, EMA and GAN + 100 L1 + 10 edge + 5 clDice + 2 Tversky. The measured gain does not isolate individual components.

The A/B/C training function constructs fresh generators and discriminators and applies random initialization without loading pretrained weights. The official Maps validation directory is reserved for testing; internal validation is drawn from the official training directory, as verified in splits.json. Resizing to 256 x 256 preserves paired alignment and reduces GPU memory and compute requirements, at the expense of narrow-road detail.

V10 RGB denotes the raw GAN color output; no verified separate common-protocol score is available for it. V10 Road Head denotes the direct probability-mask branch (Maps test IoU 34.93%, F1 50.89% in the original native evaluation). V10 Continuity adds endpoint bridging. Its native mask connection recall is 22.41%; after stylization and common HSV extraction it is 7.95%. The bootstrap intervals apply only to the latter.

## Formal loss definitions

In equations (1–12), x is the satellite image, y the target, and y hat the generated map. D returns PatchGAN logits; angle brackets denote elementwise means and B denotes the batch mean. A/B/C use BCEWithLogitsLoss and RGB finite differences. C applies soft-clDice to both soft HSV probabilities, with the target detached, 15 iterations and epsilon 10^-6, as defined above. D_final uses least-squares adversarial loss (LSGAN), Sobel gradients of luminance g=0.299R+0.587G+0.114B, horizontal Sobel kernel divided by 4, its transpose vertically, and replicate padding. Its clDice uses 10 iterations, smoothing 1 in both topology ratios and a binary HSV target; Tversky uses per-image sums followed by batch averaging. Displayed weights are nominal configuration weights.

Equations (1–12). Implemented loss functions. [Figure withheld pending image rights review.]

## Equal-budget comparison: experimental status

A/B/C use 100 epochs; D_final 200; V10 80 with multi-domain sampling. The epoch-100 D_final checkpoint is unavailable in the results directory. Equal-budget comparison requires an intermediate checkpoint or retraining followed by common evaluation; equal epochs alone do not equalize updates or GPU time. No equal-budget result is claimed.

## 3. HSV Validation

The 30 pre-annotated road masks underwent human visual review, confirmed by Sekouni Ilyass on December 13, 2026. All 30 files were saved again; 29 remain identical to the drafts. The review is self-reported. The first 20 tiles are used for calibration and the remaining 10 for holdout assessment. No tuning was performed on the official test set.

| Filter / split | IoU % | F1 % | Precision % | Recall % |
| --- | --- | --- | --- | --- |
| D_final HSV / calibration | 34.47 | 49.79 | 52.96 | 48.96 |
| D_final HSV / holdout | 33.53 | 49.42 | 52.37 | 47.41 |
| HSV V4 / calibration | 36.29 | 51.91 | 50.02 | 55.94 |
| HSV V4 / holdout | 34.36 | 50.38 | 47.54 | 53.99 |

Limited agreement with the annotations means that HSV must be treated as a proxy reference. Holdout results are distinct from generation performance scores.

## 4. Official Test Results

The same HSV V4 extraction is applied to generated and target RGB maps. Spatial tolerance: 3 pixels; 500 point pairs; seed 42. Metrics are averaged per image, excluding undefined values. All six methods cover the same 1,098 images.

| Model | IoU % | F1 % | Precision % | Recall % |
| --- | --- | --- | --- | --- |
| D_final | 56.90 | 71.14 | 78.07 | 68.08 |
| A | 40.08 | 55.27 | 67.61 | 50.74 |
| B | 38.85 | 54.85 | 50.80 | 65.91 |
| C | 36.61 | 52.55 | 52.52 | 59.92 |
| V10 Continuity | 29.35 | 44.13 | 60.37 | 39.30 |
| Classical | 11.87 | 20.71 | 16.59 | 32.45 |

| Model | Components | Breaks % | Conn. P % | Conn. R % | False px |
| --- | --- | --- | --- | --- | --- |
| D_final | 1.54 | 29.76 | 99.04 | 70.24 | 139.56 |
| A | 3.21 | 60.01 | 99.16 | 39.99 | 254.16 |
| B | 2.23 | 45.17 | 98.53 | 54.83 | 796.88 |
| C | 2.68 | 54.68 | 99.22 | 45.32 | 672.54 |
| V10 Continuity | 8.19 | 92.05 | 99.60 | 7.95 | 233.67 |
| Classical | 241.38 | 95.79 | 98.69 | 4.21 | 3024.21 |

D_final improves IoU by 16.82 percentage points over A and reduces the break rate by 50.41% in relative terms. V10 Continuity is evaluated here by applying HSV V4 to the stylized map rendered from its postprocessed road head, not the raw GAN RGB output. Historical scores obtained using different protocols are retained in the archives and are not pooled.

## Topological metric definitions

Predicted and reference skeletons S_p and S_t are labelled with 8-connectivity. For each image, 500 pairs of distinct reference skeleton points are sampled with seed 42 reset per image. A pair is truly connected if both points share a reference component; it is predicted connected if both lie within 3 pixels of the predicted skeleton and their nearest predicted pixels share a component. TP_c, FP_c and FN_c count the corresponding decisions. If the predicted skeleton is empty and the reference has at least two points, the implementation sets FN_c=1. Zero-denominator ratios are NaN and excluded from means. Break rate is the complement of connection recall, not an independent metric. False road pixels count predicted skeleton pixels farther than 3 Euclidean pixels from the reference.

Equations (13–15). Topological metrics. [Figure withheld pending image rights review.]

## Ablation study and statistical uncertainty

A is the GAN + L1 baseline. B adds edge loss: IoU -1.23 points, connection recall +14.84 points and more false pixels. C adds continuity regularization: relative to B, IoU -2.24 points and connection recall -9.51 points. These results do not establish a systematic benefit for each loss. D_final changes multiple factors simultaneously; its gain cannot be attributed to a single component. One seed limits conclusions.

95% percentile bootstrap [7]: 10,000 resamples of 1,098 tiles with replacement, seed 42, means excluding undefined values. Intervals reflect tile variability, not training variability or geographic dependence.

| Model | IoU 95% CI | F1 95% CI | Conn. recall 95% CI |
| --- | --- | --- | --- |
| A | 39.16–40.98 | 54.19–56.32 | 38.35–41.63 |
| B | 38.17–39.52 | 54.05–55.64 | 53.45–56.20 |
| C | 35.96–37.24 | 51.75–53.32 | 43.88–46.73 |
| V10 Continuity | 28.69–30.00 | 43.28–44.97 | 7.28–8.62 |
| D_final | 56.02–57.75 | 70.21–72.01 | 68.79–71.64 |
| classic | 11.52–12.22 | 20.17–21.25 | 3.53–4.95 |

## Computational cost

A/B/C: previously reported durations were 6,052.8 s, 6,056.8 s and 6,194.5 s, respectively (100 epochs each). The corresponding original CSV logs were not located in the latest search; these historical values have not been independently reverified.

D_final: 200 epochs, sum of recorded epoch durations 5,562.3 s (1 h 32 min 42 s). V10: 80 epochs, reported total duration 6,711.8 s (1 h 51 min 52 s), T4 GPU. These wall-clock durations do not measure active GPU time; billed GPU hours and exact GPU count for D_final are not established by these logs. No reliable overall GPU total can be reported.

## 5. Discussion and Deployment

Figure 5. Comparison on the 1,098 common test images. [Figure withheld pending image rights review.]

Detailed analysis: D_final exceeds A by 16.82 IoU points and 15.87 F1 points. B improves recall over A but produces more false road pixels. High connection precision must be interpreted alongside recall: V10 Continuity retains only 7.95% of reference connections. IoU = TP/(TP+FP+FN), F1 = 2TP/(2TP+FP+FN). False pixels are predicted skeleton pixels outside reference tolerance.

## Actual qualitative results

Figure 6. Benguerir_rural: satellite, D_final map, overlay (left to right). External examples without independent annotations. [Figure withheld pending image rights review.]

Figure 7. Fes: satellite, D_final map, overlay (left to right). External examples without independent annotations. [Figure withheld pending image rights review.]

Figure 8. Valencia: satellite, D_final map, overlay (left to right). External examples without independent annotations. [Figure withheld pending image rights review.]

Figure 9. Oujda: satellite, D_final map, overlay (left to right). External examples without independent annotations. [Figure withheld pending image rights review.]

## Advantages and future work

Advantages: automatic stylized map generation, improved measured continuity, fewer false pixels and a reproducible comparison interface. Priorities: independently annotate narrow roads and intersections, improve the HSV reference, test multiple seeds with paired confidence intervals, separate geographic regions, compare the road head and RGB output under identical protocols, calibrate thresholds only on validation and measure runtime. Road graph conversion with human verification is required before GIS use.

D_final is selected for Streamlit: satellite image upload, map generation, mask extraction and overlay. Examples from Benguerir, Fes, Valencia and Oujda illustrate the application but do not constitute independent validation. Limitations include imperfect HSV thresholds, a single random seed, differences in training budgets and datasets, and the lack of independent ground truth on the Maps test set. The observed superiority is descriptive; no statistical significance test was performed under this final protocol.

## Memorization study

60 test tiles sampled without replacement (seed 42), compared with 985 training maps using normalized HOG (128 px, 16-pixel cells, 2 x 2 blocks). Nearest-neighbor cosine distance. Threshold set at the fifth percentile of the 110 validation-to-training distances: 0.06767.

| Model | Mean distance | Flags / 60 |
| --- | --- | --- |
| A | 0.18019 | 0 |
| B | 0.17318 | 0 |
| C | 0.17537 | 0 |
| V10 Continuity | 0.26101 | 0 |
| D_final | 0.19407 | 0 |

Figure 11. Two closest generated-to-training pairs per model from the 60-tile sample, with cosine distances and validation-calibrated threshold. Left: generated map; right: nearest training target. [Figure withheld pending image rights review.]

This structural similarity diagnostic neither proves nor rules out memorization; it covers Maps only, not the other V10 datasets.

## Common visual comparison

The first four sampled tiles are shown without qualitative selection. V10 Continuity produces a stylized map from its road head rather than raw GAN RGB.

Figure 10. Four fixed test tiles: satellite, target map, A, B, C, V10 Continuity and D_final. Rows follow the seed-42 sample order. [Figure withheld pending image rights review.]

Figure 12. Pixel-level errors for the four fixed tiles in Figure 10. White: HSV reference; green: true positives; red: false positives; blue: false negatives. Black: background. [Figure withheld pending image rights review.]

Figures 10 and 12 illustrate the distinction between missing reference roads (blue) and additional predicted roads (red). These discrepancies may reflect stylization or imperfect HSV extraction rather than physical road absence. Interrupted paths and incorrect junctions require inspection of the underlying skeleton; pixel overlap alone cannot establish graph connectivity.

Descriptively, D_final at epoch 100: validation IoU 44.10%, F1 58.08%. These are not equal-budget test scores.

## 6. Conclusion

The primary A/B/C ablation shows that edge loss improves connection recall from 39.99% to 54.83% while increasing false road pixels; the continuity loss in C does not improve this trade-off consistently. D_final, an experimental extension with multiple architectural and training changes, reaches 56.90% IoU, 71.14% F1 and 70.24% connection recall under the common protocol. Its advantage is descriptive, not an isolated causal effect. V10 illustrates the sensitivity of topology metrics to output representation. Independent annotations, matched computational budgets and multiple seeds remain necessary before operational cartographic use.

## Contributions

Ettayeb BENCHEKROUNE: data and preprocessing. Taha EL BAL: architecture and edge losses. Ilyass SEKOUNI: topology, evaluation and Streamlit. Code and writing assisted by ChatGPT.

Reproducibility: outputs/final_science/strict_common_per_image.csv, strict_common_summary.csv, bootstrap95.csv, memorization_final.csv and hsv_review_split.csv. Run app.py with Streamlit.

## References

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
