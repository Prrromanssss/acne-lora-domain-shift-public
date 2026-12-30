# Low-rank adaptation of an acne segmentation model under skin-tone domain shift

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-F37626?logo=jupyter&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

An acne segmentation model (U-Net + ResNet-34) misses lesions on dark skin. This project measures the drop, finds its cause
(skin colour, camera or face scale) and removes it with LoRA, **without any annotation of dark skin**.
The singular components for the PiSSA and SoMA initialisations are computed by our own numerical methods, without a library SVD.

## Key results

| | base model | with LoRA (rank 8) |
|---|---|---|
| recall, real dark skin | 0.51 | **0.73** |
| recall, light skin | 0.68 | **0.76** |
| recall, strong darkening (ΔL\* 30) | 0.08 | **0.75** |
| trainable parameters | – | 2.8 % |
| saved weights | 93 MB | 2.7 MB |

![Recall under darkening: base model and LoRA with three initialisations](figures/lora_init_rank.png)

- The drop is caused by skin colour: darkening the same photo brings recall almost to zero, lower resolution does not.
- One adapter covers the whole tone range and trains in about 4 minutes on an Apple M4 Pro.
- Not solved: on dark skin the model still confuses acne with other skin diseases.

## Contents

- [Repository layout](#repository-layout)
- [1. Data and scale normalisation](#1-data-and-scale-normalisation)
- [2. Skin profile](#2-skin-profile)
- [3. Model quality on ACNE04 by skin tone](#3-model-quality-on-acne04-by-skin-tone)
- [4. All domains](#4-all-domains)
- [5. Colour or camera](#5-colour-or-camera)
- [6. Which tone intervals to split into](#6-which-tone-intervals-to-split-into)
- [7. PASSION](#7-passion)
- [8. Computing singular components of weight matrices](#8-computing-singular-components-of-weight-matrices)
- [9. LoRA on a simple example (MNIST)](#9-lora-on-a-simple-example-mnist)
- [10. LoRA on the acne model](#10-lora-on-the-acne-model)
- [11. Augmentation, full fine-tuning and training cost](#11-augmentation-full-fine-tuning-and-training-cost)
- [Summary](#summary)
- [References](#references)

## Repository layout

| Path | Contents |
|---|---|
| `src/data/` | data download and face scale normalisation |
| `src/shift/` | skin profile, runs of the base model, darkening and resolution experiments |
| `src/svd/` | own computation of top and bottom singular components and its study on the model weights |
| `src/lora/` | LoRA layer, MNIST check, training and evaluation of adapters, training cost |
| `notebooks/` | [results.ipynb](notebooks/results.ipynb) — domain shift, [svd.ipynb](notebooks/svd.ipynb) — numerical part, [lora.ipynb](notebooks/lora.ipynb) — LoRA |
| `src/common.py` | base model loading, lesion boxes, recall and precision |
| `src/publish.py` | makes the public tables and checks that no PASSION rows get into git |
| `data/` | manifests, face scale labels, recomputed lesion boxes (no images) |
| `results/` | tables produced by the scripts (CSV) |
| `results/passion/` | PASSION: statistics by group only |
| `results/raw/` | the same tables before scale normalisation |
| `figures/` | figures saved by the notebooks |

Scripts are run from the repository root, for example `python -m src.lora.train random_r8 8 random 0 36`.
Images, the base model and adapter weights are not stored in the repository.

### PASSION data

[PASSION](https://arxiv.org/abs/2411.04584) is given by its authors on request, so the repository contains no photos, file names,
patient ids or per-photo rows from it. Only group statistics are published (`results/passion/`); groups of fewer than 10 patients
are merged or left out. The other tables contain ACNE04 and DermaCon-IN only.

### Running the experiments

0. `pip install -r requirements.txt`. The base model goes to `model/`; it is not distributed with the code.
   The DermaCon-IN archive goes to `data/dermacon_full/`, the PASSION archive to `PASSION_MICCAI_2024/` (optional).
1. `python -m src.data.prepare_data` downloads ACNE04 and Fitzpatrick17k and collects the photos,
   `python -m src.data.normalize` brings them to one scale.
2. `python -m src.shift.model_stats`, `python -m src.shift.skin_profile` and the other scripts of `src/shift/`,
   then `bash src/lora/run_lora.sh`. Tables that mix the datasets are written to `private/`, which git ignores.
3. `python -m src.publish` rebuilds the public tables from `private/`, the notebooks read only those.
4. `python -m src.publish --check` before a commit fails if a tracked file contains PASSION rows or patient ids.

The scale of PASSION photos was estimated by hand and is not published: to repeat the experiments on PASSION,
put your own `path,scale` table in `private/data/scale_labels.csv`.

## 1. Data and scale normalisation

| Dataset | Population | Photos after normalisation | Available labels |
|---|---|---|---|
| ACNE04 | China | 1,386 | lesion boxes, severity grade 0–3 |
| DermaCon-IN | India | 274 (face) | Fitzpatrick skin type (FST 3–5) |
| PASSION | Africa (Madagascar, Malawi, Guinea, Tanzania) | 260 (face) | FST 3–6, country; no acne among the labels |
| photo/acne | light skin | 16 | reference group |

The reference scale is the regular model input: the face fills the 1024 frame. Originals are not changed, a copy is made.

- ACNE04: a square around the face (skin mask + 10 %, but not less than 0.75 of the longer side of the frame) is cut
  from the original and resized to 1024, lesion boxes are recomputed.
- DermaCon-IN and PASSION are close-ups of a part of the face. The scale of each photo was estimated from a preview:
  about half of the face width in the frame → 512×512, intermediate case → 704×704, full face width → 1024×1024.
  Photos that do not show the face (ears, back of the head, neck) are excluded.

| | → 512 | → 704 | → 1024 |
|---|---|---|---|
| ACNE04 | — | — | 1,386 |
| DermaCon-IN | 83 | 117 | 74 |
| PASSION | 102 | 71 | 87 |

Checks of the scale estimate:

- the rule "by the number of face zones in the DermaCon-IN labels" agrees with the preview estimate in only 44 % of cases
  (the forehead is one zone, but it spans the whole face width), so the preview estimate is the main one;
- the size of a model mask blob inside DermaCon-IN is almost the same in all scale classes: 6.9 / 7.1 / 7.5 px.

## 2. Skin profile

On each photo the 12 most uniform 64×64 skin patches are taken. ITA is the individual typology angle: the lower, the darker.

| | L\* | a\* | b\* | ITA, ° |
|---|---|---|---|---|
| ACNE04 | 63.4 | 13.0 | 23.5 | 27.7 |
| DermaCon-IN | 50.8 | 11.1 | 19.4 | 0.7 |
| PASSION | 51.7 | 17.3 | 20.4 | 1.1 |

![Skin tone and colour](figures/skin_color.png)

ITA agrees with the Fitzpatrick skin type, the background colour is the same in all datasets,
and the facial skin segmenter finds noticeably less skin on dark skin.

![ITA by FST, background, segmenter](figures/skin_fst_bg_seg.png)

Texture at one scale (Gabor filters and Fourier spectrum, originals ≥ 1024 px):
DermaCon-IN and PASSION skin is more textured than ACNE04, the Gabor response is 2–4 times higher.

![Texture](figures/skin_texture.png)

## 3. Model quality on ACNE04 by skin tone

One camera, one annotation. recall is the share of lesions found, pix_in_box is the share of the mask inside the boxes.

| ITA, ° | photos | recall | pix_in_box |
|---|---|---|---|
| < 10 | 146 | 0.50 | 0.46 |
| 10–28 | 353 | 0.68 | 0.47 |
| 28–41 | 509 | 0.73 | 0.48 |
| > 41 | 237 | 0.70 | 0.43 |

![Quality by skin tone](figures/acne04_by_tone.png)

On dark skin the model finds 50 % of lesions, on medium skin 73 % (p ≈ 10⁻¹⁴, Mann–Whitney).
The drop is present in every severity grade. Precision barely changes: the model does not make mistakes, it misses.

The gap by tone is the same before and after scale normalisation:

![Before and after normalisation](figures/normalized.png)

## 4. All domains

DermaCon-IN has no lesion annotation: model confidence and mask area, median over patients.

| FST | confidence | mask area | patients | photos with no detections |
|---|---|---|---|---|
| 3 | 0.88 | 0.34 % | 55 | 0 % |
| 4 | 0.82 | 0.16 % | 81 | 7 % |
| 5 | 0.77 | 0.03 % | 9 | 33 % |

![Model confidence by domain](figures/domains_confidence.png)

## 5. Colour or camera

400 ACNE04 photos with the same annotation: skin darkening in Lab with a step of 5 in L\*, or resolution reduction.

| | original | ΔL\* −10 | ΔL\* −20 | ΔL\* −30 | resolution ÷2 | resolution ÷4 |
|---|---|---|---|---|---|---|
| recall | 0.70 | 0.64 | 0.40 | 0.09 | 0.78 | 0.73 |

![Darkening and resolution](figures/controlled_shift.png)

Darkening brings the quality almost to zero, resolution reduction does not: the cause is skin colour.
Brightening DermaCon-IN to the ACNE04 lightness barely helps (FST 5: confidence 0.78 → 0.81).

## 6. Which tone intervals to split into

![Quality versus skin tone](figures/tone_intervals.png)

From 10° to 50° ITA the quality is flat, below 10° it falls, and the darker the faster.
If a separate adapter is made for each tone interval, then by quality a step of 10–15° ITA is needed below 10° (3–4 intervals),
by the amount of data 2 are realistic: −30…10° and darker than −30°. Above 10° the base model is enough.
The check in section 10 showed that one shared adapter for the whole range is not worse.

| photos by ITA | < −30 | −30…10 | 10…28 | 28…41 | > 41 |
|---|---|---|---|---|---|
| ACNE04 | 36 | 145 | 373 | 530 | 295 |
| DermaCon-IN | 49 | 116 | 53 | 21 | 28 |
| PASSION | 59 | 82 | 43 | 33 | 29 |

## 7. PASSION

| Country | photos | ITA, ° |
|---|---|---|
| Malawi | 105 | −11 |
| Guinea and Tanzania | 23 | 0 |
| Madagascar | 119 | 16 |

![PASSION by country](figures/passion_countries.png)

There is no acne in PASSION, so everything the model marks is a false positive.
The model marks something in 75–90 % of patients: it takes papules of eczema and rash for acne lesions.

Comparison with DermaCon-IN (acne present) at the same scale, mask area by skin type:

| FST | DermaCon-IN (acne) | PASSION (no acne) |
|---|---|---|
| 3 | 0.34 % | 0.10 % |
| 4 | 0.16 % | 0.05 % |
| 5 | 0.03 % | 0.08 % |

![Acne versus other skin diseases](figures/passion_vs_dermacon.png)

On FST 3–4 the mask on acne is 3 times larger than on other skin diseases, on FST 5 it is smaller:
on dark skin the model does not tell acne from other lesions.

## 8. Computing singular components of weight matrices

Low-rank adaptation with an SVD-based initialisation needs the top (PiSSA) or bottom (SoMA)
singular components of a layer weight matrix. They are computed by our own methods, without a library SVD (`src/svd/svd.py`):

- top components — block power method;
- bottom components — inverse iteration: one Cholesky factorisation of the Gram matrix, two triangular systems per step;
- orthogonalisation — modified Gram–Schmidt in two passes;
- individual components are extracted from the found subspace by the Rayleigh–Ritz method, the small problem is solved by Jacobi rotations.

The study on the weights of four model layers is in [svd.ipynb](notebooks/svd.ipynb).

The singular values of the layers lie close together, from 0.54 to 1.9, the matrices are well conditioned:

| Layer | size | σ_max | σ_min | σ_max / σ_min |
|---|---|---|---|---|
| encoder.layer2.0.conv1 | 128×576 | 1.45 | 0.54 | 2.7 |
| encoder.layer3.0.conv2 | 256×2304 | 1.87 | 0.96 | 2.0 |
| encoder.layer4.1.conv1 | 512×4608 | 1.90 | 0.96 | 2.0 |
| decoder.blocks.0.conv1.0 | 256×6912 | 1.81 | 1.16 | 1.6 |

![Edges of the spectrum](figures/svd_spectrum.png)

Convergence is linear. Because of the dense spectrum, without extra columns the residual after 800 iterations stays at 10⁻⁴–10⁻⁸
for most layers; with 8 extra columns both methods reach 10⁻¹³–10⁻¹⁶.

![Convergence](figures/svd_convergence.png)

Accuracy after 800 iterations: residual of singular triplets 10⁻¹³–10⁻¹⁶, orthogonality of vectors 10⁻¹⁵.

Stability: under a perturbation of the matrix the found subspace rotates in proportion to the perturbation,
with a factor of 4–14, the same for top and bottom components. Rounding the weights to float16 gives a rotation of about 10⁻³.

![Stability](figures/svd_stability.png)

The measured convergence factor per iteration agrees with the estimate (σ_k+1 / σ_r)² of the method,
where k is the block width (r = 8, rate taken from the convergence curves):

| Layer | top, no spare | top, 8 spare | bottom, no spare | bottom, 8 spare |
|---|---|---|---|---|
| encoder.layer2.0.conv1 | 0.989 / 0.989 | 0.891 / 0.886 | 0.939 / 0.947 | 0.785 / 0.803 |
| encoder.layer3.0.conv2 | 0.992 / 0.993 | 0.942 / 0.947 | 0.984 / 0.984 | 0.912 / 0.918 |
| encoder.layer4.1.conv1 | 0.996 / 0.998 | 0.973 / 0.970 | 0.989 / 0.989 | 0.942 / 0.946 |
| decoder.blocks.0.conv1.0 | 0.998 / 0.995 | 0.973 / 0.968 | 0.995 / 0.997 | 0.962 / 0.963 |

Each cell is measured / estimated. Residual after 200 iterations for different numbers of spare columns:

![Spare columns](figures/svd_oversampling.png)

The individual steps are accurate to 10⁻¹⁵–10⁻¹⁶ (Cholesky factorisation, triangular solves, Gram–Schmidt, Jacobi).
With the default settings 8 components of one layer take 0.3 s for top and 0.7–2.4 s for bottom components.

Comparison with the library `torch.linalg.svd` (`src/svd/svd_library.py`), which computes all components at once, time in seconds:

| Layer | top, own | bottom, own | library |
|---|---|---|---|
| encoder.layer2.0.conv1 | 0.30 | 0.73 | 0.0037 |
| encoder.layer3.0.conv2 | 0.32 | 1.27 | 0.024 |
| encoder.layer4.1.conv1 | 0.37 | 2.39 | 0.15 |
| decoder.blocks.0.conv1.0 | 0.32 | 1.27 | 0.071 |

The library is 2–200 times faster: it calls compiled LAPACK routines, while our Cholesky factorisation, triangular solves
and Jacobi rotations are Python loops. The singular values agree to a relative error of 1.1·10⁻⁸. The bottom subspaces agree to 10⁻⁵,
the top ones to 9·10⁻⁴ in the sine of the largest angle: singular values at the edge of the block differ by less than 0.3 %.

## 9. LoRA on a simple example (MNIST)

The LoRA layer is implemented in `src/lora/lora.py`: the layer weight is frozen, only two low-rank matrices are trained.
Three initialisations: random (one matrix random, the other zero), PiSSA (top singular components of the weight)
and SoMA (bottom ones). The components for PiSSA and SoMA are computed by our own methods from `src/svd/svd.py`.

A check on a small task (`src/lora/mnist.py`): a convolutional network is trained on regular MNIST,
the new domain is a coloured digit on a coloured noisy background. Adaptation on 1,000 images of the new domain, mean over three runs.

| Method | trainable parameters | new domain | source domain |
|---|---|---|---|
| no adaptation | 0 | 52.7 % | 98.9 % |
| full fine-tuning | 422,218 | 88.8 % | 98.0 % |
| LoRA random, rank 4 / 8 / 16 | 14,700 / 29,400 / 58,800 | 86.7 / 87.4 / 87.6 % | 98.3 / 98.2 / 98.2 % |
| LoRA PiSSA, rank 4 / 8 / 16 | same | 87.6 / 88.4 / 88.7 % | 97.6 / 97.8 / 97.8 % |
| LoRA SoMA, rank 4 / 8 / 16 | same | 86.8 / 87.4 / 87.8 % | 98.4 / 98.4 / 98.2 % |

LoRA gives almost the quality of full fine-tuning with 3–14 % of trainable parameters.
PiSSA is the most accurate on the new domain but forgets the source domain more; SoMA and random keep the source domain better.

![LoRA on MNIST](figures/mnist_lora.png)

## 10. LoRA on the acne model

There is too little annotated dark skin to train on (135 ACNE04 photos, kept for testing), so the adapter is trained without annotation:
the base model labels a light ACNE04 photo, and the model with LoRA must produce the same mask on the same photo
after a colour augmentation — darkening in Lab.

- training: 400 light ACNE04 photos (ITA ≥ 10°), scale-normalised;
- LoRA on 3×3 convolutions in encoder.layer2–4 and the decoder, 4 epochs;
- testing: 150 held-out light photos darkened with a step of 5 in L\*; 135 photos of real dark skin from ACNE04
  (ITA < 10°, not used in training); DermaCon-IN, PASSION and photo/acne.

**Initialisations and ranks.** Share of lesions found (recall):

| Adapter | original photos | ΔL\* 20 | ΔL\* 30 | real dark skin | photo/acne, confidence |
|---|---|---|---|---|---|
| no LoRA | 0.68 | 0.39 | 0.08 | 0.51 | 0.96 |
| random, rank 4 / 8 / 16 | 0.74 / 0.76 / 0.76 | 0.76 / 0.76 / 0.75 | 0.72 / 0.75 / 0.74 | 0.72 / 0.73 / 0.73 | 0.98 / 0.97 / 0.97 |
| PiSSA, rank 4 / 8 / 16 | 0.76 / 0.76 / 0.74 | 0.75 / 0.74 / 0.74 | 0.71 / 0.72 / 0.70 | 0.74 / 0.74 / 0.71 | 0.97 / 0.98 / 0.98 |
| SoMA, rank 4 / 8 / 16 | 0.75 / 0.77 / 0.76 | 0.75 / 0.75 / 0.74 | 0.72 / 0.72 / 0.71 | 0.73 / 0.72 / 0.72 | 0.98 / 0.98 / 0.98 |

![Initialisations and ranks](figures/lora_init_rank.png)

All variants flatten the darkening curve and raise recall on real dark skin from 0.51 to 0.71–0.74.
Light skin does not suffer. The difference between initialisations and ranks is within 2–3 pp, rank 4–8 is enough.

**One adapter or several by tone interval.** One shared adapter versus two (ITA 10…−30° and darker than −30°) and four:

![Tone intervals](figures/lora_intervals.png)

One shared adapter is not worse than per-interval adapters at any point (0.72–0.77 for all variants).
Caveat: darkening is a shift along a single axis, lightness.

**Real dark skin of ACNE04** (rank 8, random):

| ITA, ° | photos | no LoRA | with LoRA |
|---|---|---|---|
| < −10 | 49 | 0.40 | 0.80 |
| −10…0 | 32 | 0.52 | 0.71 |
| 0…10 | 54 | 0.60 | 0.69 |
| all | 135 | 0.51 | 0.73 |

On DermaCon-IN the mask area and confidence grow for all skin types, on FST 5 the share of photos without any detection falls from 33 % to 8 %.

**How many epochs are needed.** After 2–3 epochs the quality reaches a plateau of 0.73–0.75 and does not grow up to the 10th epoch:

![Quality by epoch](figures/lora_epochs.png)

**What is not solved.** On PASSION (no acne) false positives also grow after LoRA.
The ratio "mask on acne / mask without acne" on FST 5 rose from 0.34 to 0.67 but stayed below 1:
the adapter restored sensitivity, but the model did not learn to tell acne from other lesions.

![Acne versus other skin diseases](figures/lora_acne_vs_other.png)

An attempt to add PASSION to training as negative examples (empty mask) removes false positives
(85 % → 32–46 % of photos) but also lowers sensitivity to acne (recall on dark skin 0.73 → 0.60–0.68).
Lesion annotation on dark skin is needed.

![Negative examples](figures/lora_negatives.png)

## 11. Augmentation, full fine-tuning and training cost

**What the augmentation gives.** The same adapter (rank 8, random) trained without the augmentation.
For comparison, real dark photos are brightened before the base model with no training at all.

| | real dark skin | no darkening | ΔL\* 20 | ΔL\* 30 | PASSION, photos with a detection |
|---|---|---|---|---|---|
| no LoRA | 0.51 | 0.68 | 0.39 | 0.08 | 77 % |
| LoRA, no augmentation | 0.56 | 0.75 | 0.42 | 0.08 | 84 % |
| LoRA, darkening in Lab | 0.73 | 0.76 | 0.76 | 0.75 | 90 % |
| base model, photo brightened by 15 in L\* | 0.63 | — | — | — | — |

![Augmentation](figures/lora_augmentation.png)

Without augmentation the adapter gives almost nothing (0.51 → 0.56): the whole gain comes from darkening during training.
Brightening the photo without training gives 0.63 at most.

**LoRA versus full fine-tuning.** Same data and augmentation, all weights trained. Time and memory are measured
on 2 photos of 1024×1024 per step, Apple M4 Pro (MPS); an epoch is 400 photos.

| | trainable parameters | training step | epoch | GPU memory | saved weights | model per photo | recall, real dark skin |
|---|---|---|---|---|---|---|---|
| full fine-tuning | 24.4 M (100 %) | 0.38 s | 1.26 min | 5.4 GB | 93 MB | 53 ms | 0.73 |
| LoRA, rank 4 | 0.35 M (1.4 %) | 0.31 s | 1.04 min | 4.4 GB | 1.3 MB | 53 ms | 0.72 |
| LoRA, rank 8 | 0.69 M (2.8 %) | 0.31 s | 1.05 min | 4.2 GB | 2.7 MB | 53 ms | 0.73 |
| LoRA, rank 16 | 1.39 M (5.7 %) | 0.31 s | 1.05 min | 4.2 GB | 5.3 MB | 53 ms | 0.73 |

![Training cost](figures/lora_cost.png)

LoRA gives the quality of full fine-tuning; a training step is 17 % faster, GPU memory is about 20 % lower and the saved weights are 35 times smaller.
After training the adapter is added to the layer weight, so the model runs as long as the base one.
PiSSA and SoMA need the singular components of all adapted layers once before training: 11 s and 41 s with our own methods.
The adapter trains in about 4 minutes. Training the base model from scratch on the same computer is estimated at about 2.4 h
(33 epochs on a dataset of ACNE04 size; the real size of the base model training set is not known).

## Summary

- On dark skin the model misses lesions: recall 0.50 versus 0.73 on ACNE04.
- The cause is skin colour, not the camera, resolution or face scale.
- Brightening does not help.
- Below ITA 10° the quality falls smoothly.
- On dark skin (FST 5) the model does not tell acne from other skin diseases.
- The top and bottom singular components of the weights are computed by our own methods with double-precision-level accuracy; the weight matrices are well conditioned, the spectrum is flat.
- LoRA on MNIST: 53 % → 87–89 % on the new domain with 3–14 % of trainable parameters.
- LoRA on the acne model: recall on real dark skin 0.51 → 0.73, light skin does not suffer; rank 4–8 and 4 epochs are enough.
- The initialisation (random, PiSSA, SoMA) has little effect; one shared adapter is not worse than two or four by tone interval.
- The gain comes from the colour augmentation: without darkening during training the adapter raises recall only to 0.56; brightening the photo without training gives 0.63 at most.
- LoRA gives the quality of full fine-tuning with 2.8 % of trainable parameters: a training step is 17 % faster, the saved weights are 35 times smaller, the model run time does not change.
- Not solved: on dark skin the model confuses acne with other lesions, lesion annotation on dark skin is needed.

## References

**Methods:** [U-Net](https://arxiv.org/abs/1505.04597) · [LoRA](https://arxiv.org/abs/2106.09685) · [PiSSA](https://arxiv.org/abs/2404.02948) · [SoMA](https://arxiv.org/abs/2412.04077)

**Data:**
- ACNE04: Wu X. et al. Joint Acne Image Grading and Counting via Label Distribution Learning. ICCV 2019.
- DermaCon-IN: Madarkar S. S. et al. A Multiconcept-Annotated Dermatological Image Dataset of Indian Skin Disorders for Clinical AI Research. NeurIPS 2025.
- [PASSION](https://arxiv.org/abs/2411.04584): Gottfrois P., Gröger F. et al. PASSION for Dermatology: Bridging the Diversity Gap with Pigmented Skin Images from Sub-Saharan Africa. 2024.

## License

The code is released under the [MIT License](LICENSE). The datasets (ACNE04, DermaCon-IN, PASSION) and the base model
are not part of this repository and are subject to their own terms.
