# NCAV_Lasso — sparse vs. dense models in explainable AI

M.S. thesis (University of Queensland, Feb–Nov 2024), supervised by
**Prof. Tim Miller**. Dense CNNs classify accurately but cannot show which
features drove a decision, which rules them out wherever a decision must be
auditable. This work embeds an interpretability layer into ResNet-50 by
combining **Non-negative Concept Activation Vectors** with **Lasso
regularisation**, then measures what that interpretability costs.

> **Attribution.** The `ICE/` framework here is **not my work** — it is
> [InvertibleCE](https://github.com/zhangrh93/InvertibleCE) by Zhang, Madumal,
> Miller, Ehinger and Rubinstein, from *[Invertible Concept-based Explanations
> for CNN Models with Non-negative Concept Activation
> Vectors](https://arxiv.org/abs/2006.15417)* (AAAI 2021), used under its
> original Apache-2.0 licence (retained in `LICENSE`). My thesis extends that
> method; the credit for it belongs to those authors.

## Method

- **ResNet-50 trained from scratch** on ILSVRC (`pretrained=False`, 150 epochs,
  SGD lr 0.01 / momentum 0.9 / weight decay 1e-4, StepLR, dropout 0.5) — so the
  concept analysis runs against a network that never saw pretrained weights
- **NCAV + Lasso interpretability layer** embedded into the trained backbone,
  with NMF over activations to obtain non-negative concept vectors
- **Systematic 18-configuration sweep** — 4–128 concepts × λ ∈ [1e-8, 1e-4] —
  over MNIST and a 13,000-image ImageNet subset

## Findings

| | |
|---|---|
| Sparse model accuracy | **52% → 77.4%** across the sweep |
| Dense baseline | **92%** |
| Concept count | clear diminishing returns past **64 concepts** |
| λ (Lasso strength) | matters **less than concept count** |

The interesting result is the shape of that curve, not the peak. Reporting the
dense baseline honestly — 92% against a best sparse 77.4% — is what makes the
trade-off legible: it says where an interpretable model is and isn't the right
choice. Mapping that curve is the same measurement problem as deciding how far
a network can be pruned or quantised before it stops being deployable.

## Layout

| Path | Origin |
|---|---|
| `ICE/` | Upstream — Zhang et al., InvertibleCE |
| `LICENSE` | Upstream Apache-2.0 |
| `torch.ipynb` | Mine — training, concept extraction, evaluation |
| `resnet50_from_scratch.pth` | Mine — trained checkpoint |
| `filtered_predictions.csv` | Mine — classifier output |
| `ILSVRC/` | ImageNet CLS-LOC data and synset mapping |

## Running it

Upstream's instructions apply: `pip install -r requirements.txt`. graphviz must
be installed separately (not available via pip or conda) for visualisation.

## Citing the method

```bibtex
@inproceedings{zhang2021invertible,
  title     = {Invertible Concept-based Explanations for CNN Models with
               Non-negative Concept Activation Vectors},
  author    = {Zhang, Ruihan and Madumal, Prashan and Miller, Tim and
               Ehinger, Krista A. and Rubinstein, Benjamin I. P.},
  booktitle = {AAAI},
  year      = {2021}
}
```
