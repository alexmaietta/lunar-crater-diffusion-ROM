---
template: sbel-project.html
title: A Reduced-Order Lunar Crater Diffusion Model
authors:
  - name: Alex Maietta
    url: https://github.com/alexmaietta
    affiliation: 1
affiliations:
  - Department of Mechanical Engineering, University of Wisconsin–Madison
links:
  - name: Paper
    url: paper.pdf
    icon: material/file-document
  - name: Slides
    url: slides.pdf
    icon: material/presentation
  - name: Code
    url: https://github.com/alexmaietta/lunar-crater-diffusion-ROM
    icon: fontawesome/brands/github
teaser:
  image: figures/terrain_error.png
  caption: 1000 degraded craters stamped into a 1 × 1 km DEM by the full-order model and by the POD-DEIM ROM, and the ROM's elevation error.
abstract: >-
  Synthetic lunar terrain requires many degraded craters, and slope-dependent nonlinear diffusion models their
  degradation more accurately than linear diffusion, but at a higher computational cost. We nondimensionalize the
  model so that crater diameter and age enter only through a dimensionless time, leaving the regional slope as the
  only parameter. We reduce a finite-volume full-order model with 15,876 unknowns using a global POD basis built
  from five training slopes, and compare POD-Galerkin and POD-DEIM reduced-order models. The error of both ROMs
  decreases exponentially with the reduced dimension, and at $r = 10$ the POD-DEIM relative error is
  $5 \times 10^{-4}$ between the training slopes and $1.1 \times 10^{-3}$ at an extrapolated slope. POD-DEIM solves
  about 66 times faster than the full-order model, while POD-Galerkin is only about 8 times faster, since it still
  evaluates the full nonlinear term. As a full-scale demonstration, POD-DEIM stamps 1000 degraded craters into a
  $1 \times 1$ km DEM in 24 s instead of 43 min, with elevations within 2 cm of the full-order result.
bibtex: |
  @misc{maietta2026craterrom,
    author       = {Maietta, Alex},
    title        = {A Reduced-Order Lunar Crater Diffusion Model},
    year         = {2026},
    howpublished = {\url{https://github.com/alexmaietta/lunar-crater-diffusion-ROM}}
  }
---

## Method

Steep crater walls degrade faster than linear diffusion predicts ([O'Brien and Byrne, 2022](https://doi.org/10.3847/PSJ/ac9130)), so the flux grows with the local slope,

$$
\frac{\partial h}{\partial t} = -\nabla\cdot\mathbf q, \qquad
\mathbf q = -\kappa_0\, g\big(|\nabla h|\big)\, \nabla h, \qquad
g(S) = \frac{1}{1 - \big(S / \tan S_c\big)^{n}}.
$$

Scaling by the crater diameter $D$ collapses size and age into one dimensionless time, $\tau = \kappa_0 t / D^2$, and splitting the elevation into a regional plane and the crater relief, $h = s_0 x + u$, leaves the regional slope $s_0$ as the only parameter. One global POD basis therefore covers every crater.

The full-order model is a finite-volume discretization on a $128 \times 128$ grid. POD-Galerkin projects it onto the POD basis but still evaluates the full nonlinear term. POD-DEIM evaluates it at only $m = 2r$ nodes, and since each node depends only on its $3 \times 3$ neighbors, its cost no longer depends on the grid size.

## Results

<div class="sbel-project__row" markdown>

<figure markdown>
![Relative error against the reduced dimension r](figures/rom_error.png)
<figcaption>Relative error against the reduced dimension. Dashed lines are the extrapolated slope.</figcaption>
</figure>

<figure markdown>
![Wall time of the ROM solves against r](figures/rom_time.png)
<figcaption>Wall time of each ROM solve against the full-order solve.</figcaption>
</figure>

</div>

<figure markdown>
![FOM and POD-DEIM relief and their difference](figures/rom_fields.png)
<figcaption>Full-order and POD-DEIM relief at the extrapolated slope $s_0 = 0.12$ with $r = 10$. Their difference is about 0.1% of the crater depth.</figcaption>
</figure>

## Code

The package ships a pretrained POD basis, so you can degrade craters without running the full-order model.

```bash
pip install git+https://github.com/alexmaietta/lunar-crater-diffusion-ROM
```

```python
from lunar_crater_rom import degrade

relief = degrade(s0=0.05, tau=0.02)  # (128, 128) relief in units of D
```

The [repository](https://github.com/alexmaietta/lunar-crater-diffusion-ROM) covers stamping craters into your own DEM and reproducing every result in the paper.
