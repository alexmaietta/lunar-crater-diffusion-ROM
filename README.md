[![pipeline](https://img.shields.io/github/actions/workflow/status/alexmaietta/lunar-crater-diffusion-ROM/ci.yml?branch=main&label=pipeline)](https://github.com/alexmaietta/lunar-crater-diffusion-ROM/actions/workflows/ci.yml)
[![project page](https://img.shields.io/badge/project-page-blue)](https://alexmaietta.github.io/lunar-crater-diffusion-ROM/)
[![paper](https://img.shields.io/badge/paper-PDF-B31B1B)](paper/paper.pdf)
[![slides](https://img.shields.io/badge/slides-PDF-orange)](slides/slides.pdf)
[![license](https://img.shields.io/badge/license-BSD_3--Clause-purple)](LICENSE)

# A Reduced-Order Lunar Crater Diffusion Model

In this work, we build a reduced-order model of slope-dependent crater degradation. We nondimensionalize the model so that crater diameter and age enter only through a dimensionless time, leaving the regional slope as the only parameter. We then reduce a finite-volume full-order model with POD-Galerkin and POD-DEIM, test both at interpolated and extrapolated slopes, and use POD-DEIM to stamp 1000 degraded craters into a synthetic DEM.

![Base DEM, the same DEM with 1000 craters stamped by the FOM and by the POD-DEIM ROM, and the ROM error](paper/figures/terrain_compare.png)

## Results

| | Relative error at r = 10 | Time |
| --- | --- | --- |
| FOM | reference | 3.3 s per crater |
| POD-Galerkin | 4 × 10⁻⁴ | about 8× faster |
| POD-DEIM | 5 × 10⁻⁴ | about 66× faster |
| 1000-crater DEM with POD-DEIM | within 2 cm of the FOM | 24 s instead of 43 min |

## Install

```bash
pip install git+https://github.com/alexmaietta/lunar-crater-diffusion-ROM
```

## Usage

The package ships a pretrained POD basis, so you can degrade craters without running the full-order model.

```python
from lunar_crater_rom import degrade, load_rom, terrain

relief = degrade(s0=0.05, tau=0.02)  # (128, 128) relief in units of D

rom = load_rom(r=10)  # reuse one ROM across many craters
dem, info = terrain.make_terrain(X, Y, base, catalog, rom, rom.grid, dx=dx)
```

See [examples/quickstart.py](examples/quickstart.py) for a full example.
## Reproducing the paper

```bash
uv sync --group dev
uv run python scripts/make_snapshots.py
uv run python scripts/make_basis.py
uv run python scripts/compare_roms.py
uv run python scripts/make_terrain.py --fom  # about 45 min
uv run python scripts/make_figures.py  # needs LaTeX
```

## Citation

```bibtex
@misc{maietta2026craterrom,
  author       = {Maietta, Alex},
  title        = {A Reduced-Order Lunar Crater Diffusion Model},
  year         = {2026},
  howpublished = {\url{https://github.com/alexmaietta/lunar-crater-diffusion-ROM}}
}
```

## License

The code is licensed under the [BSD 3-Clause License](LICENSE). The paper and slides are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), except for third-party images, which are credited in the slides.
