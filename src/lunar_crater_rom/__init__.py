"""Reduced-order model of slope-dependent lunar crater degradation.

Quick start

    from lunar_crater_rom import degrade
    relief = degrade(s0=0.05, tau=0.02)   # (128, 128) relief in units of D

The modules are

    fom         finite-volume full-order model
    pod         POD bases of snapshot matrices
    rom         POD-Galerkin and POD-DEIM ROMs
    pretrained  the shipped POD basis, load_rom and degrade
    terrain     synthetic DEMs and crater stamping
"""

from .fom import Grid, initial_condition, run_fom
from .pretrained import degrade, load_basis, load_rom
from .rom import DeimROM, GalerkinROM, relative_error

__version__ = "0.1.0"

__all__ = [
    "DeimROM",
    "GalerkinROM",
    "Grid",
    "degrade",
    "initial_condition",
    "load_basis",
    "load_rom",
    "relative_error",
    "run_fom",
]
