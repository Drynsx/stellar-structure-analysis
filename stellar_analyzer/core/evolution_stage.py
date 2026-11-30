"""Evolutionary-stage labels from MESA profile header quantities.

The label is derived from central composition and the nuclear-to-surface
luminosity ratio, which MESA writes in every profile header:

``center_h1``, ``center_he4``, ``power_nuc_burn``, ``power_he_burn``,
``photosphere_l`` (both powers and the luminosity in Lsun) and ``center_eta``
(central electron degeneracy parameter).

Rules, applied in order:

1. ``center_h1 > X_DEPLETED``

   * ``pre-main-sequence`` while core hydrogen is still at its initial value
     (within ``ZAMS_H_DROP``) and nuclear burning supplies less than
     ``ZAMS_LNUC_FRACTION`` of the surface luminosity (the star still shines by
     contraction). This is the usual ZAMS criterion pair.
   * ``main-sequence`` otherwise.

2. ``center_h1 <= X_DEPLETED`` and ``center_he4 > Y_DEPLETED``

   * ``core-helium-burning`` when helium burning supplies more than
     ``HE_BURN_FRACTION`` of the nuclear power.
   * ``post-main-sequence`` otherwise (hydrogen-shell burning: subgiant / red
     giant branch, before core helium ignition).

3. Core hydrogen and helium both exhausted

   * ``remnant-cooling`` when nuclear burning supplies less than
     ``REMNANT_LNUC_FRACTION`` of the luminosity and the core is degenerate
     (``center_eta > REMNANT_ETA``): a white-dwarf-like remnant.
   * ``post-core-helium-burning`` otherwise (AGB / shell-burning phases).

The thresholds are conventional order-of-magnitude choices, not values taken
from the thesis; they are module constants so the thesis can state them.
"""

from __future__ import annotations

from typing import Mapping

X_DEPLETED = 1e-4
Y_DEPLETED = 1e-4
ZAMS_H_DROP = 1e-3
ZAMS_LNUC_FRACTION = 0.9
HE_BURN_FRACTION = 0.1
REMNANT_LNUC_FRACTION = 0.1
REMNANT_ETA = 5.0

STAGES = (
    "pre-main-sequence",
    "main-sequence",
    "post-main-sequence",
    "core-helium-burning",
    "post-core-helium-burning",
    "remnant-cooling",
)


def classify_evolution_stage(metadata: Mapping[str, float], initial_center_h1: float | None = None) -> str:
    """Return one of :data:`STAGES` for a MESA profile header.

    ``initial_center_h1`` is the track's starting central hydrogen fraction
    (the first profile's ``center_h1``). Without it, the pre-main-sequence test
    falls back to the luminosity criterion alone.
    """

    x_c = float(metadata["center_h1"])
    y_c = float(metadata["center_he4"])
    luminosity = max(float(metadata.get("photosphere_l", 0.0)), 1e-30)
    l_nuc = max(float(metadata.get("power_nuc_burn", 0.0)), 0.0)
    l_he = max(float(metadata.get("power_he_burn", 0.0)), 0.0)
    nuc_fraction = l_nuc / luminosity

    if x_c > X_DEPLETED:
        unburned = initial_center_h1 is None or x_c > float(initial_center_h1) - ZAMS_H_DROP
        if unburned and nuc_fraction < ZAMS_LNUC_FRACTION:
            return "pre-main-sequence"
        return "main-sequence"
    if y_c > Y_DEPLETED:
        if l_nuc > 0.0 and l_he / l_nuc > HE_BURN_FRACTION:
            return "core-helium-burning"
        return "post-main-sequence"
    if nuc_fraction < REMNANT_LNUC_FRACTION and float(metadata.get("center_eta", 0.0)) > REMNANT_ETA:
        return "remnant-cooling"
    return "post-core-helium-burning"
