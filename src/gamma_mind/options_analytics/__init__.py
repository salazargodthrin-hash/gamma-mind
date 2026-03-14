"""Options analytics package.

Core analytics
--------------
  enrich_chain          – compute Black-Scholes Greeks for every contract
  compute_max_pain      – max-pain strike for a given expiration
  compute_gex           – dealer gamma exposure across strikes
  compute_walls         – call wall / put wall by open interest
  oi_skew               – call/put OI ratio and skew direction
  oi_weighted_expected_close – OI centre-of-mass expected close price

Chain normalization
-------------------
  normalize_chain       – validate, deduplicate, clean an OptionsChain

Strike concentration
--------------------
  compute_concentration               – single-expiry OI+volume heatmap
  compute_all_expirations_concentration – all expirations at once

Unified surface (recommended entry point)
-----------------------------------------
  build_surface         – run the full analytics pipeline in one call

Narrative
---------
  generate_options_narrative – Markdown summary from an OptionsAnalysisSurface
"""

from .chain_normalizer import NormalizedChain, NormalizationReport, normalize_chain
from .concentration import ConcentrationResult, compute_all_expirations_concentration, compute_concentration
from .gamma_exposure import compute_gex
from .greeks import enrich_chain
from .max_pain import compute_max_pain
from .narrative import generate_options_narrative
from .surface import OptionsAnalysisSurface, build_surface
from .walls import WallsResult, compute_walls, oi_skew, oi_weighted_expected_close

__all__ = [
    # Greeks & enrichment
    "enrich_chain",
    # Max pain
    "compute_max_pain",
    # GEX
    "compute_gex",
    # Walls
    "WallsResult",
    "compute_walls",
    "oi_skew",
    "oi_weighted_expected_close",
    # Normalizer
    "NormalizedChain",
    "NormalizationReport",
    "normalize_chain",
    # Concentration
    "ConcentrationResult",
    "compute_concentration",
    "compute_all_expirations_concentration",
    # Surface
    "OptionsAnalysisSurface",
    "build_surface",
    # Narrative
    "generate_options_narrative",
]
