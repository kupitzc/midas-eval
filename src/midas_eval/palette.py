"""Canonical Orange-Teal-Lavender visual palette for MIDAS-Eval figures.

Provides a single colorblind-friendly, high-contrast palette shared across all
MIDAS visualizations so posterior caterpillars, posterior predictive checks, and
multi-domain comparisons speak one consistent visual language:

- **Teal core** (`TEAL_DEEP`, `TEAL_MID`, `AQUA_DARK`): pooled hyperparameters,
  primary process estimates, and core model series.
- **Orange accent** (`ORANGE_WILL`, `ORANGE_GOLD`, `ORANGE_SAFFRON`): observed
  data markers (`X`), outer 99% interval whiskers, high-emphasis contrasts, and
  diagnostic alerts.
- **Lavender tertiary** (`LAV_DEEP`, `LAV_MID`, `LAV_SOFT`): third experimental
  factors, moderation layers, and secondary process dimensions.
- **Neutrals** (`INK_BLACK`, `SLATE`, `ROPE_FILL`): inner 95% intervals, zero
  reference lines, flat baselines, and equivalence-band shading.
"""

from __future__ import annotations

# Teal core (primary / pooled)
AQUA_DARK = "#249EA0"
TEAL_MID = "#008083"
TEAL_DEEP = "#005F60"

# Orange accent (observed / emphasis / alerts)
ORANGE_SAFFRON = "#FAAB36"
ORANGE_GOLD = "#F78104"
ORANGE_WILL = "#FD5901"

# Lavender tertiary (third factor / secondary process)
LAV_SOFT = "#B39DDB"
LAV_MID = "#7E57C2"
LAV_DEEP = "#5E35B1"

# Neutrals
INK_BLACK = "#1A1A1A"
SLATE = "#6E7B82"
ROPE_FILL = "#DCE3E5"

PALETTE: dict[str, str] = {
    "aqua_dark": AQUA_DARK,
    "teal_mid": TEAL_MID,
    "teal_deep": TEAL_DEEP,
    "orange_saffron": ORANGE_SAFFRON,
    "orange_gold": ORANGE_GOLD,
    "orange_will": ORANGE_WILL,
    "lav_soft": LAV_SOFT,
    "lav_mid": LAV_MID,
    "lav_deep": LAV_DEEP,
    "ink_black": INK_BLACK,
    "slate": SLATE,
    "rope_fill": ROPE_FILL,
}

BRAND_CYCLE: tuple[str, ...] = (
    TEAL_DEEP,
    ORANGE_WILL,
    LAV_MID,
    TEAL_MID,
    ORANGE_GOLD,
    LAV_DEEP,
    AQUA_DARK,
    ORANGE_SAFFRON,
    LAV_SOFT,
)

__all__ = [
    "AQUA_DARK",
    "BRAND_CYCLE",
    "INK_BLACK",
    "LAV_DEEP",
    "LAV_MID",
    "LAV_SOFT",
    "ORANGE_GOLD",
    "ORANGE_SAFFRON",
    "ORANGE_WILL",
    "PALETTE",
    "ROPE_FILL",
    "SLATE",
    "TEAL_DEEP",
    "TEAL_MID",
]
