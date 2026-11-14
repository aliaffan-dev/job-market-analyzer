"""Visual system: colour tokens and page CSS.

Colours follow a validated, colour-blind-aware palette (categorical slots are used in a fixed
order, never cycled; one sequential blue ramp for magnitude). Chart backgrounds and fonts come
from Streamlit's theme so light and dark mode both work.
"""

from __future__ import annotations

import streamlit as st

# Categorical slots (fixed order). Light-mode steps; they also read well on dark surfaces.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
PRIMARY = SERIES[0]
SECONDARY = SERIES[1]
MUTED = "#898781"
# Sequential blue ramp (light -> dark) for heatmaps / choropleths.
SEQUENTIAL = [
    [0.0, "#cde2fb"],
    [0.25, "#86b6ef"],
    [0.5, "#3987e5"],
    [0.75, "#1c5cab"],
    [1.0, "#0d366b"],
]
# Diverging blue <-> grey <-> red (for +/- effects).
DIVERGING = [[0.0, "#e34948"], [0.5, "#d9d8d3"], [1.0, "#2a78d6"]]

_CSS = """
<style>
/* Tighter page top, readable max width */
.block-container { padding-top: 3.4rem; padding-bottom: 3rem; max-width: 1400px; }
/* KPI tiles */
div[data-testid="stMetric"] { padding: 0.75rem 1rem; }
div[data-testid="stMetricValue"] { font-size: 1.65rem; }
/* Page header */
.js-eyebrow { font-size: 0.78rem; letter-spacing: 0.08em; text-transform: uppercase;
              color: #898781; margin-bottom: -0.4rem; }
.js-note { font-size: 0.85rem; opacity: 0.8; }
/* Empty state */
.js-empty { border: 1px dashed rgba(137,135,129,0.6); border-radius: 12px; padding: 1.5rem;
            text-align: center; }
.js-empty h4 { margin: 0 0 0.35rem 0; }
@media (max-width: 640px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; }
  div[data-testid="stMetricValue"] { font-size: 1.3rem; }
}
</style>
"""


def inject_css() -> None:
    """Inject global CSS once per page run."""
    st.markdown(_CSS, unsafe_allow_html=True)
