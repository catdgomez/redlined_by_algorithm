"""
Every color used in the charts, in one place, so both versions of the app match.
They are all chosen to stand out on the black background.
"""

# ── The page ──────────────────────────────────────────────────────────────────
BACKGROUND  = "#0e1117"   # the page's black, also set in .streamlit/config.toml
PANEL_COLOR = "#262b36"   # pop-up boxes and highlighted table rows
TEXT_COLOR  = "#f2f2f2"   # labels and numbers
GRID_COLOR  = "#3d424d"   # quiet lines behind the data

# ── The data ──────────────────────────────────────────────────────────────────
GROUP_COLOR    = "#338ced"   # blue: the group being looked at
BASELINE_COLOR = "#e76624"   # orange: the comparison group

# The thin lines that show the 95% likely range. The white one shows up on both the blue
# bar and the black background. The pale orange one matches the comparison diamonds.
GROUP_RANGE_COLOR    = "#ffffff"
BASELINE_RANGE_COLOR = "#ffb88f"

# The thick line that highlights the gap between the two groups
GAP_COLOR = "#ffd84d"   # yellow

# One color for each kind of group, used when a chart mixes them.
# Orange is not used here because it always means the comparison group.
TYPE_COLORS = {
    "Ethnicity": "#338ced",   # blue
    "Race":      "#00a888",   # teal
    "Age":       "#d28e05",   # gold
    "Gender":    "#e24d8b",   # pink
}
