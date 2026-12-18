"""
Redlined by Algorithm: Interactive Fair Lending Analysis
Home Mortgage Disclosure Act (HMDA) Mortgage Data from Atlanta, Georgia

Charts 1 and 2 look up results that build_presets.py already worked out.
Charts 3 and 4 are counted live from the data with SQL.
Run it from the project folder:  streamlit run app/redlined_by_algorithm.py
"""
import textwrap

import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from colors import (BACKGROUND, PANEL_COLOR, TEXT_COLOR, GRID_COLOR, GROUP_COLOR, BASELINE_COLOR,
                    GROUP_RANGE_COLOR, BASELINE_RANGE_COLOR, GAP_COLOR)
from data_decisions import show_data_decisions
from page_layout import make_chart_areas
from presets import (DATA_FILE, RESULTS_FILE, LENDER_FILE, TARGET,
                     LOAN_PRESETS, CONTROL_PRESETS, GROUP_PRESETS)

st.set_page_config(page_title="Redlined by Algorithm", layout="wide")

# The names behind the AUS codes (AUS = automated underwriting system)
AUS_NAMES = {
    1: "Desktop Underwriter (DU / DO)",
    2: "Loan Prospector / Loan Product Advisor (LP / LPA)",
    3: "Technology Open to Approved Lenders (TOTAL)",
    4: "Guaranteed Underwriting System (GUS)",
    5: "Other",
    7: "Internal Proprietary System",
}


# ── SQL helpers ───────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def run_sql(query, values=None):
    """Run a SQL query and return a table. Repeated questions are remembered."""
    # A new connection each time keeps visitors from getting in each other's way
    with duckdb.connect() as con:
        return con.execute(query, values or []).df()


def rates_by(label_sql, source_sql, group_rule, baseline_rule, minimum):
    """Count applications and actual approval rates for a group and its comparison group."""
    return run_sql(f"""
        select {label_sql} as label,
               count(*) filter ({group_rule})                as group_n,
               avg({TARGET}::int) filter ({group_rule})      as group_rate,
               count(*) filter ({baseline_rule})             as base_n,
               avg({TARGET}::int) filter ({baseline_rule})   as base_rate
        from {source_sql}
        group by 1
        -- Both groups need enough applications, or the gap between them means very little
        having group_n >= {int(minimum)} and base_n >= {int(minimum)}
        -- Biggest gap first
        order by base_rate - group_rate desc
    """)


def rates_for_every_group(label_sql, source_sql, minimum):
    """
    For each lender or system, count approval rates for every group in every category,
    and return one row per pair: a group and its comparison group.
    """
    # Build one long query so the data is only read once
    counts, pairs = [], []
    for s, (category, group_set) in enumerate(GROUP_PRESETS.items()):
        rules = [group_set["baseline"]] + list(group_set["groups"].items())
        for g, (name, rule) in enumerate(rules):
            counts.append(f"count(*) filter (where {rule}) as n_{s}_{g}, "
                          f"avg({TARGET}::int) filter (where {rule}) as rate_{s}_{g}")
            if g > 0:       # number 0 is always the comparison group
                # "65-74" alone is unclear next to race and gender, so write "Age 65-74"
                prefix = "Age " if category == "Age" else ""
                pairs.append((s, g, prefix + name, prefix + rules[0][0]))
    wide = run_sql(f"select {label_sql} as label, {', '.join(counts)} from {source_sql} group by 1")

    # Turn the wide table into one row per pair of groups
    rows = pd.concat([pd.DataFrame({
        "label": wide["label"],
        "group_name": name, "group_n": wide[f"n_{s}_{g}"], "group_rate": wide[f"rate_{s}_{g}"],
        "base_name": base,  "base_n":  wide[f"n_{s}_0"],   "base_rate":  wide[f"rate_{s}_0"],
    }) for s, g, name, base in pairs], ignore_index=True)
    # Both groups need enough applications, or the gap between them means very little
    return rows[(rows["group_n"] >= minimum) & (rows["base_n"] >= minimum)].reset_index(drop=True)


# ── Chart style ───────────────────────────────────────────────────────────────
def style_chart(fig):
    """Give every chart the same bright, readable labels on the black background."""
    fig.update_layout(
        font=dict(color=TEXT_COLOR, size=14),
        paper_bgcolor=BACKGROUND, plot_bgcolor=BACKGROUND,
        legend_font=dict(color=TEXT_COLOR, size=14),
        hoverlabel=dict(bgcolor=PANEL_COLOR, bordercolor=TEXT_COLOR, font=dict(color=TEXT_COLOR, size=14)),
    )
    # Bright labels, with grid lines that can be seen but stay behind the data
    fig.update_xaxes(tickfont=dict(color=TEXT_COLOR, size=14), title_font=dict(color=TEXT_COLOR, size=15),
                     showgrid=True, gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    fig.update_yaxes(tickfont=dict(color=TEXT_COLOR, size=14), showgrid=False, automargin=True)
    return fig


# ── Title ─────────────────────────────────────────────────────────────────────
st.title("Redlined by Algorithm")
st.subheader("Do mortgage approval rates in Atlanta differ by race, ethnicity, age, or gender?")
st.markdown("**This tool shows patterns, not causes.** Public data has no credit scores, so a gap here "
            "can't prove or rule out discrimination.")

# ── Background for new visitors ───────────────────────────────────────────────
with st.expander("Why are we here?"):
    st.markdown("""
    This tool looks at real mortgage application data from Atlanta, GA from 2020-2024 to explore a simple question:

    **After accounting for factors like income and debt, do approval rates still differ by race, ethnicity, age, or gender?**

    Use the menus to choose who to compare, which loans to include, and what to hold constant.
    """)

with st.expander("How does this work?"):
    st.markdown("""
    **Charts 1 and 2** use a statistical model called logistic regression. It looks at many applications and finds 
    which characteristics go along with being approved or denied. It can hold certain factors constant, which means 
    comparing people who look similar on those factors, and then show whether approval still differs by group. 
    If it does, those factors don't fully explain the difference. The model can't tell us why it exists.

    **Charts 3 and 4** use no model. They show the actual share of applications approved at each lender and 
    with each automated underwriting system.
    """)

with st.expander("What this can and can't tell you"):
    st.markdown("""
    **This tool shows patterns, not causes.** It can show that approval rates differ between groups. 
    It can't show that race, ethnicity, age, or gender caused a decision, and it can't prove or rule out discrimination.

    - **Important information is missing.** Public HMDA data has no credit scores, and it does not include 
      everything a lender sees, such as savings or job history. Any of these could explain part of a gap.
    - **Holding factors constant has limits.** Factors like loan type, debt, and neighborhood may themselves 
      reflect unequal access. Including them can hide part of a gap, and leaving them out can overstate it. 
      Try it both ways.
    - **Odds are not the same as chances.** "45% lower odds" does not mean "45% less likely to be approved." 
      Chart 2 shows the difference as probabilities.
    - **"Statistically significant" does not mean large or important.** With this many applications, 
      even small differences can pass that test.
    - **Only completed decisions are counted.** The data here covers loans that were made and applications 
      that were denied, not ones that were withdrawn or left incomplete.
    - **Underwriting systems don't make the final decision.** Chart 4 groups applications by the system used, 
      and an application run through several systems is counted once for each.
    """)

# ── The three choices ─────────────────────────────────────────────────────────
pick1, pick2, pick3 = st.columns(3)
with pick1:
    set_name = st.selectbox("Who do you want to compare?", list(GROUP_PRESETS))
with pick2:
    loan_name = st.selectbox("Which loans?", list(LOAN_PRESETS))
with pick3:
    # Start on the option that holds the most constant
    control_name = st.selectbox("What should be held constant?", list(CONTROL_PRESETS),
                                index=len(CONTROL_PRESETS) - 1)

base_name, base_rule = GROUP_PRESETS[set_name]["baseline"]
if set_name == "Age" and "applicant_age" in CONTROL_PRESETS[control_name]["categories"]:
    st.markdown("Age is not held constant here because ages are what is being compared.")

# ── Look up the saved results ─────────────────────────────────────────────────
results = run_sql(f"""
    select * from '{RESULTS_FILE}'
    where group_set = ? and loans = ? and held_constant = ?
""", [set_name, loan_name, control_name])

baseline = results[results["is_baseline"]].iloc[0]
groups   = results[~results["is_baseline"]]
measured = groups[groups["odds_ratio"].notna()]
too_few  = groups[groups["odds_ratio"].isna()]

# Race, ethnicity, age, and gender all describe the main applicant, even on joint applications
st.markdown("Groups are based on the main applicant. On joint applications, the co-applicant may belong to a different group.")
st.markdown(f"Based on **{int(baseline['model_applications']):,}** applications with complete information. "
            f"Each group is compared to **{base_name}**.")
if len(too_few):
    st.info("Too few applications to measure: " + ", ".join(too_few["group_name"]))
if measured.empty:
    st.warning("None of these groups has enough applications for this kind of loan. Try another loan choice.")
    st.stop()

# ── Choices for the lender and underwriting system charts ─────────────────────
st.markdown("**For Charts 3 and 4:**")
choice1, choice2, choice3 = st.columns(3)
with choice1:
    # The first choice looks across every race, ethnicity, age, and gender group
    EVERY_GROUP = "Every group: show the biggest gaps"
    focus = st.selectbox("Which group?", [EVERY_GROUP] + list(measured["group_name"]))
with choice2:
    # Starts at 100 so a gap is not based on only a few dozen applications
    minimum = st.slider("Minimum applications from each group", 10, 500, 100, step=10)
with choice3:
    how_many = st.slider("Number of lenders to show", 5, 30, 10, step=5)

# ── Where everything goes ─────────────────────────────────────────────────────
# Each chart has its own tab unless the side-by-side switch is on
chart1_area, chart2_area, chart3_area, chart4_area, data_area = make_chart_areas()

with data_area:
    show_data_decisions()


# ── Charts 1 and 2: saved model results ───────────────────────────────────────
height = 170 + 42 * (len(measured) + 1)

with chart1_area:
    st.markdown("#### Chart 1 - Approval odds")
    st.markdown(f"1.0 means the same odds as {base_name}. Below 1.0 is lower odds. Lines show the 95% likely range. "
               "Hollow dots are not statistically significant.")
    significant = measured["p_value"] < 0.05
    fig1 = go.Figure(go.Scatter(
        x=measured["odds_ratio"], y=measured["group_name"], mode="markers+text",
        # Write the number above each dot
        text=[f"{odds:.2f}" for odds in measured["odds_ratio"]], textposition="top center",
        textfont=dict(color=TEXT_COLOR, size=14),
        # Filled dot = statistically significant, hollow dot = not
        marker=dict(size=10, color=GROUP_COLOR, line=dict(width=3, color=GROUP_COLOR),
                    symbol=["circle" if s else "circle-open" for s in significant]),
        error_x=dict(type="data", symmetric=False, thickness=3, width=6, color=GROUP_COLOR,
                     array=measured["odds_high"] - measured["odds_ratio"],
                     arrayminus=measured["odds_ratio"] - measured["odds_low"]),
        customdata=measured[["odds_low", "odds_high", "applications"]],
        hovertemplate="<b>%{y}</b><br>Odds ratio: %{x:.2f}<br>95% range: %{customdata[0]:.2f} to "
                      "%{customdata[1]:.2f}<br>Applications: %{customdata[2]:,}<extra></extra>",
    ))
    # Dashed line marks "no difference". It is orange because it stands for the comparison group.
    fig1.add_vline(x=1, line_dash="dash", line_width=2.5, line_color=BASELINE_COLOR,
                   annotation_text=f"Same as {base_name}", annotation_position="top",
                   annotation_font=dict(color=TEXT_COLOR, size=14))
    fig1.update_xaxes(title=f"Odds compared to {base_name}", rangemode="tozero")
    fig1.update_yaxes(autorange="reversed")
    fig1.update_layout(height=height + 60, margin=dict(l=0, r=70, t=40, b=0), showlegend=False)
    st.plotly_chart(style_chart(fig1), width="stretch")

with chart2_area:
    st.markdown("#### Chart 2 - Estimated approval probability")
    st.markdown("For a typical applicant: middle values for amounts and the most common category for everything else. "
               "Orange is the comparison group.")
    # The comparison group goes first, followed by the measured groups
    both = pd.concat([baseline.to_frame().T, measured])
    fig2 = go.Figure(go.Bar(
        x=both["probability"].astype(float), y=both["group_name"], orientation="h",
        marker_color=[BASELINE_COLOR] + [GROUP_COLOR] * len(measured),
        text=[f"{p:.1%}" for p in both["probability"]], textposition="outside", cliponaxis=False,
        textfont=dict(color=TEXT_COLOR, size=14),
        customdata=both[["prob_low", "prob_high", "actual_rate"]].astype(float),
        hovertemplate="<b>%{y}</b><br>Estimated: %{x:.1%}<br>95% range: %{customdata[0]:.1%} to "
                      "%{customdata[1]:.1%}<br>Actual rate, nothing held constant: %{customdata[2]:.1%}<extra></extra>",
    ))
    fig2.update_xaxes(title="Estimated probability of approval", tickformat=".0%", range=[0, 1.12],
                      tickvals=[0, .25, .5, .75, 1])
    fig2.update_yaxes(autorange="reversed")
    fig2.update_layout(height=height, margin=dict(l=0, r=20, t=10, b=0), bargap=0.45, showlegend=False)
    st.plotly_chart(style_chart(fig2), width="stretch")

    # The same numbers as a table, for anyone who prefers or needs one
    with st.expander("See these results as a table"):
        table = measured[["group_name", "applications", "actual_rate", "odds_ratio",
                          "odds_low", "odds_high", "probability", "p_value"]]
        table.columns = ["Group", "Applications", "Actual approval rate", "Odds ratio",
                         "Lowest likely", "Highest likely", "Estimated probability", "p-value"]
        st.dataframe(table.style.format({
            "Applications": "{:,}", "Actual approval rate": "{:.1%}", "Odds ratio": "{:.2f}",
            "Lowest likely": "{:.2f}", "Highest likely": "{:.2f}",
            "Estimated probability": "{:.1%}", "p-value": "{:.4f}",
        }), hide_index=True, width="stretch")

# ── Charts 3 and 4: actual approval rates, counted live ───────────────────────
RAW_NOTE = ("These are actual approval rates with nothing held constant. Differences in finances and loans are "
            "still mixed in, so a gap does not show that a lender or system treats a group unfairly. "
            "The thin lines show the 95% likely range. A wide range means there were few applications. "
            "The minimum number of applications applies to both groups.")

# SQL tests for who is in the chosen group and the comparison group
show_every_group = focus == EVERY_GROUP
if not show_every_group:
    focus_rule = "where " + GROUP_PRESETS[set_name]["groups"][focus]
    comp_rule  = "where " + base_rule
loans_sql  = f"(select * from '{DATA_FILE}' where {LOAN_PRESETS[loan_name]})"


def likely_range(rate, count):
    """
    The 95% likely range around an approval rate (the Wilson method).
    Small groups get a wide range, because a few applications can swing their rate a lot.
    """
    count  = count.where(count > 0)      # blank when there are no applications
    z      = 1.96                        # the standard number for a 95% range
    center = (rate + z**2 / (2 * count)) / (1 + z**2 / count)
    spread = z / (1 + z**2 / count) * ((rate * (1 - rate) + z**2 / (4 * count)) / count) ** 0.5
    return center - spread, center + spread


def add_ranges(data):
    """Add the 95% likely ranges for both rates and for the gap between them."""
    data = data.copy()
    data["group_low"], data["group_high"] = likely_range(data["group_rate"], data["group_n"])
    data["base_low"],  data["base_high"]  = likely_range(data["base_rate"],  data["base_n"])

    # The gap's own range combines the uncertainty in both rates (the Newcombe method)
    data["gap"] = data["base_rate"] - data["group_rate"]
    data["gap_low"]  = data["gap"] - ((data["base_rate"] - data["base_low"])**2 + (data["group_high"] - data["group_rate"])**2) ** 0.5
    data["gap_high"] = data["gap"] + ((data["base_high"] - data["base_rate"])**2 + (data["group_rate"] - data["group_low"])**2) ** 0.5
    return data


def biggest_gaps(rows):
    """Keep the single biggest gap for each lender or system, whichever groups it is between."""
    # A gap counts in either direction, so put the lower-approved group first in every row.
    # For example, men can be the lower group at one lender and women at another.
    flip = rows["group_rate"] > rows["base_rate"]
    for part in ["name", "n", "rate"]:
        low, high = rows[f"group_{part}"].copy(), rows[f"base_{part}"].copy()
        rows[f"group_{part}"] = np.where(flip, high, low)
        rows[f"base_{part}"]  = np.where(flip, low, high)
    rows = add_ranges(rows)
    # Looking at this many pairs turns up big gaps by chance, so leave out the uncertain ones
    rows = rows[rows["gap_low"] > 0]
    return rows.sort_values("gap", ascending=False).drop_duplicates("label")


def label_rows(data, names):
    """Write each row's name, and in the every-group view, which two groups are compared."""
    def wrap(text):
        # Break long text onto more lines so it doesn't squeeze the chart
        return "<br>".join(textwrap.wrap(text, 42))
    data["label"] = [f"<b>{wrap(str(name))}</b>" for name in names]
    if show_every_group:
        data["label"] += ["<br>" + wrap(f"{low} vs. {high}") for low, high in zip(data["group_name"], data["base_name"])]
    return data


def rate_chart(data, low_name, high_name):
    """Bars for one group, orange diamonds for the other, and a yellow line for the gap."""
    data = add_ranges(data)
    # If the range includes zero, there may be no real gap, so the label says so
    data["gap_label"] = [f"<b>{gap * 100:.0f}-point gap</b>" + (" (uncertain)" if low <= 0 <= high else "")
                         for gap, low, high in zip(data["gap"], data["gap_low"], data["gap_high"])]
    fig = go.Figure()
    fig.add_bar(
        x=data["group_rate"], y=data["label"], orientation="h", name=low_name, marker_color=GROUP_COLOR,
        # Write the rate at the start of the bar, where the diamonds rarely cover it
        text=[f"{rate:.0%}" for rate in data["group_rate"]], textposition="inside", insidetextanchor="start",
        textfont=dict(color="black", size=15), constraintext="none",
        # White range lines show up on both the blue bar and the black background
        error_x=dict(type="data", symmetric=False, thickness=2, width=5, color=GROUP_RANGE_COLOR,
                     array=data["group_high"] - data["group_rate"],
                     arrayminus=data["group_rate"] - data["group_low"]),
        customdata=data[["group_n", "group_low", "group_high", "group_name"]],
        hovertemplate="%{y}<br>%{customdata[3]}: %{x:.1%}<br>95% range: %{customdata[1]:.1%} to %{customdata[2]:.1%}<br>"
                      "Applications: %{customdata[0]:,}<extra></extra>",
    )
    # A yellow line from the end of the bar to the diamond highlights the gap
    gap_x, gap_y = [], []
    for row in data.itertuples():
        gap_x += [row.group_rate, row.base_rate, None]      # None breaks the line between rows
        gap_y += [row.label, row.label, None]
    fig.add_scatter(x=gap_x, y=gap_y, mode="lines", name="Gap", line=dict(color=GAP_COLOR, width=7),
                    opacity=0.75, hoverinfo="skip")
    # The size of the gap, written to the right of everything else in the row
    fig.add_scatter(
        x=data[["base_high", "group_high"]].max(axis=1) + 0.01, y=data["label"], mode="text",
        text=data["gap_label"], textposition="middle right", textfont=dict(color=GAP_COLOR, size=14),
        showlegend=False, cliponaxis=False, hoverinfo="skip",
    )
    fig.add_scatter(
        x=data["base_rate"], y=data["label"], mode="markers", name=high_name,
        # The thin black edge separates a diamond from the bar behind it
        marker=dict(symbol="diamond", size=11, color=BASELINE_COLOR, line=dict(width=2, color=BACKGROUND)),
        error_x=dict(type="data", symmetric=False, thickness=2, width=5, color=BASELINE_RANGE_COLOR,
                     array=data["base_high"] - data["base_rate"],
                     arrayminus=data["base_rate"] - data["base_low"]),
        customdata=data[["base_n", "base_low", "base_high", "gap", "gap_low", "gap_high", "base_name"]],
        hovertemplate="%{y}<br>%{customdata[6]}: %{x:.1%}<br>95% range: %{customdata[1]:.1%} to %{customdata[2]:.1%}<br>"
                      "Applications: %{customdata[0]:,}<br>"
                      "Gap: %{customdata[3]:.1%} (95% range: %{customdata[4]:.1%} to %{customdata[5]:.1%})<extra></extra>",
    )
    fig.update_xaxes(title="Actual approval rate", tickformat=".0%", range=[0, 1.25],
                     tickvals=[0, .2, .4, .6, .8, 1])
    fig.update_yaxes(autorange="reversed", type="category")
    fig.update_layout(height=150 + (72 if show_every_group else 46) * len(data), bargap=0.4, margin=dict(l=0, r=20, t=45, b=0),
                      legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0))
    return style_chart(fig)


# Legend names, and the explanation that goes with each view
if show_every_group:
    LOW_NAME, HIGH_NAME = "Group approved less often", "Group approved more often"
    EVERY_NOTE = ("Looks across every race, ethnicity, age, and gender group and shows the single biggest gap for each "
                  "{thing}, biggest first. Each row names the two groups. Gaps that could easily be chance are left out, but with this "
                  "many comparisons a few may still be. The \"Who do you want to compare?\" menu does not change this view.")
else:
    LOW_NAME, HIGH_NAME = focus, base_name


def get_rates(label_sql, source_sql):
    """Get the rows for a chart, for every group or just the chosen one, biggest gap first."""
    if show_every_group:
        return biggest_gaps(rates_for_every_group(label_sql, source_sql, minimum))
    rows = rates_by(label_sql, source_sql, focus_rule, comp_rule, minimum)
    return rows.assign(group_name=focus, base_name=base_name)


with chart3_area:
    st.markdown("#### Chart 3 - Lenders with the biggest gaps")
    if show_every_group:
        st.markdown(EVERY_NOTE.format(thing="lender"))
    else:
        st.markdown(f"Lenders where **{focus}** applicants were approved less often than **{base_name}** applicants, "
                    "with the biggest gap first.")
    st.markdown(RAW_NOTE)
    lenders = get_rates("lei", loans_sql)
    # Keep only lenders where there is a gap, then take the top of the list
    lenders = lenders[lenders["base_rate"] > lenders["group_rate"]].head(how_many).copy()
    if lenders.empty:
        st.info("No lender has a gap with that many applications from both groups. Try a lower minimum.")
    else:
        # Swap each ID code for the lender's name. If a name is missing, keep the code.
        names = run_sql(f"select lei, name from '{LENDER_FILE}'").set_index("lei")["name"]
        lenders = label_rows(lenders, lenders["label"].map(names).fillna(lenders["label"]))
        st.plotly_chart(rate_chart(lenders, LOW_NAME, HIGH_NAME), width="stretch")
        st.markdown("Lender names come from the official list of lenders that report HMDA data for 2020-2024, the same "
                    "years as this data. If a lender changed its name, the most recent one is shown.")

with chart4_area:
    st.markdown("#### Chart 4 - Automated underwriting systems by size of gap")
    if show_every_group:
        st.markdown(EVERY_NOTE.format(thing="system"))
    else:
        st.markdown(f"Systems are listed from the biggest gap between **{base_name}** and **{focus}** applicants to the smallest.")
    st.markdown(RAW_NOTE)
    # Each application lists up to five systems, so turn those five columns into rows.
    # Codes 6 and 1111 mean "not applicable" or "exempt".
    aus_sql = f"""(select * from (select *, unnest(["aus-1", "aus-2", "aus-3", "aus-4", "aus-5"]) as aus from {loans_sql})
                  where aus is not null and aus not in (6, 1111))"""
    systems = get_rates("aus::int", aus_sql).copy()
    if systems.empty:
        st.info("No system has that many applications from both groups. Try a lower minimum.")
    else:
        systems = label_rows(systems, systems["label"].map(AUS_NAMES).fillna("Code " + systems["label"].astype(str)))
        st.plotly_chart(rate_chart(systems, LOW_NAME, HIGH_NAME), width="stretch")
        st.markdown("An application run through several systems is counted once for each. "
                    "The lender, not the system, makes the final decision.")
