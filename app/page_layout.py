"""
The tab layout shared by the main app and the free-form version.
"""
import streamlit as st


def make_chart_areas():
    """
    Set up where the four charts and the data notes go.
    By default each chart gets its own tab. A switch puts the charts side by side.
    Returns five areas: chart 1, chart 2, chart 3, chart 4, and the data decisions.
    """
    side_by_side = st.toggle("Show the charts side by side", value=False)

    if side_by_side:
        # One tab holds all four charts in two rows of two
        charts_tab, data_tab = st.tabs(["All charts", "Data decisions"])
        with charts_tab:
            top_left, top_right = st.columns(2)
            bottom_left, bottom_right = st.columns(2)
        return top_left, top_right, bottom_left, bottom_right, data_tab

    # One tab per chart, plus one for the data decisions
    return st.tabs(["1. Approval odds", "2. Approval probability", "3. Lenders",
                    "4. Underwriting systems", "Data decisions"])
