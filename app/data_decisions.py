"""
The "Data decisions" tab: what was removed or changed, why, and what that means.
The steps themselves are in prepare_data.py, and the row counts come from running it on the raw HMDA files.
If the data preparation changes, update the numbers here too.
"""
import pandas as pd
import streamlit as st

# ── Steps that removed applications ───────────────────────────────────────────
# Listed in the order they were applied. "left" is how many applications remained.
START_COUNT = 2_046_788

REMOVAL_STEPS = [
    {
        "title": "Keep only loans that were made or applications that were denied",
        "left": 1_340_915,
        "column": "action_taken",
        "kept": "1 = loan made, 3 = application denied",
        "removed": """
- 2 = approved but the applicant did not accept (49,876)
- 4 = withdrawn by the applicant (296,102)
- 5 = closed because it was incomplete (119,969)
- 6 = loan bought from another lender (237,407)
- 7 = preapproval request denied (638)
- 8 = preapproval approved but not accepted (1,881)""",
        "why": "The question is whether an application ended in a loan or a denial. Withdrawn and incomplete "
               "applications never got a decision, and purchased loans are not applications.",
        "know": "People who were approved but turned the loan down are not counted as approvals. People who were "
                "discouraged and withdrew are not counted at all.",
    },
    {
        "title": "Keep only certain credit score types for the main applicant",
        "left": 1_169_761,
        "column": "applicant_credit_score_type",
        "kept": "1 through 8 (the named scoring models, more than one model, and other model)",
        "removed": """
- 9 = not applicable (142,844)
- 1111 = exempt from reporting (6,601)
- 11, 12, 14, 15 = newer FICO and VantageScore models (21,709)""",
        "why": "The goal was to leave out companies and other legal entities, which don't have personal credit scores, "
               "and lenders that are exempt from reporting.",
        "know": "Code 9 can also mean a person whose application was decided without a credit score, so some "
                "individuals were removed too. The newer scoring models were also removed here, "
                "even though they are valid, and they had a lower approval rate than average. This column only names the scoring model. The actual scores are not public.",
    },
    {
        "title": "Remove applications with no age listed",
        "left": 1_169_534,
        "column": "applicant_age",
        "kept": "The seven age groups, from under 25 to over 74",
        "removed": "\n- 8888 = not applicable (227)",
        "why": "8888 is a placeholder, not an age.",
        "know": "Very few applications were affected.",
    },
    {
        "title": "Remove applications with no ethnicity listed",
        "left": 946_160,
        "column": "applicant_ethnicity-1",
        "kept": "1 = Hispanic or Latino, 2 = not Hispanic or Latino, 11 through 14 = specific Hispanic or Latino groups",
        "removed": """
- 3 = not provided by the applicant
- 4 = not applicable
- Together, 223,374 applications""",
        "why": "An application can't be placed in an ethnicity group if none was given.",
        "know": "This is a large group, and people who leave the question blank may differ from people who answer it. "
                "The removed applications had a lower approval rate (76%, compared to 79% for those kept).",
    },
    {
        "title": "Remove applications with no gender listed",
        "left": 940_658,
        "column": "applicant_sex",
        "kept": "1 = male, 2 = female, 6 = selected both",
        "removed": """
- 3 = not provided by the applicant
- 4 = not applicable
- Together, 5,502 applications""",
        "why": "An application can't be placed in a gender group if none was given.",
        "know": "HMDA calls this column \"sex\" and only offers these choices. A separate column, "
                "applicant_sex_observed, records how the answer was collected. It does not record a second opinion "
                "about the person's gender, so the two columns can't be compared to find mismatches.",
    },
]

# ── Choices that changed values or grouping but removed no one ────────────────
OTHER_DECISIONS = [
    ("Where the data comes from",
     "The files are public HMDA records for the Atlanta metro area, 2020 through 2024. **The 2024 file covers a "
     "smaller area.** It uses area code 12054 and the other years use 12060. Cobb, Cherokee, Paulding, Bartow, "
     "Haralson, and Lamar counties are in the earlier files but not the 2024 one, and Lumpkin County is only in 2024. "
     "Keep that in mind before comparing 2024 to other years."),
    ("Joint applications",
     "29% of these applications have a co-applicant. An earlier version of this project removed most joint applications "
     "without meaning to. It dropped co-applicant credit score code 9 (not applicable) to leave out companies, but that code is also "
     "used when one score covers both people. Those 184,367 applications are now back in. Race, ethnicity, age, and gender "
     "describe the main applicant only. The fullest set of factors held constant includes whether there was a co-applicant."),
    ("Applications with no race listed",
     "Unlike ethnicity and gender, applications with no race listed were kept. There are 38,511 with no race "
     "that this tool can show. When races are compared, the model keeps them in a separate background group, so "
     "they are never counted as White or as any other race."),
    ("Who counts as each race and ethnicity",
     "People can choose up to five races and five ethnicities. Someone who chose two races counts in both groups, "
     "so groups can overlap."),
    ("Amounts stored as text",
     "Loan-to-value ratio, property value, interest rate, and rate spread had words such as \"Exempt\" mixed in with numbers. "
     "Those words were turned into blanks so the rest could be used as numbers."),
    ("Blank financial information",
     "The model can only use applications with every factor it needs. With all loans included, about 67,500 of the "
     "940,658 applications (7%) are missing income, debt-to-income ratio, or loan-to-value ratio, so they are left "
     "out of Charts 1 and 2. They still count in Charts 3 and 4."),
    ("Extreme values",
     "A few amounts are clearly typing errors, such as a loan-to-value ratio above 33 million percent. They were so large that "
     "the model could not account for income properly. The lowest 1% and highest 1% of incomes and loan-to-value "
     "ratios are pulled in to the nearest normal value. No applications are removed. In a test, this barely changed the comparison of Black and White applicants."),
    ("Comparison groups",
     "Each group is compared to the group named on the chart: White, not Hispanic or Latino, age 35-44, or male. "
     "These are reference points for measuring differences, not a standard that others should meet. Anyone who is in neither group "
     "is kept separate so they don't blur the comparison."),
    ("Underwriting system codes",
     "Chart 4 leaves out code 6 (not applicable) and code 1111 (exempt). An application that went through several "
     "systems is counted once for each."),
    ("Credit scores",
     "Lenders report credit scores to the government, but the scores are removed from the public files to protect privacy. "
     "This is the biggest missing piece, and it is why this tool can't explain the cause of a gap."),
]


def show_data_decisions():
    """Draw the whole tab."""
    st.subheader("Data decisions")
    st.markdown("Every data project involves choices about what to keep, remove, and change, and those choices can "
                "affect the results. This page lists the choices made here, the reasons, and what to keep in mind.")

    # Summary table: how many applications were left after each step
    st.markdown("#### From 2 million records to 940,658 applications")
    rows, before = [("Records in the original files", None, START_COUNT)], START_COUNT
    for step in REMOVAL_STEPS:
        rows.append((step["title"], before - step["left"], step["left"]))
        before = step["left"]
    table = pd.DataFrame(rows, columns=["Step", "Removed", "Left"])
    # Show numbers with commas, and "None" where nothing was removed
    table["Removed"] = ["None" if pd.isna(n) else f"{int(n):,}" for n in table["Removed"]]
    table["Left"]    = [f"{n:,}" for n in table["Left"]]
    # Written as a text table because the built-in one shows the step names in dim gray
    lines = ["| Step | Removed | Left |", "|:---|---:|---:|"]
    lines += [f"| {row.Step} | {row.Removed} | {row.Left} |" for row in table.itertuples()]
    st.markdown("\n".join(lines))

    # One expandable section per step, with the exact codes
    st.markdown("#### What was removed, and why")
    for number, step in enumerate(REMOVAL_STEPS, start=1):
        with st.expander(f"{number}. {step['title']}"):
            st.markdown(f"**Column:** `{step['column']}`")
            st.markdown(f"**Codes kept:** {step['kept']}")
            st.markdown(f"**Codes removed:**\n{step['removed']}")
            st.markdown(f"**Why:** {step['why']}")
            st.markdown(f"**Keep in mind:** {step['know']}")

    # The choices that did not remove anyone
    st.markdown("#### Other choices")
    for title, text in OTHER_DECISIONS:
        with st.expander(title):
            st.markdown(text)
