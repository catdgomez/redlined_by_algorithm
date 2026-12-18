"""
Redlined by Algorithm: free-form version
Every checkbox combination is calculated on the spot, so it is slower than the main app.
Run it from the project folder:  streamlit run app/live_version.py
Home Mortgage Disclosure Act (HMDA) Mortgage Data from Atlanta, Georgia
"""

# ── Dependencies ───────────────────────────────────────────────────────────────
import streamlit as st
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import plotly.graph_objects as go

# Our own files: the tab layout and the "Data decisions" page
from colors import (BACKGROUND, PANEL_COLOR, TEXT_COLOR, GRID_COLOR, GROUP_COLOR, BASELINE_COLOR,
                    GROUP_RANGE_COLOR, BASELINE_RANGE_COLOR, TYPE_COLORS)
from page_layout import make_chart_areas
from data_decisions import show_data_decisions

# ── Chart style ───────────────────────────────────────────────────────────────
# Make Charts 1 and 2 match the black page, with bright labels
plt.rcParams.update({
    "figure.facecolor": BACKGROUND, "axes.facecolor": BACKGROUND, "savefig.facecolor": BACKGROUND,
    "text.color": TEXT_COLOR, "axes.labelcolor": TEXT_COLOR, "axes.titlecolor": TEXT_COLOR,
    "xtick.color": TEXT_COLOR, "ytick.color": TEXT_COLOR, "axes.edgecolor": GRID_COLOR,
    "legend.facecolor": PANEL_COLOR, "legend.edgecolor": GRID_COLOR, "legend.labelcolor": TEXT_COLOR,
    "font.size": 11,
})

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Redlined by Algorithm",
    layout="wide"
)


# ── Title & intro ─────────────────────────────────────────────────────────────
st.title("Redlined by Algorithm")
st.subheader("Do mortgage approval rates in Atlanta differ by race, ethnicity, age, or gender?")
with st.expander("Why are we here?"):
    st.markdown("""
    This tool looks at real mortgage application data from Atlanta, GA from 2020-2024 to explore a simple question:

    **After accounting for financial factors like income and debt, do approval 
    rates still differ by race, ethnicity, age, or gender?**

    Use the sidebar to choose which groups to compare, which financial factors to account for, 
    and which types of loans to include. The chart will update instantly.
    """)

with st.expander("How does this work?"):
    st.markdown("""
    We're using a statistical model called logistic regression.
    
    The model looks at hundreds of thousands of mortgage applications and finds which characteristics go along with being approved or denied. It can hold certain factors constant, which means comparing people who look similar on those factors, and then show whether approval still differs by group.

    **If it does, the factors in the model don't fully explain the difference. The model can't tell us why the difference exists.**
    """)

with st.expander("What are we looking at?"):
    st.markdown("""
This tool looks at real mortgage application data from Atlanta, GA across four lenses:

1: Odds Chart - After controlling for financial factors, how much better or worse are approval odds by demographic group?\n
2: Probability Chart - What is the estimated approval probability for a typical applicant in each group?\n
3: Lenders Chart - Which specific lenders have the lowest actual approval rates for the group you select?\n
4: Underwriting Systems Chart - How do actual approval rates differ across automated underwriting systems for the group you select?\n

    """)

with st.expander("What's the break down?"):
    st.markdown("""
    **Charts 1 and 2** use a logistic regression model that controls for financial factors like 
    income, debt-to-income ratio, and loan-to-value ratio, along with neighborhood racial composition, 
    the kind of loan, and the applicant's age. After holding those constant, what remains is the 
    difference in approval outcomes that those factors don't explain. Chart 1 shows that difference as odds ratios. Chart 2 translates those 
    odds into estimated approval probabilities for a typical applicant.

    **Charts 3 and 4** use raw observed data, no model, no financial controls. Chart 3 shows 
    the actual percentage of applications approved at each lender by demographic group. Chart 4 
    shows the same thing broken down by automated underwriting system. These charts tell you 
    what happened in the real world, not what the model predicts after adjusting for finances.

    The two views answer different questions. Charts 1 and 2 compare applicants who look similar on 
    the factors we can measure. Charts 3 and 4 show what actually happened, with financial and loan 
    differences still mixed in, so a low rate there does not show that a lender or system treats a group unfairly.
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


# ── All available demographic variables ───────────────────────────────────────
# Each column name on the left is a 1/0 column in the data. The right side is its display name.
all_ethnicity = {
    "is_hispanic":  "Any Hispanic or Latino (combined)",
    "ae_values_1":  "Hispanic or Latino",
    "ae_values_11": "Mexican",
    "ae_values_12": "Puerto Rican",
    "ae_values_13": "Cuban",
    "ae_values_14": "Other Hispanic or Latino",
    "ae_values_2":  "Not Hispanic or Latino",
}

# Codes 21-27 are Asian subgroups and codes 41-44 are Pacific Islander subgroups
all_race = {
    "ar_values_1":  "American Indian or Alaska Native",
    "ar_values_2":  "Asian",
    "ar_values_3":  "Black or African American",
    "ar_values_4":  "Native Hawaiian or Other Pacific Islander",
    "ar_values_5":  "White",
    "ar_values_21": "Asian Indian",
    "ar_values_22": "Chinese",
    "ar_values_23": "Filipino",
    "ar_values_24": "Japanese",
    "ar_values_25": "Korean",
    "ar_values_26": "Vietnamese",
    "ar_values_27": "Other Asian",
    "ar_values_41": "Native Hawaiian",
    "ar_values_42": "Guamanian or Chamorro",
    "ar_values_43": "Samoan",
    "ar_values_44": "Other Pacific Islander",
}


# ── Read in the data ──────────────────────────────────────────────────────────
# Cached so the file is only read once, not every time a checkbox changes
@st.cache_data
def load_data():
    # The file holds every HMDA column (182 of them). Load only the ones this app uses,
    # which keeps it fast and light on memory. To use another column, add its name here.
    columns_needed = [
        # The outcome and the lender's ID code
        "approved_originated_or_denied", "lei",
        # Factors the model can hold constant
        "income", "debt_to_income_ratio", "loan_to_value_ratio", "tract_minority_population_percent",
        "loan_type", "loan_purpose", "lien_status", "occupancy_type", "applicant_age",
        # The main applicant's gender (HMDA calls this column "sex")
        "applicant_sex",
        # Extra columns used by the loan filters
        "reverse_mortgage", "open_end_line_of_credit", "business_or_commercial_purpose", "total_units",
        # Automated underwriting systems (up to five per application)
        "aus-1", "aus-2", "aus-3", "aus-4", "aus-5",
    ]
    # Add the 1/0 columns for every ethnicity and race group in the lists above
    columns_needed += list(all_ethnicity) + list(all_race)

    df = pd.read_parquet("./app/hmda_all_nf.parquet", columns=columns_needed)
    # The number of units is sometimes written as a range, such as "5-24", which makes
    # the whole column text. Turn it into numbers so the single-family filter finds every 1.
    # Ranges become blank, which is fine because they are never single-family homes.
    df["total_units"] = pd.to_numeric(df["total_units"], errors="coerce")
    # Some group columns are stored as True/False. Turn them into 1/0 so the model
    # gives them the same names as the other groups and they show up in the charts.
    bool_cols = df.select_dtypes("bool").columns
    df[bool_cols] = df[bool_cols].astype(int)
    return df

# Show a readable message instead of a crash if the data is missing or damaged
try:
    df_raw = load_data()
except FileNotFoundError:
    st.error("Data file not found. Make sure `hmda_all_nf.parquet` is in the app folder.")
    st.stop()
except Exception as e:
    st.error(f"Something went wrong loading the data: {e}")
    st.stop()


######## ── Load HMDA panel for institution names if available ────────────────────────########
# Optional lookup that turns lender ID codes into lender names.
# If the file is not there, the charts show the ID codes instead.
@st.cache_data
def load_panel():
    try:
        # The charts below expect the name column to be called respondent_name
        panel = pd.read_csv("./app/lender_names.csv").rename(columns={"name": "respondent_name"})
        if 'lei' in panel.columns and 'respondent_name' in panel.columns:
            return panel[['lei', 'respondent_name']].drop_duplicates()
    except Exception:
        pass
    return None

panel_df = load_panel()


# ── Age groups and underwriting systems ───────────────────────────────────────
# 35-44 is left out of this list because it is the comparison group
age_bins_to_show = {
    "applicant_age_lt25":  "Under 25",
    "applicant_age_25_34": "25-34",
    "applicant_age_45_54": "45-54",
    "applicant_age_55_64": "55-64",
    "applicant_age_65_74": "65-74",
    "applicant_age_gt74":  "Over 74",
}

# Male is left out of this list because it is the comparison group.
# These names match 1/0 columns that are created further down.
gender_groups_to_show = {
    "gender_female": "Female",
    "gender_both":   "Selected both male and female",
}

# AUS = automated underwriting system, the software that helps lenders decide
aus_labels = {
    1:    "Desktop Underwriter (DU / DO)",
    2:    "Loan Prospector / Loan Product Advisor (LP / LPA)",
    3:    "Technology Open to Approved Lenders (TOTAL)",
    4:    "Guaranteed Underwriting System (GUS)",
    5:    "Other",
    7:    "Internal Proprietary System",
}


# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.header("Build Your Analysis Here")


# ── Dataset filters ───────────────────────────────────────────────────────────
st.sidebar.subheader("Which types of loans to include?")
st.sidebar.markdown("""
By default we include all loan types in the dataset. 
Check these boxes to narrow down to specific kinds of loans.
Each one removes certain applications from the analysis entirely.
""")

# Each checkbox is True when checked. The filters are applied further down.
filter_reverse = st.sidebar.checkbox("Exclude reverse mortgages", value=False,
    help="A reverse mortgage is when a homeowner borrows money using their home as collateral and the bank pays them. Very different from a regular home purchase loan.")
filter_open_end = st.sidebar.checkbox("Exclude open-end lines of credit (HELOCs)", value=False,
    help="A revolving credit line secured by your home which is more like a credit card than a traditional mortgage.")
filter_business = st.sidebar.checkbox("Exclude business or commercial loans", value=False,
    help="Loans taken out for business purposes follow different rules and involve different applicants (companies, investors) than personal home loans.")
filter_single_family = st.sidebar.checkbox("Only include single-family homes", value=False,
    help="Excludes multi-unit properties to focus on individual homebuyers.")
filter_home_purchase = st.sidebar.checkbox("Only include home purchase loans", value=False,
    help="Excludes refinancing and home improvement loans.")
filter_primary_residence = st.sidebar.checkbox("Only include primary residences", value=False,
    help="Excludes second homes and investment properties.")
filter_lien_status = st.sidebar.checkbox("Only include primary mortgages", value=False,
    help="Excludes a subordinated lien which means there is already another loan on the home that gets paid first if the borrower defaults.")
filter_conventional_loan_type = st.sidebar.checkbox("Only include conventional mortgages", value=False,
    help="""Excludes loans insured or guaranteed by Federal Housing Administration (FHA), Veterans Affairs (VA), USDA Rural Housing Service (RHS), or Farm Service Agency (FSA).""")
st.sidebar.markdown("---")


# ── Baseline selection ────────────────────────────────────────────────────────
st.sidebar.subheader("Who is the comparison group or the baseline")
st.sidebar.markdown("""
The **comparison group**, or baseline, is who everyone else gets compared to.
All approval odds in the chart are shown relative to this group.

- **Ethnicity:** Not Hispanic or Latino
- **Race:** White
- **Age:** 35-44
- **Gender:** Male
""")

# Hardcoded baselines
eth_baseline_label = "Not Hispanic or Latino"
eth_baseline_var   = "ae_values_2"
race_baseline_label = "White"
race_baseline_var   = "ar_values_5"

st.sidebar.markdown("---")


# ── Ethnicity group selection ─────────────────────────────────────────────────
st.sidebar.subheader("Which ethnicity groups do you want to include?")
st.sidebar.markdown(f"Each group is compared to **{eth_baseline_label}**.")

# Make one checkbox per group and remember which ones are checked.
# The comparison group is skipped because it can not be compared to itself.
selected_eth_vars = []
for var, label in all_ethnicity.items():
    if var == eth_baseline_var:
        continue
    if st.sidebar.checkbox(label, value=False, key=f"eth_{var}"):
        selected_eth_vars.append(var)

st.sidebar.markdown("---")


# ── Race group selection ──────────────────────────────────────────────────────
st.sidebar.subheader("Racial groups")
st.sidebar.markdown(f"Each group is compared to **{race_baseline_label}**.")

# Same idea as the ethnicity checkboxes above
selected_race_vars = []
for var, label in all_race.items():
    if var == race_baseline_var:
        continue
    if st.sidebar.checkbox(label, value=False, key=f"race_{var}"):
        selected_race_vars.append(var)

st.sidebar.markdown("---")


# ── Age group selection ───────────────────────────────────────────────────────
st.sidebar.subheader("Age groups")

# The age checkboxes stay hidden until this box is checked.
# Age is still held constant in the background unless "Age" is unchecked further down.
include_age_section = st.sidebar.checkbox("Show age groups in the charts", value=False)
selected_age_vars = []

if include_age_section:
    st.sidebar.markdown("**Age groups** compared to **35-44** (baseline):")
    for var, label in age_bins_to_show.items():
        if st.sidebar.checkbox(label, value=False, key=f"age_{var}"):
            selected_age_vars.append(var)
    st.sidebar.caption("Age gaps depend heavily on the kind of loan, so keep the loan factors below checked when reading them.")

st.sidebar.markdown("---")


# ── Gender selection ──────────────────────────────────────────────────────────
st.sidebar.subheader("Gender")

# Off by default. The gender checkboxes stay hidden until this box is checked.
include_gender_section = st.sidebar.checkbox("Show gender in the charts", value=False)
selected_gender_vars = []

if include_gender_section:
    st.sidebar.markdown("Each group is compared to **Male** (baseline):")
    for var, label in gender_groups_to_show.items():
        # Female starts checked so the charts show something right away
        if st.sidebar.checkbox(label, value=(var == "gender_female"), key=f"gen_{var}"):
            selected_gender_vars.append(var)
    st.sidebar.caption("This is the main applicant's gender only. Many applications also have a co-applicant, "
                       "and the model does not account for that. Very few people selected both, "
                       "so results for that group are less certain.")

st.sidebar.markdown("---")


# ── Target variable ───────────────────────────────────────────────────────────
st.sidebar.subheader("Target Variable or Outcome to predict")
st.sidebar.markdown("**Approved and Originated vs. Denied**")

# Hardcoded target variable
target_var = "approved_originated_or_denied"

st.sidebar.markdown("---")



# st.sidebar.subheader("Target Variable or Outcome to predict")
# target_options = {"Approved and Originated vs. Denied": "approved_originated_or_denied"}
# target_label = st.sidebar.selectbox("Target Variable", options=list(target_options.keys()), index=0)
# target_var = target_options.get(target_label, target_label)

# st.sidebar.markdown("---")

# ── Control variable checkboxes ──────────────────────────────────────────────────
st.sidebar.subheader("Factors to hold constant")
st.sidebar.markdown("Checked factors are held constant, so the comparison is between people who look similar on them.")

# Money factors
include_income         = st.sidebar.checkbox("Income", value=True,
                                            help="The applicant's reported income")
include_dti            = st.sidebar.checkbox("Debt-to-Income Ratio", value=True,
                                              help="How much of their income goes toward debt payments each month")
include_ltv            = st.sidebar.checkbox("Loan-to-Value Ratio", value=True,
                                             help="How much they're borrowing compared to what the home is worth")
# Neighborhood factor
include_tract_minority = st.sidebar.checkbox("Census Tract Minority Population Percent", value=True,
                                              help="Percentage of minority population to total population for tract")
# Loan factors. People of different ages and races apply for different kinds of loans,
# and some kinds are approved far more often, so these matter a lot.
include_loan_type      = st.sidebar.checkbox("Loan Type", value=True,
                                              help="Conventional, FHA, VA, or USDA. Uncheck to include differences that come from which loan product people end up in.")
include_loan_purpose   = st.sidebar.checkbox("Loan Purpose", value=True,
                                              help="Buying a home, refinancing, home improvement, and so on")
include_lien_status    = st.sidebar.checkbox("Lien Status", value=True,
                                              help="Whether this is the main mortgage or a second loan on the same home")
include_occupancy      = st.sidebar.checkbox("Occupancy Type", value=True,
                                              help="Main home, second home, or investment property")
# Applicant factor
include_age_control    = st.sidebar.checkbox("Age", value=True,
                                              help="Compares people of similar ages without showing age in the charts")

st.sidebar.markdown("---")


# ── Institution and AUS chart settings ───────────────────────────────────────
st.sidebar.subheader("Lender and AUS chart settings",
                    help="Adds a diamond for the comparison group's actual approval rate at each lender and AUS")

min_applications = st.sidebar.slider(
    "Minimum applications per lender", min_value=10, max_value=500, value=50, step=10,
    help="Only show lenders with at least this many applications from both groups"
)
top_n_lenders = st.sidebar.slider(
    "Number of lenders to show", min_value=5, max_value=30, value=5, step=5,
)
aus_min = st.sidebar.slider(
    "Minimum applications per AUS system", min_value=5, max_value=200, value=20, step=5,
)
show_comparison = st.sidebar.checkbox(
    "Show comparison group on lender and AUS charts", value=True,
    help="Adds a diamond for the comparison group's actual approval rate at each lender and AUS"
)

st.sidebar.markdown("---")

st.sidebar.markdown(f"""
**Current comparison groups:**  \n
Ethnicity --> compared to **{eth_baseline_label}** \n
Race --> compared to **{race_baseline_label}** \n
Age groups → **35-44** \n
Gender --> compared to **Male** (main applicant only)
""")


######## ── Apply dataset filters ─────────────────────────────────────────────────────########

# Work on a copy so the cached original is never changed
df = df_raw.copy()

# For these yes/no columns, HMDA uses 1 for yes and 2 for no, so keeping 2 removes the "yes" loans
if filter_reverse and 'reverse_mortgage' in df.columns:
    df = df[df['reverse_mortgage'] == 2]
if filter_open_end and 'open_end_line_of_credit' in df.columns:
    df = df[df['open_end_line_of_credit'] == 2]
if filter_business and 'business_or_commercial_purpose' in df.columns:
    df = df[df['business_or_commercial_purpose'] == 2]
# For these columns, code 1 is the kind of loan we want to keep
if filter_single_family and 'total_units' in df.columns:
    df = df[df['total_units'] == 1]
if filter_home_purchase and 'loan_purpose' in df.columns:
    df = df[df['loan_purpose'] == 1]
if filter_primary_residence and 'occupancy_type' in df.columns:
    df = df[df['occupancy_type'] == 1]
if filter_lien_status and 'lien_status' in df.columns:
    df = df[df['lien_status'] == 1]
if filter_conventional_loan_type and 'loan_type' in df.columns:
    df = df[df['loan_type'] == 1]
st.sidebar.markdown("---")


# ── Create age group dummy columns (used as chart groups and as a control) ────────
if 'applicant_age' in df.columns:
    # Left: the age text in the data. Right: the name of the new 1/0 column.
    age_map = {
        '<25':   'applicant_age_lt25',
        '25-34': 'applicant_age_25_34',
        '35-44': 'applicant_age_35_44',
        '45-54': 'applicant_age_45_54',
        '55-64': 'applicant_age_55_64',
        '65-74': 'applicant_age_65_74',
        '>74':   'applicant_age_gt74',
    }
    for age_val, col in age_map.items():
        if col not in df.columns:
            # 1 if the applicant is in this age group, 0 if not
            df[col] = (df['applicant_age'] == age_val).astype(int)


# ── Create gender columns ─────────────────────────────────────────────────────
# HMDA codes: 1 = male, 2 = female, 6 = selected both male and female
df["gender_male"]   = (df["applicant_sex"] == 1).astype(int)
df["gender_female"] = (df["applicant_sex"] == 2).astype(int)
df["gender_both"]   = (df["applicant_sex"] == 6).astype(int)


# ── Show filter impact ────────────────────────────────────────────────────────
# Tell the user how many applications the filters removed
n_total    = len(df_raw)
n_filtered = len(df)
n_removed  = n_total - n_filtered

if n_removed > 0:
    st.info(f"After applying your loan filters, **{n_filtered:,}** applications remain out of {n_total:,} total ({n_removed:,} removed).")
else:
    st.info(f"No loan filters have been applied and we're analyzing all **{n_total:,}** applications.")


# ── Build combined demonstration variabless and labels ───────────────────────────────
age_labels_map = {
    "applicant_age_lt25":     "Under 25",
    "applicant_age_25_34":    "25-34",
    "applicant_age_45_54":    "45-54",
    "applicant_age_55_64":    "55-64",
    "applicant_age_65_74":    "65-74",
    "applicant_age_gt74":     "Over 74",
}

# demo_vars: every group the user checked. var_labels: their display names.
demo_vars  = selected_eth_vars + selected_race_vars + selected_age_vars + selected_gender_vars
var_labels = {
    **{v: all_ethnicity[v] for v in selected_eth_vars},
    **{v: all_race[v]      for v in selected_race_vars},
    **{v: age_labels_map[v] for v in selected_age_vars if v in age_labels_map},
    **{v: gender_groups_to_show[v] for v in selected_gender_vars},
}

# Say whether a column is about ethnicity, race, gender, or age
def get_demo_type(v):
    if v in all_ethnicity: return "Ethnicity"
    if v in all_race:      return "Race"
    if v in gender_groups_to_show: return "Gender"
    return "Age"

# Nothing to show until at least one group is checked
if not demo_vars:
    st.warning("Please select at least one ethnicity, race, age, or gender group from the sidebar.")
    # The data notes don't depend on any choices, so show them while there is no chart yet
    show_data_decisions()
    st.stop()


# ── Keep the comparison groups honest ─────────────────────────────────────────
# Anyone without a 1 in some group's column lands in the model's comparison group.
# So if only "Black" is checked, Black applicants would be compared to everybody else,
# not to White applicants. These background columns pull the unchecked groups (and people
# with no race or ethnicity listed) out of the comparison group. They are in the
# model but are not shown in the charts.
background_vars = []

def add_everyone_else(name, selected_vars, baseline_var):
    # True for anyone who belongs to at least one checked group
    in_selected = (df[selected_vars] == 1).any(axis=1)
    # 1 for people who are in neither the comparison group nor a checked group
    df[name] = ((df[baseline_var] != 1) & ~in_selected).astype(int)
    background_vars.append(name)

if selected_eth_vars:
    add_everyone_else("other_ethnicity", selected_eth_vars, eth_baseline_var)
if selected_race_vars:
    add_everyone_else("other_race", selected_race_vars, race_baseline_var)
# Age groups never overlap, so every unchecked age group can go in as its own column
if selected_age_vars or include_age_control:
    background_vars += [v for v in age_bins_to_show if v not in selected_age_vars]

# Gender groups never overlap either, so any unchecked one goes in the background
if selected_gender_vars:
    background_vars += [v for v in gender_groups_to_show if v not in selected_gender_vars]

# A column that is the same for everyone can't be used by the model
background_vars = [v for v in background_vars if df[v].nunique() > 1]

# Warn when a checked group sits inside another checked group, because the smaller
# group would then be compared to the rest of the larger one instead of the baseline
nested_groups = {
    "is_hispanic": ["ae_values_1", "ae_values_11", "ae_values_12", "ae_values_13", "ae_values_14"],
    "ae_values_1": ["ae_values_11", "ae_values_12", "ae_values_13", "ae_values_14"],
    "ar_values_2": ["ar_values_21", "ar_values_22", "ar_values_23", "ar_values_24",
                    "ar_values_25", "ar_values_26", "ar_values_27"],
    "ar_values_4": ["ar_values_41", "ar_values_42", "ar_values_43", "ar_values_44"],
}
# Look for a larger group checked at the same time as one of its smaller groups
for parent, children in nested_groups.items():
    overlap = [var_labels[c] for c in children if c in demo_vars]
    if parent in demo_vars and overlap:
        st.warning(f"**{var_labels[parent]}** overlaps with **{', '.join(overlap)}**. "
                   "For a clean comparison to the baseline, check either the larger group or the smaller ones, not both.")


####### REVIEW FURTHER ONCE COMPLETED POSSIBLY ADD MORE TO CHART 2 calc pred probs #######
# ── Build control list ─────────────────────────────────────────────────#######
# C(...) tells the model a column holds categories, not amounts
control_parts = []
if include_income:          control_parts.append("income")
if include_dti:             control_parts.append("C(debt_to_income_ratio)")
if include_ltv:             control_parts.append("loan_to_value_ratio")
if include_loan_type:       control_parts.append("C(loan_type)")
if include_loan_purpose:    control_parts.append("C(loan_purpose)")
if include_lien_status:     control_parts.append("C(lien_status)")
if include_occupancy:       control_parts.append("C(occupancy_type)")
if include_tract_minority:  control_parts.append("tract_minority_population_percent")

# If a loan filter leaves only one category (such as conventional loans only),
# there is nothing left to hold constant, so drop that factor
control_parts = [p for p in control_parts
                 if not p.startswith("C(") or df[p[2:-1]].nunique() > 1]



# ── Limit extreme values ──────────────────────────────────────────────────────
# A few entries are clearly typing errors, such as a loan-to-value ratio over 33 million
# percent. Left alone, they drown out everyone else and the model can't account for income
# properly. Pull the top and bottom 1% in to the nearest normal value. No rows are removed.
for col in ["income", "loan_to_value_ratio"]:
    df[col] = df[col].clip(df[col].quantile(0.01), df[col].quantile(0.99))


# ── Build formula and run model ───────────────────────────────────────────────
# Writes the model as text, such as: approved ~ group + income + ...
# The left side is what we predict. The right side is what we predict it with.
def build_formula(target, demo_vars, controls):
    rhs = " + ".join(demo_vars + controls)
    return f"{target} ~ {rhs}"

formula = build_formula(target_var, demo_vars + background_vars, control_parts)

# Hand the model only the columns it needs, which keeps memory use down
model_cols = [target_var] + demo_vars + background_vars + [
    p[2:-1] if p.startswith("C(") else p for p in control_parts
]

# Cached so going back to an earlier set of checkboxes is quick
@st.cache_data(show_spinner=False)
def run_model(formula, filtered_df):
    model  = smf.logit(formula=formula, data=filtered_df)
    result = model.fit(maxiter=200, disp=False)
    # Keep only the numbers the charts use. The full result carries a copy of the data.
    return {
        "params":    result.params,
        "conf":      result.conf_int(),
        "pvalues":   result.pvalues,
        "nobs":      int(result.nobs),
        "converged": result.mle_retvals["converged"],
    }

with st.spinner("Calculating..."):
    try:
        result    = run_model(formula, df[model_cols])
        converged = result["converged"]
    except Exception as e:
        st.error(f"Model failed to fit: {e}")
        st.stop()

if not converged:
    st.warning("The model had trouble finding a stable answer. Try unchecking some groups or financial factors.")


# ── Extract model results ─────────────────────────────────────────────────────
# Keep only the groups the model produced a number for
demo_vars   = [v for v in demo_vars if v in result["params"].index]
params      = result["params"][demo_vars]
conf        = result["conf"].loc[demo_vars]
pvalues     = result["pvalues"][demo_vars]
# The model works in log odds. np.exp turns them into odds ratios,
# where 1 means no difference, below 1 is worse odds, and above 1 is better odds.
odds_ratios = np.exp(params)
or_conf     = np.exp(conf)

# Which comparison group goes with each kind of group
baseline_map = {
    "Ethnicity": eth_baseline_label,
    "Race":      race_baseline_label,
    "Age":       "35-44",
    "Gender":    "Male",
}

# One row per group, used by the written summary and the results table
results_df = pd.DataFrame({
    "Group":         [var_labels[v] for v in demo_vars],
    "Type":          [get_demo_type(v) for v in demo_vars],
    "Approval Odds": odds_ratios.values,
    "Low Estimate":  or_conf[0].values,
    "High Estimate": or_conf[1].values,
    "p-value":       pvalues.values,
    "Significant":   pvalues.values < 0.05,
}).set_index("Group")


# ── Calculate predicted probabilities for chart 2/probability chart ───────────────────
# Describe a "typical" applicant: the middle value for amounts
# and the most common choice for categories
def get_typical_applicant(df, control_parts):
    profile = {}
    if "income" in control_parts:
        profile["income"] = df["income"].median()
    if "loan_to_value_ratio" in control_parts:
        profile["loan_to_value_ratio"] = df["loan_to_value_ratio"].median()
    if "tract_minority_population_percent" in control_parts:
        profile["tract_minority_population_percent"] = df["tract_minority_population_percent"].median()
    for part in control_parts:
        if part.startswith("C("):
            col = part[2:-1]
            if col in df.columns:
                profile[col] = df[col].mode()[0]
    return profile

typical = get_typical_applicant(df, control_parts)

# Estimate the approval chance for a typical applicant who belongs to one group
def predict_prob(result, var, demo_vars, typical_profile, control_parts):
    intercept = result["params"].get("Intercept", 0)
    log_odds  = intercept
    # Add the model's number for this one group and leave the other groups at zero
    for dv in demo_vars:
        coef     = result["params"].get(dv, 0)
        val      = 1 if dv == var else 0
        log_odds += coef * val
    for part in control_parts:
        if part.startswith("C("):
            col = part[2:-1]
            if col in typical_profile:
                # Add the effect of the typical category. The model's own reference
                # category has no entry, so it counts as zero.
                ref_val  = typical_profile[col]
                coef_key = f"C({col})[T.{ref_val}]"
                coef     = result["params"].get(coef_key, 0)
                log_odds += coef
        else:
            col  = part
            coef = result["params"].get(col, 0)
            val  = typical_profile.get(col, 0)
            log_odds += coef * val
    return 1 / (1 + np.exp(-log_odds))

# Run that estimate for every checked group
group_probs = {var_labels[v]: predict_prob(result, v, demo_vars, typical, control_parts)
               for v in demo_vars}

# Same estimate for the comparison group, with no group number added
baseline_log_odds = result["params"].get("Intercept", 0)
for part in control_parts:
    if part.startswith("C("):
        col = part[2:-1]
        if col in typical:
            coef_key = f"C({col})[T.{typical[col]}]"
            baseline_log_odds += result["params"].get(coef_key, 0)
    else:
        col  = part
        coef = result["params"].get(col, 0)
        baseline_log_odds += coef * typical.get(col, 0)
baseline_prob = 1 / (1 + np.exp(-baseline_log_odds))


# ── Focus group selector which is shared by charts 3 and 4 ────────────────────
st.markdown("---")
focus_group_options = {var_labels[v]: v for v in demo_vars}

if not focus_group_options:
    st.info("Select at least one demographic group in the sidebar to see the lender and AUS charts.")
    st.stop()

focus_label = st.selectbox(
    "Which group do you want to see in the lender and underwriting system charts?",
    options=list(focus_group_options.keys()),
    help="Both the lender chart and AUS chart will show actual approval rates for this group"
)
focus_var = focus_group_options[focus_label]

# Determine comparison var for this group
# Pick the matching comparison group: ethnicity, race, gender, or age
focus_type = get_demo_type(focus_var)
if focus_type == "Ethnicity":
    comparison_var   = eth_baseline_var
    comparison_label = eth_baseline_label
elif focus_type == "Race":
    comparison_var   = race_baseline_var
    comparison_label = race_baseline_label
elif focus_type == "Gender":
    comparison_var   = "gender_male"
    comparison_label = "Male"
else:
    comparison_var   = "applicant_age_35_44"
    comparison_label = "35-44"

# Filter df to focus group
focus_df = df[df[focus_var] == 1].copy() if focus_var in df.columns else pd.DataFrame()

# Filter df to comparison group
comp_df = df[df[comparison_var] == 1].copy() if comparison_var in df.columns else pd.DataFrame()


# ── Chart size controls ───────────────────────────────────────────────────────
st.markdown("---")
type_colors = TYPE_COLORS

# Size settings are tucked away because most people will not need them
with st.expander("Change the size of the first two charts"):
    pc1, pc2, pc3, pc4 = st.columns(4)
    with pc1:
        fig_width  = st.number_input("Chart width",  min_value=4, max_value=24, value=10, step=1)
    with pc2:
        fig_height = st.number_input("Chart height", min_value=3, max_value=20,
                                     value=max(4, int(len(demo_vars) * 0.65 + 1.5)), step=1)
    with pc3:
        x_min = st.number_input("Odds chart left edge",  min_value=0.0, max_value=5.0,  value=0.0, step=0.5)
    with pc4:
        x_max = st.number_input("Odds chart right edge", min_value=1.0, max_value=50.0, value=5.0, step=0.5)

# Display names in the same order as the chart rows
labels_ordered = [var_labels[v] for v in demo_vars]


# ── Where everything goes ─────────────────────────────────────────────────────
# Each chart has its own tab unless the side-by-side switch is on
chart1_area, chart2_area, chart3_area, chart4_area, data_area = make_chart_areas()

with data_area:
    show_data_decisions()


with chart1_area:
    # ══════════════════════════════════════════════════════════════════════════════
    # ── CHART 1: ODDS RATIOS ─────────────────────────────────────────────────────
    # ══════════════════════════════════════════════════════════════════════════════
    st.subheader("Chart 1 - Approval Odds")
    st.markdown("How much better or worse are the approval odds for each group compared to the baseline, after controlling for financial factors?")

    fig1, ax1 = plt.subplots(figsize=(fig_width, fig_height))

    # Draw one row per group: a line for the likely range and a dot for the estimate
    prev_type = None
    for i, var in enumerate(demo_vars):
        # Color shows the kind of group. A filled dot is statistically significant (p-value under
        # 0.05) and a hollow dot is not.
        is_sig    = pvalues[var] < 0.05
        demo_type = get_demo_type(var)
        dot_color = type_colors[demo_type]
        ax1.plot([or_conf.loc[var, 0], or_conf.loc[var, 1]], [i, i],
                 color=dot_color, linewidth=3, zorder=2)
        ax1.plot(odds_ratios[var], i, 'o', color=dot_color, markersize=10, markeredgewidth=2,
                 markerfacecolor=dot_color if is_sig else BACKGROUND, zorder=3)
        # Dotted divider between ethnicity, race, age, and gender
        if prev_type and demo_type != prev_type:
            ax1.axhline(i - 0.5, color=TEXT_COLOR, linestyle=':', linewidth=0.8, alpha=0.6)
        prev_type = demo_type

    # Dashed line at 1, which means no difference from the comparison group
    ax1.axvline(1, color=BASELINE_COLOR, linestyle="--", linewidth=2)
    ax1.set_yticks(range(len(demo_vars)))
    ax1.set_yticklabels(labels_ordered)
    ax1.set_xlabel("Approval odds relative to baseline\n(below 1.0 = worse odds  |  above 1.0 = better odds)")
    ax1.set_xlim(x_min, x_max)
    ax1.set_title("Odds Ratio", fontweight='bold')

    # The legend lists only the kinds of groups that are on the chart
    handles = [mpatches.Patch(color=type_colors[t], label=t) for t in results_df["Type"].unique()]
    handles += [
        plt.Line2D([0], [0], color=TEXT_COLOR, marker='o', linestyle='', label='Statistically significant (p < 0.05)'),
        plt.Line2D([0], [0], color=TEXT_COLOR, marker='o', linestyle='', markerfacecolor=BACKGROUND,
                   label='Not statistically significant'),
        plt.Line2D([0], [0], color=BASELINE_COLOR, linestyle='--', linewidth=2, label='Same as the comparison group'),
    ]
    ax1.legend(handles=handles, fontsize=9, loc="lower right")

    plt.tight_layout()
    st.pyplot(fig1)
    plt.close()


    # ── Plain english summary ─────────────────────────────────────────────────────
    st.subheader("What the data shows")
    st.markdown("These are differences between groups after holding the checked factors constant. They do not show what caused the differences.")

    # Write one sentence for each group with a statistically significant difference
    sig_results = results_df[results_df["Significant"]]
    if len(sig_results) == 0:
        st.info("With the current settings, no group shows a statistically significant difference in approval odds. That does not prove there is no difference.")
    else:
        for group, row in sig_results.iterrows():
            or_val   = row["Approval Odds"]
            grp_type = row["Type"]
            baseline = baseline_map.get(grp_type, "the baseline group")
            prob     = group_probs.get(group, None)
            if or_val < 1:
                pct = round((1 - or_val) * 100)
                prob_str = f" Their estimated approval probability is **{prob:.1%}**." if prob else ""
                st.error(f"**{group}** applicants had about **{pct}% lower odds** of getting approved compared to **{baseline}** applicants.{prob_str}")
            else:
                pct = round((or_val - 1) * 100)
                prob_str = f" Their estimated approval probability is **{prob:.1%}**." if prob else ""
                st.success(f"**{group}** applicants had about **{pct}% higher odds** of getting approved compared to **{baseline}** applicants.{prob_str}")

    st.markdown(f"""
    Comparing all groups to their baselines:  
    - **Ethnicity:** {eth_baseline_label}  
    - **Race:** {race_baseline_label}  
    - **Age:** 35-44  
    - **Gender:** Male  

    **Estimated approval probability for a typical baseline applicant: {baseline_prob:.1%}**
    """)


with chart2_area:
    # ══════════════════════════════════════════════════════════════════════════════
    # ── CHART 2: PREDICTED PROBABILITIES ─────────────────────────────────────────
    # ══════════════════════════════════════════════════════════════════════════════
    st.subheader("Chart 2 - Estimated Approval Probability")
    # Name the baseline for each kind of group that is checked
    baseline_names = ", ".join(baseline_map[t] for t in results_df["Type"].unique())
    st.markdown(f"Estimated probability of approval for a typical applicant with median financial characteristics. Baseline ({baseline_names}): **{baseline_prob:.1%}**")

    fig2, ax2 = plt.subplots(figsize=(fig_width, fig_height))

    # Bar lengths and colors, using the same color rules as Chart 1
    probs      = [group_probs.get(label, np.nan) for label in labels_ordered]
    bar_colors = []
    for var in demo_vars:
        is_sig    = pvalues[var] < 0.05
        demo_type = get_demo_type(var)
        bar_colors.append(type_colors[demo_type])

    bars = ax2.barh(range(len(demo_vars)), probs, color=bar_colors, height=0.6, zorder=2)
    # Striped bars are not statistically significant
    for bar, var in zip(bars, demo_vars):
        if pvalues[var] >= 0.05:
            bar.set(hatch="///", edgecolor=BACKGROUND)
    ax2.axvline(baseline_prob, color=BASELINE_COLOR, linestyle="--", linewidth=2,
                label=f"Baseline: {baseline_prob:.1%}")

    # Write the percentage at the end of each bar
    for i, prob in enumerate(probs):
        if not np.isnan(prob):
            ax2.text(prob + 0.005, i, f"{prob:.1%}", va='center', fontsize=11, zorder=4,
                     bbox=dict(facecolor=BACKGROUND, edgecolor='none', pad=1))

    ax2.set_yticks(range(len(demo_vars)))
    ax2.set_yticklabels(labels_ordered)
    ax2.set_xlabel("Estimated probability of approval")
    ax2.set_xlim(0, 1.15)
    ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax2.axvline(0.5, color=TEXT_COLOR, linestyle=':', linewidth=0.8, alpha=0.6)
    ax2.set_title("Estimated Approval Probability", fontweight='bold')
    ax2.legend(fontsize=8, loc="lower right")

    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()


    # ── Results table ─────────────────────────────────────────────────────────────
    with st.expander("See full results table"):
        # Rounded, readable copy of the results
        display_df = pd.DataFrame({
            "Type":              results_df["Type"],
            "Compared to":       results_df["Type"].map(baseline_map),
            "Odds Ratio":        results_df["Approval Odds"].round(3),
            "Est. Probability":  [f"{group_probs.get(g, np.nan):.1%}" for g in results_df.index],
            "p-value":           results_df["p-value"].round(4),
            "Statistically Significant?":       results_df["Significant"].map({True: "Yes", False: "No"}),
        })
        st.dataframe(
            display_df.style.apply(
                lambda row: [f"background-color: {PANEL_COLOR}; color: {TEXT_COLOR}; font-weight: bold"
                             if "Yes" in str(row["Statistically Significant?"]) else "" for _ in row],
                axis=1
            ),
            use_container_width=True
        )
        st.markdown(f"""
        - Applications analyzed: {result["nobs"]:,}
        - Factors held constant: {len(control_parts) + int(include_age_control and not selected_age_vars)}
        - Baseline approval probability: {baseline_prob:.1%}
        - Model found a stable answer: {'Yes' if converged else 'Not quite converged so interpret with caution'}
        """)


with chart3_area:
    # ══════════════════════════════════════════════════════════════════════════════
    # ── CHART 3: LENDER RAW APPROVAL RATES ───────────────────────────────────
    # ══════════════════════════════════════════════════════════════════════════════

    st.subheader("Chart 3 - Lenders with the Biggest Gaps")
    st.markdown(f"""
    Raw approval rate for **{focus_label}** applicants at each lender with 95% confidence intervals,  
    with the biggest gap from the comparison group first. This is the observed approval percentage — not model-based.
    """)

    if 'lei' not in df.columns:
        st.warning("LEI column not found in the dataset.")
    elif focus_df.empty:
        st.warning(f"No applications found for {focus_label} in the current dataset.")
    else:
        from scipy import stats as scipy_stats

        # Share of applications approved, with a 95% likely range around it
        def approval_rate_with_ci(x, alpha=0.05):
            n  = len(x)
            p  = x.mean()
            z  = scipy_stats.norm.ppf(1 - alpha / 2)
            se = np.sqrt(p * (1 - p) / n)
            return pd.Series({
                'approval_rate':  p,
                'ci_lower':       max(0, p - z * se),
                'ci_upper':       min(1, p + z * se),
                'n_applications': n,
            })

        # Raw approval rates by lender for focus group
        lender_stats = (
            focus_df.groupby('lei')[target_var]
            .apply(approval_rate_with_ci)
            .unstack()
            .reset_index()
        )
        # Skip lenders with too few applications to judge fairly
        lender_stats = lender_stats[lender_stats['n_applications'] >= min_applications]

        if lender_stats.empty:
            st.warning(f"No lenders have at least {min_applications} applications from {focus_label}. Try lowering the minimum applications slider.")
        else:
            # Keep the lenders with the lowest approval rates
            # The gap is how far the chosen group's rate is below the comparison group's rate.
            # Both groups need enough applications, or the gap means very little.
            base_rates = comp_df.groupby('lei')[target_var].agg(['mean', 'size'])
            base_rates = base_rates[base_rates['size'] >= min_applications]['mean']
            lender_stats['gap'] = lender_stats['lei'].map(base_rates) - lender_stats['approval_rate']
            bottom_lenders = lender_stats[lender_stats['gap'] > 0].nlargest(top_n_lenders, 'gap')

            # Add institution names
            if panel_df is not None:
                bottom_lenders = bottom_lenders.merge(panel_df, on='lei', how='left')
                bottom_lenders['institution'] = bottom_lenders.get('respondent_name', bottom_lenders['lei']).fillna(bottom_lenders['lei'])
            else:
                bottom_lenders['institution'] = bottom_lenders['lei']

            # Comparison group raw approval rates
            if show_comparison and not comp_df.empty:
                comp_lender_stats = (
                    comp_df.groupby('lei')[target_var]
                    .apply(approval_rate_with_ci)
                    .unstack()
                    .reset_index()
                )
                comp_lender_stats = comp_lender_stats.rename(columns={
                    'approval_rate':  'comp_approval_rate',
                    'ci_lower':       'comp_ci_lower',
                    'ci_upper':       'comp_ci_upper',
                    'n_applications': 'comp_n',
                })
                bottom_lenders = bottom_lenders.merge(
                    comp_lender_stats[['lei', 'comp_approval_rate', 'comp_ci_lower', 'comp_ci_upper', 'comp_n']],
                    on='lei', how='left'
                )

            # Plotly draws from the bottom up, so this puts the biggest gap at the top
            bottom_lenders = bottom_lenders.sort_values('gap', ascending=True)

            lender_height_px = max(300, len(bottom_lenders) * 40 + 100)
            # Blue bars: the chosen group. Orange diamonds: the comparison group.
            fig3 = go.Figure()

            fig3.add_trace(go.Bar(
                x=bottom_lenders['approval_rate'],
                y=bottom_lenders['institution'],
                orientation='h',
                name=focus_label,
                marker_color=GROUP_COLOR,
                error_x=dict(
                    type='data',
                    symmetric=False,
                    array=(bottom_lenders['ci_upper'] - bottom_lenders['approval_rate']).clip(lower=0),
                    arrayminus=(bottom_lenders['approval_rate'] - bottom_lenders['ci_lower']).clip(lower=0),
                    color=GROUP_RANGE_COLOR,
                    thickness=2,
                    width=4,
                ),
                customdata=np.stack([
                    bottom_lenders['institution'],
                    bottom_lenders['approval_rate'].apply(lambda x: f"{x:.1%}"),
                    bottom_lenders['n_applications'].astype(int),
                    bottom_lenders['ci_lower'].apply(lambda x: f"{x:.1%}"),
                    bottom_lenders['ci_upper'].apply(lambda x: f"{x:.1%}"),
                ], axis=-1),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    f"Group: {focus_label}<br>"
                    "Approval Rate: %{customdata[1]}<br>"
                    "95% CI: %{customdata[3]} – %{customdata[4]}<br>"
                    "Applications: %{customdata[2]:,}<br>"
                    "<extra></extra>"
                )
            ))

            if show_comparison and 'comp_approval_rate' in bottom_lenders.columns:
                comp_n_col = bottom_lenders['comp_n'].astype(int) if 'comp_n' in bottom_lenders.columns else [0] * len(bottom_lenders)
                gap = bottom_lenders['comp_approval_rate'] - bottom_lenders['approval_rate']
                fig3.add_trace(go.Scatter(
                    x=bottom_lenders['comp_approval_rate'],
                    y=bottom_lenders['institution'],
                    mode='markers',
                    name=f"{comparison_label} (comparison)",
                    marker=dict(color=BASELINE_COLOR, size=11, symbol='diamond', line=dict(width=2, color=BACKGROUND)),
                    error_x=dict(
                        type='data',
                        symmetric=False,
                        array=(bottom_lenders['comp_ci_upper'] - bottom_lenders['comp_approval_rate']).clip(lower=0),
                        arrayminus=(bottom_lenders['comp_approval_rate'] - bottom_lenders['comp_ci_lower']).clip(lower=0),
                        color=BASELINE_RANGE_COLOR,
                        thickness=2,
                        width=4,
                    ),
                    customdata=np.stack([
                        bottom_lenders['institution'],
                        bottom_lenders['comp_approval_rate'].apply(lambda x: f"{x:.1%}" if pd.notna(x) else "N/A"),
                        comp_n_col,
                        bottom_lenders['approval_rate'].apply(lambda x: f"{x:.1%}"),
                        gap.apply(lambda x: f"+{x:.1%}" if x > 0 else f"{x:.1%}"),
                        bottom_lenders['comp_ci_lower'].apply(lambda x: f"{x:.1%}" if pd.notna(x) else "N/A"),
                        bottom_lenders['comp_ci_upper'].apply(lambda x: f"{x:.1%}" if pd.notna(x) else "N/A"),
                    ], axis=-1),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        f"Group: {comparison_label}<br>"
                        "Approval Rate: %{customdata[1]}<br>"
                        "95% CI: %{customdata[5]} – %{customdata[6]}<br>"
                        "Applications: %{customdata[2]:,}<br>"
                        "───────────────<br>"
                        f"{focus_label}: %{{customdata[3]}}<br>"
                        "Gap (baseline minus group): %{customdata[4]}<br>"
                        "<extra></extra>"
                    )
                ))



            fig3.add_vline(x=0.5, line_dash="dot", line_color=TEXT_COLOR, opacity=0.6)
            fig3.update_layout(
                title=dict(
                    text=f"Lenders with the biggest gap between {comparison_label} and {focus_label}<br>"
                         f"<sup>(minimum {min_applications:,} applications from both groups | top {len(bottom_lenders)} | 95% CI shown)</sup>",
                    font=dict(size=14, color=TEXT_COLOR)
                ),
                xaxis=dict(title="Raw approval rate (% of applications approved)", tickformat=".0%", range=[0, 1.15],
                           tickfont=dict(color=TEXT_COLOR), title_font=dict(color=TEXT_COLOR)),
                yaxis=dict(title="", tickfont=dict(color=TEXT_COLOR)),
                height=lender_height_px,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color=TEXT_COLOR)),
                hoverlabel=dict(bgcolor=PANEL_COLOR, font_color=TEXT_COLOR, font_size=14, bordercolor=TEXT_COLOR),
                bargap=0.3,
                paper_bgcolor=BACKGROUND,
                plot_bgcolor=BACKGROUND,
                font=dict(color=TEXT_COLOR),
            )
            st.plotly_chart(fig3, use_container_width=True)

            overall_rate = focus_df[target_var].mean()
            st.markdown(f"""
            **Overall raw approval rate for {focus_label} across all lenders:** {overall_rate:.1%}  
            **Lowest in this list:** {bottom_lenders['approval_rate'].min():.1%} — {bottom_lenders.loc[bottom_lenders['approval_rate'].idxmin(), 'institution']}  
            **Highest in this list:** {bottom_lenders['approval_rate'].max():.1%} — {bottom_lenders.loc[bottom_lenders['approval_rate'].idxmax(), 'institution']}
            """)

            download_df = bottom_lenders[['lei', 'institution', 'approval_rate', 'n_applications']].copy()
            download_df.columns = ['LEI', 'Institution', 'Approval Rate', 'Applications']
            download_df['Approval Rate'] = download_df['Approval Rate'].apply(lambda x: f"{x:.1%}")

            st.download_button(
                label="Download lender data as CSV",
                data=download_df.to_csv(index=False),
                file_name=f"lender_approval_rate_{focus_label.replace(' ', '_')}.csv",
                mime="text/csv"
            )


with chart4_area:
    # ══════════════════════════════════════════════════════════════════════════════
    # ── CHART 4: AUS RAW APPROVAL RATES ─────────────────────────────────────
    # ══════════════════════════════════════════════════════════════════════════════
    st.subheader("Chart 4 - Automated Underwriting Systems: Raw Approval Rates")
    st.markdown(f"""
    Raw approval rate for **{focus_label}** applicants processed through each automated 
    underwriting system, with the biggest gap first. This is the observed approval 
    percentage — not model-based.
    """)

    aus_cols = [c for c in ['aus-1', 'aus-2', 'aus-3', 'aus-4', 'aus-5'] if c in df.columns]

    if not aus_cols:
        st.warning("No AUS columns found in the dataset.")
    elif focus_df.empty:
        st.warning(f"No applications found for {focus_label}.")
    else:
        # Melt AUS columns for focus group — raw outcome only
        aus_melted = focus_df[[target_var] + aus_cols].melt(
            id_vars=[target_var],
            value_vars=aus_cols,
            var_name='aus_col',
            value_name='aus_code'
        )
        aus_melted = aus_melted.dropna(subset=['aus_code'])
        aus_melted['aus_code'] = pd.to_numeric(aus_melted['aus_code'], errors='coerce')
        # Codes 6 and 1111 mean "not applicable" or "exempt", so leave them out
        aus_melted = aus_melted[~aus_melted['aus_code'].isin([6, 1111])]
        aus_melted = aus_melted.dropna(subset=['aus_code'])
        aus_melted['aus_code'] = aus_melted['aus_code'].astype(int)

        if aus_melted.empty:
            st.warning("No valid AUS data found for this group.")
        else:
            from scipy import stats as scipy_stats

            # Same calculation as the lender chart
            def aus_approval_rate_with_ci(x, alpha=0.05):
                n  = len(x)
                p  = x.mean()
                z  = scipy_stats.norm.ppf(1 - alpha / 2)
                se = np.sqrt(p * (1 - p) / n)
                return pd.Series({
                    'approval_rate':  p,
                    'ci_lower':       max(0, p - z * se),
                    'ci_upper':       min(1, p + z * se),
                    'n_applications': n,
                })

            # Raw approval rates by AUS
            aus_stats = (
                aus_melted.groupby('aus_code')[target_var]
                .apply(aus_approval_rate_with_ci)
                .unstack()
                .reset_index()
            )
            aus_stats['aus_name'] = aus_stats['aus_code'].map(aus_labels).fillna(aus_stats['aus_code'].astype(str))
            # Skip systems with too few applications to judge fairly
            aus_stats = aus_stats[aus_stats['n_applications'] >= aus_min]

            if aus_stats.empty:
                st.warning(f"No AUS systems have at least {aus_min} applications from {focus_label}. Try lowering the minimum.")
            else:
                # Comparison group raw approval rates by AUS
                if show_comparison and not comp_df.empty:
                    aus_comp_melted = comp_df[[target_var] + aus_cols].melt(
                        id_vars=[target_var],
                        value_vars=aus_cols,
                        var_name='aus_col',
                        value_name='aus_code'
                    )
                    aus_comp_melted = aus_comp_melted.dropna(subset=['aus_code'])
                    aus_comp_melted['aus_code'] = pd.to_numeric(aus_comp_melted['aus_code'], errors='coerce')
                    aus_comp_melted = aus_comp_melted[~aus_comp_melted['aus_code'].isin([6, 1111])]
                    aus_comp_melted = aus_comp_melted.dropna(subset=['aus_code'])
                    aus_comp_melted['aus_code'] = aus_comp_melted['aus_code'].astype(int)

                    aus_comp_stats = (
                        aus_comp_melted.groupby('aus_code')[target_var]
                        .apply(aus_approval_rate_with_ci)
                        .unstack()
                        .reset_index()
                    )
                    aus_comp_stats = aus_comp_stats.rename(columns={
                        'approval_rate':  'comp_approval_rate',
                        'ci_lower':       'comp_ci_lower',
                        'ci_upper':       'comp_ci_upper',
                        'n_applications': 'comp_n',
                    })
                    aus_stats = aus_stats.merge(
                        aus_comp_stats[['aus_code', 'comp_approval_rate', 'comp_ci_lower', 'comp_ci_upper', 'comp_n']],
                        on='aus_code', how='left'
                    )

                # Plotly draws from the bottom up, so this puts the biggest gap at the top
                if 'comp_approval_rate' in aus_stats.columns:
                    aus_stats['gap'] = aus_stats['comp_approval_rate'] - aus_stats['approval_rate']
                    aus_stats = aus_stats.sort_values('gap', ascending=True)
                else:
                    aus_stats = aus_stats.sort_values('approval_rate', ascending=False)

                aus_height_px = max(250, len(aus_stats) * 60 + 100)
                # Blue bars: the chosen group. Orange diamonds: the comparison group.
                fig4 = go.Figure()

                fig4.add_trace(go.Bar(
                    x=aus_stats['approval_rate'],
                    y=aus_stats['aus_name'],
                    orientation='h',
                    name=focus_label,
                    marker_color=GROUP_COLOR,
                    error_x=dict(
                        type='data',
                        symmetric=False,
                        array=(aus_stats['ci_upper'] - aus_stats['approval_rate']).clip(lower=0),
                        arrayminus=(aus_stats['approval_rate'] - aus_stats['ci_lower']).clip(lower=0),
                        color=GROUP_RANGE_COLOR,
                        thickness=2,
                        width=4,
                    ),
                    customdata=np.stack([
                        aus_stats['aus_name'],
                        aus_stats['approval_rate'].apply(lambda x: f"{x:.1%}"),
                        aus_stats['n_applications'].astype(int),
                        aus_stats['ci_lower'].apply(lambda x: f"{x:.1%}"),
                        aus_stats['ci_upper'].apply(lambda x: f"{x:.1%}"),
                    ], axis=-1),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        f"Group: {focus_label}<br>"
                        "Approval Rate: %{customdata[1]}<br>"
                        "95% CI: %{customdata[3]} – %{customdata[4]}<br>"
                        "Applications: %{customdata[2]:,}<br>"
                        "<extra></extra>"
                    )
                ))

            
                if show_comparison and 'comp_approval_rate' in aus_stats.columns:
                    aus_comp_n = aus_stats['comp_n'].astype(int) if 'comp_n' in aus_stats.columns else [0] * len(aus_stats)
                    aus_gap = aus_stats['comp_approval_rate'] - aus_stats['approval_rate']
                    fig4.add_trace(go.Scatter(
                        x=aus_stats['comp_approval_rate'],
                        y=aus_stats['aus_name'],
                        mode='markers',
                        name=f"{comparison_label} (comparison)",
                        marker=dict(color=BASELINE_COLOR, size=11, symbol='diamond', line=dict(width=2, color=BACKGROUND)),
                        error_x=dict(
                            type='data',
                            symmetric=False,
                            array=(aus_stats['comp_ci_upper'] - aus_stats['comp_approval_rate']).clip(lower=0),
                            arrayminus=(aus_stats['comp_approval_rate'] - aus_stats['comp_ci_lower']).clip(lower=0),
                            color=BASELINE_RANGE_COLOR,
                            thickness=2,
                            width=4,
                        ),
                        customdata=np.stack([
                            aus_stats['aus_name'],
                            aus_stats['comp_approval_rate'].apply(lambda x: f"{x:.1%}" if pd.notna(x) else "N/A"),
                            aus_comp_n,
                            aus_stats['approval_rate'].apply(lambda x: f"{x:.1%}"),
                            aus_gap.apply(lambda x: f"+{x:.1%}" if x > 0 else f"{x:.1%}"),
                            aus_stats['comp_ci_lower'].apply(lambda x: f"{x:.1%}" if pd.notna(x) else "N/A"),
                            aus_stats['comp_ci_upper'].apply(lambda x: f"{x:.1%}" if pd.notna(x) else "N/A"),
                        ], axis=-1),
                        hovertemplate=(
                            "<b>%{customdata[0]}</b><br>"
                            f"Group: {comparison_label}<br>"
                            "Approval Rate: %{customdata[1]}<br>"
                            "95% CI: %{customdata[5]} – %{customdata[6]}<br>"
                            "Applications: %{customdata[2]:,}<br>"
                            "───────────────<br>"
                            f"{focus_label}: %{{customdata[3]}}<br>"
                            "Gap (baseline minus group): %{customdata[4]}<br>"
                            "<extra></extra>"
                        )
                    ))
            

                fig4.update_layout(
                    title=dict(
                        text=f"AUS — Raw Approval Rate for {focus_label}<br>"
                             f"<sup>(minimum {aus_min} applications | biggest gap first | 95% CI shown)</sup>",
                        font=dict(size=14, color=TEXT_COLOR)
                    ),
                    xaxis=dict(title="Raw approval rate (% of applications approved)", tickformat=".0%", range=[0, 1.15],
                               tickfont=dict(color=TEXT_COLOR), title_font=dict(color=TEXT_COLOR)),
                    yaxis=dict(title="", tickfont=dict(color=TEXT_COLOR)),
                    height=aus_height_px,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color=TEXT_COLOR)),
                    hoverlabel=dict(bgcolor=PANEL_COLOR, font_color=TEXT_COLOR, font_size=14, bordercolor=TEXT_COLOR),
                    bargap=0.3,
                    paper_bgcolor=BACKGROUND,
                    plot_bgcolor=BACKGROUND,
                    font=dict(color=TEXT_COLOR),
                )
                st.plotly_chart(fig4, use_container_width=True)

                best_aus  = aus_stats.loc[aus_stats['approval_rate'].idxmax()]
                worst_aus = aus_stats.loc[aus_stats['approval_rate'].idxmin()]
                st.markdown(f"""
                **Highest approval rate:** {best_aus['approval_rate']:.1%} — {best_aus['aus_name']} (n={int(best_aus['n_applications']):,})  
                **Lowest approval rate:** {worst_aus['approval_rate']:.1%} — {worst_aus['aus_name']} (n={int(worst_aus['n_applications']):,})
                """)

                aus_download = aus_stats[['aus_name', 'approval_rate', 'n_applications']].copy()
                aus_download.columns = ['AUS System', 'Approval Rate', 'Applications']
                aus_download['Approval Rate'] = aus_download['Approval Rate'].apply(lambda x: f"{x:.1%}")
                st.download_button(
                    label="Download AUS data as CSV",
                    data=aus_download.to_csv(index=False),
                    file_name=f"aus_approval_rate_{focus_label.replace(' ', '_')}.csv",
                    mime="text/csv"
                )
