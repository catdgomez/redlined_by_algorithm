"""
The preset choices, shared by build_presets.py (which runs the models)
and redlined_by_algorithm.py (which shows the results).
To add or remove a preset, edit it here and run build_presets.py again.
"""

# The data file, with every HMDA column, and the saved model results
DATA_FILE    = "app/hmda_all_nf.parquet"
RESULTS_FILE = "app/preset_results.parquet"

# The official name for each lender ID code, saved by prepare_lender_names.py
LENDER_FILE  = "app/lender_names.csv"

# The outcome: 1 = the loan was made, 0 = the application was denied
TARGET = "approved_originated_or_denied"

# ── Which loans to include ────────────────────────────────────────────────────
# Each name is what the user sees. Each value is the SQL filter it stands for.
# HMDA codes used here:
#   loan_purpose: 1 = home purchase, 2 = home improvement, 31 = refinance, 32 = cash-out refinance
#   occupancy_type 1 = main home, lien_status 1 = first mortgage
#   loan_type: 1 = conventional, 2 = FHA, 3 = VA
#   For the yes/no columns, 1 = yes and 2 = no
MAIN_HOME = "loan_purpose = 1 and occupancy_type = 1 and lien_status = 1"

LOAN_PRESETS = {
    "All loans":                                        "true",
    "All loans except HELOCs":                          "open_end_line_of_credit = 2",
    "No HELOCs, reverse mortgages, or business loans":  "open_end_line_of_credit = 2 and reverse_mortgage = 2 and business_or_commercial_purpose = 2",
    "Home purchases":                                   "loan_purpose = 1",
    "Buying a main home, first mortgage":               MAIN_HOME,
    "Buying a main home, conventional loan":            MAIN_HOME + " and loan_type = 1",
    "Buying a main home, FHA loan":                     MAIN_HOME + " and loan_type = 2",
    "Buying a main home, VA loan":                      MAIN_HOME + " and loan_type = 3",
    "Refinancing, first mortgage":                      "loan_purpose in (31, 32) and lien_status = 1",
    "Home improvement":                                 "loan_purpose = 2",
}

# ── What to hold constant ─────────────────────────────────────────────────────
# "amounts" are numbers, such as income. "categories" are codes, such as loan type.
# has_co_applicant is 1 when two people applied together and 0 when one person applied alone.
CONTROL_PRESETS = {
    "Nothing (simple comparison)": {"amounts": [], "categories": []},
    "Money factors only": {
        "amounts":    ["income", "loan_to_value_ratio"],
        "categories": ["debt_to_income_ratio"],
    },
    "Money, loan, neighborhood, age, and co-applicant": {
        "amounts":    ["income", "loan_to_value_ratio", "tract_minority_population_percent"],
        "categories": ["debt_to_income_ratio", "loan_type", "loan_purpose", "lien_status",
                       "occupancy_type", "applicant_age", "has_co_applicant"],
    },
}

# ── Which groups to compare ───────────────────────────────────────────────────
# "baseline" is the comparison group. Each rule is a SQL test for who is in the group.
def any_of(columns):
    """SQL that is true when at least one of these 1/0 columns is 1."""
    return "(" + " or ".join(f"{c}::int = 1" for c in columns) + ")"

WHITE        = ("White", any_of(["ar_values_5"]))
NOT_HISPANIC = ("Not Hispanic or Latino", any_of(["ae_values_2"]))

GROUP_PRESETS = {
    "Race": {
        "baseline": WHITE,
        "groups": {
            "American Indian or Alaska Native": any_of(["ar_values_1"]),
            # Some people only marked a subgroup, such as Korean, so count those too
            "Asian": any_of(["ar_values_2"] + [f"ar_values_{n}" for n in range(21, 28)]),
            "Black or African American": any_of(["ar_values_3"]),
            "Native Hawaiian or Other Pacific Islander":
                any_of(["ar_values_4"] + [f"ar_values_{n}" for n in range(41, 45)]),
        },
    },
    "Asian subgroups": {
        "baseline": WHITE,
        "groups": {
            "Asian Indian": any_of(["ar_values_21"]),
            "Chinese":      any_of(["ar_values_22"]),
            "Filipino":     any_of(["ar_values_23"]),
            "Japanese":     any_of(["ar_values_24"]),
            "Korean":       any_of(["ar_values_25"]),
            "Vietnamese":   any_of(["ar_values_26"]),
            "Other Asian":  any_of(["ar_values_27"]),
        },
    },
    "Hispanic or Latino (combined)": {
        "baseline": NOT_HISPANIC,
        "groups": {"Hispanic or Latino": any_of(["is_hispanic"])},
    },
    "Hispanic or Latino subgroups": {
        "baseline": NOT_HISPANIC,
        "groups": {
            "Mexican":                  any_of(["ae_values_11"]),
            "Puerto Rican":             any_of(["ae_values_12"]),
            "Cuban":                    any_of(["ae_values_13"]),
            "Other Hispanic or Latino": any_of(["ae_values_14"]),
        },
    },
    "Age": {
        "baseline": ("35-44", "applicant_age = '35-44'"),
        "groups": {
            "Under 25": "applicant_age = '<25'",
            "25-34":    "applicant_age = '25-34'",
            "45-54":    "applicant_age = '45-54'",
            "55-64":    "applicant_age = '55-64'",
            "65-74":    "applicant_age = '65-74'",
            "Over 74":  "applicant_age = '>74'",
        },
    },
    "Gender": {
        "baseline": ("Male", "applicant_sex = 1"),
        "groups": {
            "Female": "applicant_sex = 2",
            "Selected both male and female": "applicant_sex = 6",
        },
    },
}
