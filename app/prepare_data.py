"""
Builds the app's data file from the raw HMDA files, using SQL.
Run it from the project folder:  python app/prepare_data.py
Then run build_presets.py so the saved results match the new data.
"""
import os

import duckdb

from presets import DATA_FILE

# The raw files in order. The 2024 file uses a newer, smaller area code (12054).
RAW_FILES = {
    2020: "data/msamd_12060_2020.csv",
    2021: "data/msamd_12060_2021.csv",
    2022: "data/msamd_12060_2022.csv",
    2023: "data/msamd_12060_2023.csv",
    2024: "data/msamd_12054_2024.csv",
}

# ── Who to keep ───────────────────────────────────────────────────────────────
# Each step is (short name, SQL test). An application must pass every one.
KEEP_RULES = [
    # 1 = loan made, 3 = denied
    ("decision", "action_taken in ('1', '3')"),
    # Scoring models 1-8. This leaves out 9 (not applicable), 1111 (exempt), and newer models.
    ("credit score type", "applicant_credit_score_type in ('1', '2', '3', '4', '5', '6', '7', '8')"),
    # Leave out lenders that are exempt from reporting. Code 9 (not applicable) is kept because
    # it is often used when one score covers both people on a joint application.
    ("co-applicant score type", "\"co-applicant_credit_score_type\" <> '1111'"),
    # 8888 means no age was given
    ("age", "applicant_age <> '8888'"),
    # 3 = not provided, 4 = not applicable
    ("ethnicity", "coalesce(try_cast(\"applicant_ethnicity-1\" as double), 0) not in (3, 4)"),
    # 1 = male, 2 = female, 6 = selected both
    ("gender", "applicant_sex in ('1', '2', '6')"),
]

# ── Columns that hold lists of codes ──────────────────────────────────────────
# HMDA spreads a list over several columns, such as applicant_race-1 to applicant_race-5.
# For each possible code we make one new column, such as ar_values_3 for Black or African American.
CODE_LISTS = {
    "aus": (["aus-%d" % i for i in range(1, 6)], [1, 2, 3, 4, 5, 6, 7, 1111]),
    "ae":  (["applicant_ethnicity-%d" % i for i in range(1, 6)], [1, 2, 3, 4, 11, 12, 13, 14]),
    "cae": (["co-applicant_ethnicity-%d" % i for i in range(1, 6)], [1, 2, 3, 4, 5, 11, 12, 13, 14]),
    "ar":  (["applicant_race-%d" % i for i in range(1, 6)],
            [1, 2, 3, 4, 5, 6, 7, 21, 22, 23, 24, 25, 26, 27, 41, 42, 43, 44]),
    "car": (["co-applicant_race-%d" % i for i in range(1, 6)],
            [1, 2, 3, 4, 5, 6, 7, 8, 21, 22, 23, 24, 25, 26, 27, 41, 42, 43, 44]),
    "dr":  (["denial_reason-%d" % i for i in range(1, 5)], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1111]),
}
HISPANIC_CODES = [1, 11, 12, 13, 14]

# Columns that stay as text because they hold ranges or ID codes. The rest become numbers,
# and words such as "Exempt" in a number column become blank.
TEXT_COLUMNS = {
    "lei", "state_code", "conforming_loan_limit", "derived_loan_product_type", "derived_dwelling_category",
    "derived_ethnicity", "derived_race", "derived_sex", "debt_to_income_ratio", "total_units",
    "applicant_age", "co-applicant_age", "co-applicant_age_above_62", "multifamily_affordable_units",
    "total_loan_costs", "total_points_and_fees", "origination_charges", "discount_points", "lender_credits",
    "loan_term", "prepayment_penalty_term", "intro_rate_period",
}


def has_code(columns, code):
    """SQL that counts how many of these columns hold the code."""
    return " + ".join(f'coalesce((try_cast("{c}" as double) = {code})::int, 0)' for c in columns)


def build(out_file, keep_rules=KEEP_RULES, memory="2GB"):
    """Read the raw files, apply the rules, add the new columns, and save one file."""
    con = duckdb.connect()
    con.execute(f"set memory_limit = '{memory}'; set threads = 4")

    # Number every raw row across all years, so each application has its own ID
    pieces, start = [], 0
    for year, path in RAW_FILES.items():
        source = f"read_csv('{path}', header = true, all_varchar = true, nullstr = ['', 'NA'])"
        pieces.append(f"select *, {year} as year, row_number() over () - 1 + {start} as unique_id from {source}")
        start += con.execute(f"select count(*) from {source}").fetchone()[0]
    all_rows = " union all ".join(f"({p})" for p in pieces)
    print(f"Raw records: {start:,}")

    # Turn the original columns into numbers or leave them as text
    raw_columns = [c[0] for c in con.execute(f"describe select * from {source}").fetchall()]
    columns = []
    for c in raw_columns:
        # This one is renamed so it is easier to use
        name = "open_end_line_of_credit" if c == "open-end_line_of_credit" else c
        if c == "applicant_age_above_62":
            columns.append(f"case \"{c}\" when 'Yes' then 1 when 'No' then 0 end as \"{name}\"")
        elif c in TEXT_COLUMNS:
            columns.append(f'"{c}" as "{name}"')
        else:
            columns.append(f'try_cast("{c}" as double) as "{name}"')

    # New columns
    columns += [
        "year", "unique_id",
        # The outcome: 1 = loan made, 0 = denied
        "(action_taken = '1')::int as approved_originated_or_denied",
        "try_cast(ffiec_msa_md_median_family_income as double) / 1000 as ffiec_msa_md_median_family_income_scaled",
        "try_cast(loan_amount as double) / 1000 as loan_amount_scaled",
        "try_cast(property_value as double) / 1000 as property_value_scaled",
    ]
    for short, (sources, codes) in CODE_LISTS.items():
        columns += [f"({has_code(sources, code)}) as {short}_values_{code}" for code in codes]

    hispanic = " or ".join(f"ae_values_{code} > 0" for code in HISPANIC_CODES)
    query = f"""
        select *,
               ({hispanic})::int      as is_hispanic,
               (not ({hispanic}))::int as not_hispanic,
               case when {hispanic} then 'Hispanic' else 'Not Hispanic' end as ethnicity_group,
               applicant_sex           as gender,
               -- HMDA uses code 5 for "no co-applicant"
               ("co-applicant_sex" <> 5)::int as has_co_applicant
        from (select {", ".join(columns)} from ({all_rows})
              where {" and ".join(rule for _, rule in keep_rules)})
    """
    con.execute(f"copy ({query}) to '{out_file}' (format parquet, compression zstd)")
    print(f"Saved {con.execute(f'''select count(*) from '{out_file}' ''').fetchone()[0]:,} applications")
    con.close()


if __name__ == "__main__":
    # Build beside the old file first, so a failure never leaves a broken data file
    build(DATA_FILE + ".new")
    os.replace(DATA_FILE + ".new", DATA_FILE)
