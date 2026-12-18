"""
Runs the regression for every preset once and saves the results.
Run it from the project folder:  python app/build_presets.py
Run it again only when the data or the choices in presets.py change.
"""
import os
# Limit how much of the computer each model uses. This must come before numpy loads.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")

import time
from concurrent.futures import ProcessPoolExecutor

import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm

from presets import (DATA_FILE, RESULTS_FILE, TARGET,
                     LOAN_PRESETS, CONTROL_PRESETS, GROUP_PRESETS)

# A group needs this many applications, and this many approvals and denials,
# before we report a number for it
MIN_APPLICATIONS = 100
MIN_EACH_OUTCOME = 10


def load_loans(loan_filter):
    """Use SQL to load only the rows and columns the models need."""
    # The control set with the most factors contains every column we need
    biggest = max(CONTROL_PRESETS.values(), key=lambda c: len(c["categories"]))
    columns = [f"{TARGET}::int as outcome"] + biggest["amounts"] + biggest["categories"]
    # Add one true/false column per group, named "group set|group"
    for set_name, group_set in GROUP_PRESETS.items():
        base_name, base_rule = group_set["baseline"]
        rules = {base_name: base_rule, **group_set["groups"]}
        columns += [f'coalesce({rule}, false) as "{set_name}|{name}"' for name, rule in rules.items()]
    df = duckdb.sql(f"select {', '.join(columns)} from '{DATA_FILE}' where {loan_filter}").df()

    # Use the same applications for every control set, so that results differ because
    # of what is held constant and not because different people are included
    df = df.dropna().reset_index(drop=True)

    # A few typing errors are enormous (one loan-to-value ratio is over 33 million percent)
    # and would drown out everyone else. Pull the top and bottom 1% in to the nearest
    # normal value. Then measure from the middle value, so 0 means "typical".
    for col in biggest["amounts"]:
        values = df[col].astype(float)
        values = values.clip(values.quantile(0.01), values.quantile(0.99))
        df[col] = (values - values.median()) / values.std()
    return df


def enough_data(outcome):
    """True when a group is big enough, and has enough approvals and denials."""
    approved = outcome.sum()
    return (len(outcome) >= MIN_APPLICATIONS
            and approved >= MIN_EACH_OUTCOME
            and len(outcome) - approved >= MIN_EACH_OUTCOME)


def control_columns(df, controls, group_set_name):
    """Turn the factors we hold constant into columns the model can use."""
    parts = [df[controls["amounts"]]]
    for col in controls["categories"]:
        # Age can not be held constant while we are comparing ages
        if col == "applicant_age" and group_set_name == "Age":
            continue
        # One 1/0 column per category. The most common category is left out,
        # which makes it the "typical" one that the others are measured from.
        dummies = pd.get_dummies(df[col].astype(str), prefix=col, dtype=float)
        dummies = dummies.drop(columns=f"{col}_{df[col].astype(str).mode()[0]}")
        # Very rare categories can not be measured, so they count as typical
        keep = [c for c in dummies if enough_data(df.loc[dummies[c] == 1, "outcome"])]
        parts.append(dummies[keep])
    return pd.concat(parts, axis=1)


def fit_one(df, loan_name, control_name, set_name):
    """Run one regression and return one result row per group."""
    group_set = GROUP_PRESETS[set_name]
    base_name = group_set["baseline"][0]
    in_base   = df[f"{set_name}|{base_name}"]

    # Keep the groups that are big enough to measure
    flags    = {g: df[f"{set_name}|{g}"] for g in group_set["groups"]}
    measured = [g for g in flags if enough_data(df.loc[flags[g], "outcome"])]

    X = pd.DataFrame({g: flags[g].astype(float) for g in measured}, index=df.index)
    # Anyone in neither the comparison group nor a measured group gets a separate column,
    # so the comparison group contains only the people its label says it does
    everyone_else = ~in_base & ~X.astype(bool).any(axis=1)
    if enough_data(df.loc[everyone_else, "outcome"]):
        X["everyone else"] = everyone_else.astype(float)
        use = pd.Series(True, index=df.index)
    else:
        use = ~everyone_else          # too few to measure, so leave them out
    X = pd.concat([X, control_columns(df, CONTROL_PRESETS[control_name], set_name)], axis=1)
    X.insert(0, "const", 1.0)

    result = sm.Logit(df.loc[use, "outcome"].astype(float), X[use]).fit(disp=0, maxiter=100)
    cov    = result.cov_params()

    def chance(log_odds):
        """Turn log odds into a probability between 0 and 1."""
        return 1 / (1 + np.exp(-log_odds))

    # "const" is the typical applicant in the comparison group, because every other
    # column is 0 for them
    const = result.params["const"]
    rows  = []
    for name in [base_name] + list(flags):
        members = in_base if name == base_name else flags[name]
        row = {
            "loans": loan_name, "held_constant": control_name, "group_set": set_name,
            "group_name": name, "is_baseline": name == base_name,
            "applications": int(members.sum()),
            "actual_rate": df.loc[members, "outcome"].mean(),
            "model_applications": int(result.nobs),
            "converged": bool(result.mle_retvals["converged"]),
        }
        if name == base_name:
            se = np.sqrt(cov.loc["const", "const"])
            row.update(odds_ratio=1.0, probability=chance(const),
                       prob_low=chance(const - 1.96 * se), prob_high=chance(const + 1.96 * se))
        elif name in measured:
            low, high = result.conf_int().loc[name]
            total = const + result.params[name]
            se = np.sqrt(cov.loc["const", "const"] + cov.loc[name, name] + 2 * cov.loc["const", name])
            row.update(odds_ratio=np.exp(result.params[name]), odds_low=np.exp(low), odds_high=np.exp(high),
                       p_value=result.pvalues[name], probability=chance(total),
                       prob_low=chance(total - 1.96 * se), prob_high=chance(total + 1.96 * se))
        # Groups that are too small keep blank results, and the app says so
        rows.append(row)
    return rows


def run_loan_preset(loan_name):
    """Run every combination of controls and groups for one loan preset."""
    start = time.time()
    df    = load_loans(LOAN_PRESETS[loan_name])
    rows  = []
    for control_name in CONTROL_PRESETS:
        for set_name in GROUP_PRESETS:
            rows += fit_one(df, loan_name, control_name, set_name)
    print(f"{loan_name}: {len(df):,} applications, {time.time() - start:.0f} seconds", flush=True)
    return rows


# Windows needs this check before a script can start helper processes
if __name__ == "__main__":
    # Two at a time keeps memory use reasonable
    with ProcessPoolExecutor(max_workers=2) as pool:
        all_rows = [row for rows in pool.map(run_loan_preset, LOAN_PRESETS) for row in rows]
    results = pd.DataFrame(all_rows)
    duckdb.sql(f"copy results to '{RESULTS_FILE}' (format parquet)")

    models = len(LOAN_PRESETS) * len(CONTROL_PRESETS) * len(GROUP_PRESETS)
    print(f"Saved {len(results):,} rows from {models} models to {RESULTS_FILE}")
    print("Models that did not settle on an answer:", int((~results["converged"]).sum()))
