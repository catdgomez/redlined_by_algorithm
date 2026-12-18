"""
Turns the official lists of mortgage lenders into one file of names for the app.
Run it from the project folder:  python app/prepare_lender_names.py

The lists come from the public HMDA website run by the FFIEC and CFPB. There is one for each
year of data, for the same area as that year's data. To get them again, open each address in a
browser and save the page as data/lenders/lenders_YEAR.json:
  2020-2023:  https://ffiec.cfpb.gov/v2/data-browser-api/view/filers?years=YEAR&msamds=12060
  2024:       https://ffiec.cfpb.gov/v2/data-browser-api/view/filers?years=2024&msamds=12054
"""
import json

import duckdb
import pandas as pd

from prepare_data import RAW_FILES
from presets import LENDER_FILE

if __name__ == "__main__":
    # Read one list for every year in the data, and make sure each is for the right year
    yearly = []
    for year in RAW_FILES:
        with open(f"data/lenders/lenders_{year}.json", encoding="utf-8") as file:
            one_year = pd.DataFrame(json.load(file)["institutions"])
        assert set(one_year["period"]) == {year}, f"The {year} file holds a different year"
        yearly.append(one_year)
    lenders = pd.concat(yearly, ignore_index=True)

    # Check each year's list against that year's raw data: the same lenders, with the same
    # number of records
    for year, path in RAW_FILES.items():
        raw = duckdb.sql(f"select lei, count(*) as records from read_csv('{path}', header = true, "
                         "all_varchar = true) group by lei").df()
        both = raw.merge(lenders[lenders["period"] == year], on="lei", how="outer", indicator=True)
        matched = both[both["_merge"] == "both"]
        print(f"{year}: {len(raw)} lenders in the data, {len(matched)} on the official list, "
              f"{int((both['_merge'] == 'left_only').sum())} missing, "
              f"{int((both['_merge'] == 'right_only').sum())} extra, "
              f"{int((matched['records'] != matched['count']).sum())} with different record counts")

    lenders["name"] = lenders["name"].str.split().str.join(" ")     # remove extra spaces
    renamed = lenders.assign(name=lenders["name"].str.lower()).groupby("lei")["name"].nunique().gt(1).sum()

    # Some lenders changed their name between 2020 and 2024, so keep the most recent one
    lenders = lenders.sort_values("period").drop_duplicates("lei", keep="last")

    # A few different lenders share a name. Add the end of the ID code to those,
    # so the charts don't combine two lenders into one bar.
    shared = lenders["name"].str.lower().duplicated(keep=False)
    lenders.loc[shared, "name"] += " (ID ending " + lenders["lei"].str[-4:] + ")"

    lenders[["lei", "name"]].sort_values("name").to_csv(LENDER_FILE, index=False)
    print(f"Saved {len(lenders):,} names. {renamed} lenders changed how their name is written, "
          f"and {int(shared.sum())} share a name with another lender.")
