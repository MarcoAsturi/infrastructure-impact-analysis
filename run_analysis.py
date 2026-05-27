import pandas as pd
import numpy as np
import os

data_dir = "dataset/"

# upload dataset
df_trans_inv = pd.read_csv(os.path.join(data_dir, "transport_investment.csv"), low_memory=False)
df_trans_acc = pd.read_csv(os.path.join(data_dir, "access_to_public_transport.csv"), low_memory=False)
df_ict = pd.read_csv(os.path.join(data_dir, "ICT_usage.csv"), low_memory=False)
df_gdp = pd.read_csv(os.path.join(data_dir, "GDP.csv"), low_memory=False)
df_trade = pd.read_csv(os.path.join(data_dir, "trade_in_value_added.csv"), low_memory=False)
df_demog = pd.read_csv(os.path.join(data_dir, "demography.csv"), low_memory=False)
df_mig = pd.read_csv(os.path.join(data_dir, "migration.csv"), low_memory=False)

def get_year(df):
    df_copy = df.copy()
    df_copy["YEAR"] = df_copy["TIME_PERIOD"].astype(str).str.extract(r'^(\d{4})')[0].astype(float)
    df_copy = df_copy.dropna(subset=["YEAR"])
    df_copy["YEAR"] = df_copy["YEAR"].astype(int)
    return df_copy

# independent variables
df_ti = get_year(df_trans_inv)
df_ti = df_ti[df_ti["MEASURE"] == "INV"]
pivoted_ti = df_ti.pivot_table(index=["REF_AREA", "YEAR"], columns="TRANSPORT_MODE", values="OBS_VALUE").reset_index()
cols_to_keep = [c for c in ["REF_AREA", "YEAR", "RAIL", "ROAD"] if c in pivoted_ti.columns]
ind_inv = pivoted_ti[cols_to_keep].rename(columns={"RAIL": "IND_INV_RAIL", "ROAD": "IND_INV_ROAD"})

df_acc = get_year(df_trans_acc)
df_acc = df_acc[df_acc["TRAVEL_TIME"] == "MN_LE15"]
ind_acc = df_acc.groupby(["REF_AREA", "YEAR"])["OBS_VALUE"].mean().reset_index().rename(columns={"OBS_VALUE": "IND_PT_ACCESS_15M"})

df_i = get_year(df_ict)
df_i = df_i[(df_i["MEASURE"] == "SUB") & (df_i["NETWORK_TYPE"] == "FBB") & (df_i["UNIT_MEASURE"] == "100HB")]
ind_ict = df_i.groupby(["REF_AREA", "YEAR"])["OBS_VALUE"].mean().reset_index().rename(columns={"OBS_VALUE": "IND_ICT_FIXED_BROADBAND"})

# dependent variables
df_g = get_year(df_gdp)
gdp_pc = df_g[df_g["MEASURE"] == "B1GQ_POP"].groupby(["REF_AREA", "YEAR"])["OBS_VALUE"].mean().reset_index().rename(columns={"OBS_VALUE": "DEP_GDP_PER_CAPITA"})
gdp_gr = df_g[df_g["MEASURE"] == "B1GQ_R_GR"].groupby(["REF_AREA", "YEAR"])["OBS_VALUE"].mean().reset_index().rename(columns={"OBS_VALUE": "DEP_GDP_GROWTH"})

df_tr = get_year(df_trade)
df_tr = df_tr.rename(columns={"VALUE_ADDED_SOURCE_AREA": "REF_AREA"})
df_tr = df_tr[df_tr["VALUE_ADDED_SOURCE_ACTIVITY"] == "_T"]
dep_trade = df_tr.groupby(["REF_AREA", "YEAR"])["OBS_VALUE"].mean().reset_index().rename(columns={"OBS_VALUE": "DEP_TRADE_VALUE_ADDED"})

df_d = get_year(df_demog)
df_d = df_d[df_d["AGE"] == "Y15T64"]
dep_pop = df_d.groupby(["REF_AREA", "YEAR"])["OBS_VALUE"].mean().reset_index().rename(columns={"OBS_VALUE": "DEP_POP_WORKING_AGE"})

df_m = get_year(df_mig)
df_m = df_m[df_m["MEASURE"] == "B11"]
dep_mig = df_m.groupby(["REF_AREA", "YEAR"])["OBS_VALUE"].mean().reset_index().rename(columns={"OBS_VALUE": "DEP_MIG_INFLOWS"})

# Merge
from functools import reduce
dataframes = [ind_inv, ind_acc, ind_ict, gdp_pc, gdp_gr, dep_trade, dep_pop, dep_mig]
df_final = reduce(lambda left, right: pd.merge(left, right, on=["REF_AREA", "YEAR"], how="outer"), dataframes)
df_final = df_final.sort_values(by=["REF_AREA", "YEAR"]).reset_index(drop=True)

# Clean
feature_cols = df_final.columns.difference(["REF_AREA", "YEAR"])
df_clean = df_final.dropna(subset=feature_cols, how="all")

# save csv
output_csv = "final_dataset.csv"
df_clean.to_csv(output_csv, index=False)

# Analysis and output
print(f"Dataset finale generato: {output_csv}")
print(f"Dimensioni: {df_clean.shape}")
print(f"Nazioni univoche: {df_clean['REF_AREA'].nunique()}\\n")

corr_matrix = df_clean[feature_cols].corr()

# Find correlations between independent and dependent variables
ind_cols = [c for c in feature_cols if c.startswith('IND_')]
dep_cols = [c for c in feature_cols if c.startswith('DEP_')]

correlations = []
for ind in ind_cols:
    for dep in dep_cols:
        val = corr_matrix.loc[ind, dep]
        if not np.isnan(val):
            correlations.append((ind, dep, val))

correlations.sort(key=lambda x: abs(x[2]), reverse=True)

print("### Correlations between Infrastructure and Socio-Economic Impact:\n")
for ind, dep, val in correlations[:5]:
    print(f"- **{ind}** e **{dep}**: Correlazione {val:.3f}")
