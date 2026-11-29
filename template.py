import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from rdkit import Chem
from rdkit.Chem import Descriptors
from functools import reduce


def derive_chemistry(mtbs):
    # Format input data
    # filter compound data to remove any missing smiles
    compounds_all = mtbs["compounds"]
    is_present = compounds_all["smiles"].notna() & (compounds_all["smiles"] != "")
    compounds_ok = compounds_all[is_present].reset_index(drop=True)

    # collapse compounds to smiles level
    class_cols = list(compounds_ok.columns[compounds_ok.columns.get_loc("class"):compounds_ok.columns.get_loc("my_class") + 1])

    def take_most_common(s):
        s = s.dropna()
        if s.empty:
            return np.nan
        return s.value_counts().idxmax()

    rows = []
    for smi, grp in compounds_ok.groupby("smiles", sort=True):
        row = {}
        for col in class_cols:
            row[col] = take_most_common(grp[col])
        row["smiles"] = smi
        rows.append(row)
    compounds = pd.DataFrame(rows)
    compounds = compounds[["smiles"] + class_cols]

    # collapse metabolite data to smiles level
    pres_abs = mtbs["presAbs"]
    pres_abs_sub = pres_abs.loc[:, is_present.values]
    metabolites = pres_abs_sub.T.copy()
    metabolites.index = range(metabolites.shape[0])
    metabolites["smiles"] = compounds_ok["smiles"].values
    metabolites = metabolites.groupby("smiles", sort=True).mean().reset_index()

    # Prepare data tables
    # subset and reorder compound data
    compReady = metabolites[["smiles"]].merge(compounds, on="smiles", how="left")
    compReady.insert(0, "SID", ["S" + str(i) for i in range(1, len(compReady) + 1)])
    compReady = compReady[["SID", "smiles"] + class_cols].reset_index(drop=True)

    # re-transpose metabolite data
    mtbs_ready = metabolites.drop(columns="smiles").T.copy()
    mtbs_ready.columns = compReady["SID"].values
    mtbs_ready = mtbs_ready.reset_index(drop=True)
    # reprocess to presence absence
    mtbs_ready = mtbs_ready.apply(pd.to_numeric)
    mtbs_ready[mtbs_ready > 0] = 1

    # Derive chemistry
    smiles_only = compReady["smiles"].tolist()
    sids = compReady["SID"].tolist()
    mols = []
    valid_sids = []
    for sid, smi in zip(sids, smiles_only):
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            mols.append(mol)
            valid_sids.append(sid)

    desc_names = [name for name, _ in Descriptors.descList]
    redundant_idx = {2, 7, 8, 11, 15, 17, 18, 20, 21, 24, 29, 33, 34, 35, 36, 37, 38, 41, 43, 44, 45}
    descriptors = [n for i, n in enumerate(desc_names, start=1) if i not in redundant_idx]
    desc_funcs = dict(Descriptors.descList)
    raw_rows = []
    for mol in mols:
        row = {}
        for name in descriptors:
            try:
                row[name] = desc_funcs[name](mol)
            except Exception:
                row[name] = np.nan
        raw_rows.append(row)
    raw_chem = pd.DataFrame(raw_rows, index=valid_sids)
    raw_chem.index.name = "SID"
    raw_chem = raw_chem.reset_index()

    # format output
    comp_out = compReady.merge(raw_chem, on="SID", how="left")
    chem_cols = list(comp_out.columns[comp_out.columns.get_loc("smiles") + 1 + len(class_cols) - len(class_cols):])
    fsp3_idx = comp_out.columns.get_loc("Fsp3") if "Fsp3" in comp_out.columns else None
    n_acid_idx = comp_out.columns.get_loc("nAcid") if "nAcid" in comp_out.columns else None
    if fsp3_idx is not None and n_acid_idx is not None:
        keep = ["SID", "smiles"] + class_cols + list(comp_out.columns[fsp3_idx:n_acid_idx + 1])
    else:
        keep = ["SID", "smiles"] + class_cols
    comp_out = comp_out[keep]
    comp_out.index = comp_out["SID"].values

    # Populate chemistry across presence-absence matrix
    chem_cols_out = list(comp_out.columns[comp_out.columns.get_loc("Fsp3"):]) if "Fsp3" in comp_out.columns else []

    def populate_chemistry(mtbs_df, trait, missing2na=True):
        trait = np.asarray(trait, dtype=float)
        mat = mtbs_df.values.astype(float)
        result = np.nansum(mat * trait, axis=1) / np.where(
            np.nansum(mat * ~np.isnan(trait), axis=1) == 0,
            np.nan,
            np.nansum(mat * ~np.isnan(trait), axis=1),
        )
        result = pd.Series(result, index=mtbs_df.index)
        if missing2na:
            result = result.replace([np.inf, -np.inf], np.nan)
        return result

    chem_species = {}
    for col in chem_cols_out:
        chem_species[col] = populate_chemistry(
            mtbs_ready, comp_out[col].values, missing2na=True
        )
    chem_species = pd.DataFrame(chem_species, index=mtbs_ready.index)

    # delete species where all absent (shouldn't exist)
    chem_species = chem_species.loc[:, chem_species.sum(axis=0) > 0]

    # Return
    out = {
        "presAbs": mtbs_ready,
        "chemistry": chem_species,
        "compounds": comp_out,
    }
    return out