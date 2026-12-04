import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import rdkit
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans

### import data
df_raw = pd.read_csv("data/mtbs_tropical_annotations.tsv", sep="\t") #load data

print("_______________________________________")
print(f"Mol formulas that are NAN: {df_raw.isna().sum()}")
temp = df_raw["structure_molecular_formula"].duplicated().sum()
print(f"Duplicate smiles: {temp}")
print(f"Data descirption: {df_raw.describe()}")
print("_______________________________________")

## modifiy / add descirptors

df= df_raw.dropna(subset="structure_smiles").copy()
mod_df = df.drop_duplicates(subset="structure_smiles") #copy + drop duplicate smiles
mod_df["mol"]= mod_df["structure_smiles"].apply(lambda smiles: Chem.MolFromSmiles(smiles)) # generate mol from smiles and make  col

mod_df.dropna(subset="mol") # drop all bad mols
temp=mod_df["mol"].isna().sum()

print(f"Droped mol object that are NaN: {temp}")
print("_______________________________________")
# Fingerpritns
def mol2fp(mol): #generate fingerprints
    #mol = Chem.MolFromSmiles(smiles)
    mfpgen = Descriptors.rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    fp = mfpgen.GetFingerprint(mol)
    return fp

mod_df["fp"] = mod_df["mol"].apply(mol2fp) #apply and add to df as a col
def calc_descriptors(smiles): #function to calc descriptors
    mol = Chem.MolFromSmiles(smiles)
    descriptors = {
        "MolWt": Descriptors.MolWt(mol),
        "LogP": Descriptors.MolLogP(mol),
        "TPSA": Descriptors.TPSA(mol),
        "NumHDonors": Lipinski.NumHDonors(mol),
        "NumHAcceptors": Lipinski.NumHAcceptors(mol),
        "NumRotatableBonds": Lipinski.NumRotatableBonds(mol),
        "NumRings": Lipinski.RingCount(mol),
        "NumAromaticRings": Lipinski.NumAromaticRings(mol),
        "FractionCSP3": rdMolDescriptors.CalcFractionCSP3(mol),
        "HeavyAtomCount": Lipinski.HeavyAtomCount(mol),
        "NumAliphaticRings": Lipinski.NumAliphaticRings(mol),
        "NumHeteroatoms": Lipinski.NumHeteroatoms(mol),
        "NumRadicalElectrons": Descriptors.NumRadicalElectrons(mol),
        "NumValenceElectrons": Descriptors.NumValenceElectrons(mol)}
    return descriptors

df_phy_desc = pd.DataFrame([calc_descriptors(s) for s in mod_df["structure_smiles"]], index=mod_df.index) # make new df with just descriptors
print("calced desccriptors")
print("_______________________________________")
### make distribution figure of descriptors and save under figures 
descriptor_columns = df_phy_desc.columns.tolist()

fig, axes = plt.subplots(
    2, 4,
    figsize=(15, 6)
)

for ax, column in zip(
    axes.flatten(),
    descriptor_columns
):

    sns.histplot(
        df_phy_desc[column].dropna(),
        kde=True,
        ax=ax,
        color="darkcyan"
    )

    ax.set_title(column)

plt.suptitle(
    "Distribution of molecular properties",
    fontsize=16
)

plt.tight_layout()
plt.savefig("figures/distribution.png", dpi=300)
plt.close()
print("_______________________________________")
print("saved file")
print("_______________________________________")

##### Perform PCA
scaler = StandardScaler() # use standard scaler for data 
X_scaled = scaler.fit_transform(df_phy_desc)
#Run PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
pca_df = pd.DataFrame(
    X_pca, columns=["PC1", "PC2"],index=mod_df.index)

pca_df["SMILES"] = mod_df["structure_smiles"] #sacve smiles for df 

explained = pca.explained_variance_ratio_ * 100

print("\nExplained variance of PCA done on physical descriptors:")
print(f"PC1: {explained[0]:.2f}%")
print(f"PC2: {explained[1]:.2f}%")
print(f"Total: {explained.sum():.2f}%")
print("_______________________________________")

#Visualisation
plt.figure(figsize=(11, 8))

sns.scatterplot(
    data=pca_df,
    x="PC1",
    y="PC2",
    hue=mod_df["structure_taxonomy_npclassifier_01pathway"], # coloured accoriding to taxonomy pathway
    palette="tab20",
    alpha=0.7,
    s=35,
    edgecolor=None)

plt.axhline(0, color="grey", linewidth=0.5)
plt.axvline(0, color="grey", linewidth=0.5)

plt.xlabel(f"PC1 ({explained[0]:.1f}% variance)")
plt.ylabel(f"PC2 ({explained[1]:.1f}% variance)")

plt.title("PCA of molecular descriptors by chemical pathway")

plt.legend(
    title="Chemical pathway",
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    fontsize=8
)

plt.tight_layout()
plt.savefig("figures/pca_molecular_descriptors.png", dpi=300)
plt.close()

loadings = pd.DataFrame(
    pca.components_.T,
    columns=["PC1", "PC2"],
    index=df_phy_desc.columns
)

print("\nPC1 descriptor loadings:")
print(loadings["PC1"].sort_values(key=abs, ascending=False))
print("___________")
print("\nPC2 descriptor loadings:")
print(loadings["PC2"].sort_values(key=abs, ascending=False))
print("_______________________________________")


###### PCA with morgan fp
 
fps = mod_df["fp"].values

# Convert to NumPy matrix
X_fp = np.zeros((len(fps), 2048), dtype=np.uint8)

for i, fp in enumerate(fps):
    DataStructs.ConvertToNumpyArray(fp, X_fp[i])

# no standard scale for morgan fp bc some may be rare -> disproportionate weights

pca_fp = PCA(n_components=2)

X_fp_pca = pca_fp.fit_transform(X_fp)

fp_pca_df = pd.DataFrame(
    X_fp_pca,
    columns=["PC1", "PC2"],
    index=mod_df.index
)

fp_explained = pca_fp.explained_variance_ratio_ * 100

## visualisae
plt.figure(figsize=(11, 8))

sns.scatterplot(
    data=fp_pca_df,
    x="PC1",
    y="PC2",
    hue=mod_df["structure_taxonomy_npclassifier_01pathway"], # coloured accoriding to taxonomy pathway
    palette="tab20",
    alpha=0.7,
    s=35,
    edgecolor=None
)

plt.xlabel(f"PC1 ({fp_explained[0]:.1f}% variance)")
plt.ylabel(f"PC2 ({fp_explained[1]:.1f}% variance)")

plt.title("PCA of Morgan molecular fingerprints")
plt.legend(
    title="Chemical pathway" \
    "",
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    fontsize=8
)

plt.tight_layout()
plt.savefig("figures/pca_morgan_fingerprints.png", dpi=300)
plt.close()
print("_______________________________________")
print("saved file")
print("_______________________________________")

loadings_fp = pd.DataFrame(
    pca_fp.components_.T,
    columns=["PC1", "PC2"]
)

print("\nPC1 descriptor loadings:")
print(loadings_fp["PC1"].sort_values(key=abs, ascending=False))
print("___________")
print("\nPC2 descriptor loadings:")
print(loadings_fp["PC2"].sort_values(key=abs, ascending=False))
print("_______________________________________")


print("_______________________________________")
print(
    "Morgan fingerprint PCA explained variance:",
    round(fp_explained.sum(), 2), "%"
)




print("Analysis complete :)")