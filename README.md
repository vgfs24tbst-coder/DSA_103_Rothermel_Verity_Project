# Analysis workflow for Walker et al. 2023 data 
Workflow for PCA analysis for pyhsical descriptors and structural traits of the molceules in mtbs_tropical_annotations.tsv

# Start
## Clone repository
git clone https://github.com/vgfs24tbst-coder/DSA_103_Rothermel_Verity_Project

## Navigate into repository
cd DSA_103_Rothermel_Verity_Project

## Create virtual environment
conda create -n dsa_enviro python=3.11 -y

## Activate virtual environment
conda activate dsa_enviro

## Install dependencies 
pip install -r requirements.txt

## Run the analysis
python analysis.py
