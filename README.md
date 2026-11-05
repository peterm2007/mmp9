# Longitudinal Analysis of Circulating Metabolites and Inflammatory Biomarkers using Linear Mixed Models (LMM)

This repository contains the official statistical analysis pipeline and code accompanying the research article:
> **"Dynamics of Matrix Metalloproteinase-9 and Microbial Metabolites Under Antibiotic Therapy"** *(Authors, Journal, Year)*.

## Overview
The analysis pipeline evaluates longitudinal alterations in circulating biomarkers (including MMP-9, PLA2IID, and aromatic microbial metabolites) in intensive care patients across sequential time points using Linear Mixed-Effects Models (LMM) with random intercepts.

## Key Features
- Preprocessing and strict multi-timepoint filtering (≥2 visits within 7-day observation window).
- Baseline comparability testing (Mann–Whitney U and Fisher's exact tests).
- K-Nearest Neighbors Imputation (`KNNImputer`) with distance weighting and min-max feature scaling.
- Robust log-transformation handling analytical zeros/limit of detection ($\text{LOD}/2$).
- Linear Mixed Models (`statsmodels.mixedlm`) with interaction terms (`Time × Group`) and covariate adjustments.
- Automated 5-point LMM diagnostic checklist (Linearity, Residual Normality, Homoscedasticity, Random Effects Normality, and Multicollinearity VIF).
- Coefficient heatmaps with symmetric logarithmic scaling (`SymLogNorm`) and trajectory spaghetti plots.

## Quick Start
```bash
git clone https://github.com
cd your-repo-name
pip install -r requirements.txt
jupyter lab notebooks/longitudinal_analysis_lmm.ipynb
```
