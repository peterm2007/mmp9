# Matrix Metalloproteinase-9 Trajectory Reversal and Resolution of Acute Hypoxemic Respiratory Failure Under Microbiota-Modulating Antimicrobial Therapy in Severe Intra-Abdominal Infections

**Authors:** Petr Meinarovich, Maria Getsina, Ekaterina Chernevskaya*, Khetag Burnatsev, Ruslan Tsakoev, Ekaterina Sorokina, and Natalia Beloborodova

This repository contains the longitudinal dataset and statistical analysis code supporting the paper *"Matrix Metalloproteinase-9 Trajectory Reversal and Resolution of Acute Hypoxemic Respiratory Failure Under Microbiota-Modulating Antimicrobial Therapy in Severe Intra-Abdominal Infections"*.

## Study Summary
This retrospective longitudinal pilot study (35 surgical ICU patients, 98 serum samples over 6 days) evaluates host- and microbiota-directed antimicrobial modulation (doxycycline, clarithromycin, aminoglycosides, and rifampicin) in severe intra-abdominal infections. Using linear mixed-effects models (LMM) adjusted for serum creatinine, we show that modulation therapy reverses the upward trajectory of circulating MMP-9 while preserving endogenous TIMP-1 levels. In patients presenting with baseline acute hypoxemic respiratory failure (PaO₂/FiO₂ < 300 mm Hg), modulation is associated with a significant daily improvement in oxygenation alongside a parallel reduction in the proteolytic MMP-9/TIMP-1 ratio.

## Repository Contents
* `Data.xlsx` — De-identified longitudinal clinical, biochemical, and metabolic dataset.
* `lmm_analyzer.py` — Custom Python module (`LMMAnalyzer`) implementing REML linear mixed-effects models, assumption checks, summary tables, heatmaps, and spaghetti plots.
* `main_analysis.ipynb` — Main Jupyter/Colab notebook reproducing data preprocessing, subgroup stratification, statistical tables, and manuscript figures.

## How It Works
1. **Install dependencies:**
   ```bash
   pip install numpy pandas matplotlib seaborn scipy statsmodels openpyxl
   ```
2. **Run the analysis:**
   Open `main_analysis.ipynb` in Jupyter Notebook or Google Colab and run all cells sequentially. The notebook automatically fetches `lmm_analyzer.py` and `Data.xlsx` directly from this repository, fits all main and subgroup LMM specifications, runs diagnostic checks, and generates all tables and figures reported in the manuscript.

