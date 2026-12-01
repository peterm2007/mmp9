# Matrix Metalloproteinase-9 Trajectory Reversal and Resolution of Acute Hypoxemic Respiratory Failure Under Microbiota-Modulating Antimicrobial Therapy

This repository archives the official, peer-reviewed computational pipeline and analytical dataset tracking systemic proteolytic profiles, microbial metabolic transformations, and pulmonary gas exchange kinetics in critically ill surgical patients suffering from severe intra-abdominal infections (IAI). 

## Translational Research Framework
Secondary acute lung injury and progressive respiratory dysfunction represent devastating systemic complications of uncontrolled abdominal sepsis. Pathophysiologically, this process operates along the gut–lung axis: the breakdown of the intestinal epithelial barrier permits the translocation of bacterial pathobionts, endotoxins, and proteolytic triggers into the mesenteric lymph and systemic circulation. This systemic cascade prompts severe neutrophil priming and subsequent marginated sequestration within the pulmonary microvasculature. 

When these activated polymorphonuclear leukocytes undergo massive degranulation, they liberate substantial quantities of matrix metalloproteinase-9 (MMP-9)—a high-molecular-weight gelatinase that directly degrades type IV collagen, the structural backbone of the alveolar-capillary basement membrane. The resulting uncompensated breakdown of endothelial tight junctions and extracellular matrix integrity leads to capillary leak, alveolar flooding, microvascular shunt, and acute hypoxemic respiratory failure.

This project investigates a host- and microbiota-directed therapeutic strategy. By introducing an adjunctive antimicrobial modulation regimen anchored by transcription and translation inhibitors (doxycycline, clarithromycin, aminoglycosides, and rifampicin) alongside non-absorbable enteral agents, the protocol aims to suppress upstream bacterial pathogen proliferation and toxin synthesis without inducing severe bacteriolytic surges, while simultaneously exploiting the direct zinc-chelating, anti-inflammatory, and antiproteolytic pharmacodynamic properties of these agents to halt systemic tissue degradation and accelerate clinical lung recovery.

---

## Longitudinal Cohort Architecture (Strict STROBE Criteria)
The repository enforces a rigorous data quality audit complying with the Strengthening the Reporting of Observational Studies in Epidemiology (STROBE) guidelines. From an initial screening pool of 73 patients, individuals presenting with severe baseline renal failure (>250 µmol/L creatinine), off-therapy observations, observations outside the acute 6-day monitoring window, or fewer than two repeated measurements were systematically excluded to prevent confounding and enable robust within-subject slope estimation.

*   **Total Analytical Cohort Size:** 35 unique critically ill surgical patients yielding 98 valid longitudinal observations over an acute 6-day clinical monitoring window.
*   **Standard Therapy Reference Arm:** 17 unique patients contributing 54 sequential longitudinal serum samples (managed with standard empirical cell-wall active regimens like beta-lactams or carbapenems).
*   **Antimicrobial Modulation Experimental Arm:** 18 unique patients contributing 44 sequential longitudinal serum samples.
*   **Baseline-Stratified Physiological Subgroups (Within the Modulation Arm):**
    *   *Acute Hypoxemia Subgroup:* 11 patients presenting with severe baseline respiratory impairment (Baseline PaO₂/FiO₂ < 300 mm Hg, yielding 25 longitudinal samples).
    *   *Preserved Oxygenation Subgroup:* 7 patients presenting with baseline intact gas exchange (Baseline PaO₂/FiO₂ ≥ 300 mm Hg, yielding 19 longitudinal samples).

---

## Key Core Statistical Engine Methods (`LMMAnalyzer`)
The mathematical backend bypasses simplistic cross-sectional testing by implementing continuous **Linear Mixed-Effects Models (LMM)** estimated via Restricted Maximum Likelihood (REML). This hierarchical design nests repeated longitudinal observations within individual patients using patient-specific random intercepts, effectively allowing each subject to serve as their own internal baseline control. Furthermore, every model incorporates time-varying serum creatinine levels as a continuous fixed covariate to mathematically isolate true pharmacodynamic modulation from passive plasma accumulation due to sepsis-associated acute kidney injury.

*   **Conditional Trajectory Fitting (`fit_model`)**: Estimates longitudinal mixed-effects equations with automated data-driven offset shifts to safely execute log-transformations (\(\ln[Y + \text{shift}]\)) on highly right-skewed biomarker profiles.
*   **Comprehensive Parameter Extraction (`get_raw_summary_table`)**: Compiles a publication-grade 14-column regression matrix mapping unscaled fixed-effects β parameters, exact two-sided Wald p-values, restricted log-likelihood margins, and a covariance-adjusted linear combination testing the net daily slope directly within the experimental arm.
*   **Multi-Cohort Trend Visualization (`plot_coefficients_heatmap`)**: Renders a standardized heatmap that automatically back-transforms log-scale regression slopes via exponentiation into clinical daily relative percentage changes (% per day) or raw absolute shifts, explicitly annotating the relative impact of a standard +10 µmol/L creatinine retention increment.
*   **Longitudinal Spaghetti Trajectories (`plot_spaghetti`)**: Plots individual patient timelines as thin profiles overlaid with bold population-level fixed trends and shaded 95% confidence intervals derived from the mixed-model error covariance structure.
*   **Assumption Validation Audit (`check_assumptions` & `plot_diagnostic_plots`)**: Runs an automated 5-point diagnostic validation matrix analyzing residual normality (Shapiro-Wilk W and Q-Q plots), model linearity (R²), variance stability (Breusch-Pagan homoscedasticity checks), and multicollinearity (Variance Inflation Factor thresholds \le 5.0).

---

## Core Analytical Findings & Clinical Reproducibility

The data and models compiled in this workspace validate three primary translational phenomena:
1.  **Proteolytic Trajectory Reversal:** While standard cell-wall active therapy demonstrates a persistent upward systemic drift in circulating MMP-9 (+11.0% per day), adjunctive antimicrobial modulation significantly reverses this pathological progression (-7.2% per day, interaction p = 0.037) while maintaining stable endogenous antiproteolytic buffer capacity via TIMP-1.
2.  **Status-Dependent Oxygenation Recovery:** Within the modulation arm, patients with intact baseline lung function maintain a flat, ceiling-level plateau, whereas patients suffering from baseline acute hypoxemia exhibit a robust, statistically significant linear gain of +16.48 mm Hg per day (p = 0.005), systematically clearing the clinical hypoxemia threshold by day 6.
3.  **Proteolytic and Functional Parallelism:** This respiratory resolution directly mirrors an intensive daily shift in the net proteolytic ratio toward tissue protection (-11.9% per day in the \(\ln[\text{MMP9/TIMP1}]\) index, p = 0.047) strictly localized within the hypoxemic patient stratum, providing strong biochemical evidence of capillary membrane containment.
4.  **Renal Clearance Confounding Control:** The LMM framework successfully demonstrates that while low-molecular-weight conventional inflammatory markers (IL-6, PCT, CRP) and the gutpathobiont aromatic metabolite p_HPhLA significantly accumulate in plasma during episodes of renal impairment, systemic MMP-9 clearance operates entirely independently of renal filtration capacity.

All data, confidence bounds, p-values, and diagnostic safety margins reported in the accompanying peer-reviewed manuscript can be verified and reproduced with absolute mathematical precision using the object-oriented code architecture preserved in this public workspace.
