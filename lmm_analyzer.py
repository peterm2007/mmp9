"""
LMMAnalyzer: Automated Linear Mixed-Effects Model Framework
===========================================================
This module provides a unified pipeline for fitting, diagnosing,
and visualizing linear mixed-effects models (LMM) for longitudinal
biomarker and metabolomic clinical research.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as sps

import statsmodels.api as sm
import statsmodels.formula.api as smf
from patsy import dmatrix
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
from matplotlib.colors import SymLogNorm, TwoSlopeNorm


def _safe_var(col_name: str) -> str:
    """
    Escapes variable names containing spaces, dashes, or special characters
    using patsy's Q("...") operator to prevent formula parsing syntax errors.
    """
    problematic_chars = set(" -+/*^(){}.,:!@#$%&~|'\"")
    if any(char in problematic_chars for char in col_name):
        return f'Q("{col_name}")'
    return col_name

class LMMAnalyzer:
    """
    Automated Linear Mixed-Effects Model (LMM) analysis framework
    tailored for longitudinal biomarker and metabolomics profiling.
    """
    def __init__(self, df, patient_id_col, time_col, group_col, confounders):
        self.df = df.copy()
        self.patient_id_col = patient_id_col
        self.time_col = time_col
        self.group_col = group_col
        self.confounders = confounders
        self.results = {}

        # Initial filtering for mandatory columns
        essential_cols = [patient_id_col, time_col, group_col] + confounders
        self.df = self.df.dropna(subset=[c for c in essential_cols if c in self.df.columns])
        self.df[patient_id_col] = self.df[patient_id_col].astype(str)
        self.df[time_col] = self.df[time_col].astype(float)
        self.df[group_col] = self.df[group_col].astype(int)

    def log_transform(self, col):
        """
        Applies natural logarithmic transformation with offset shift = min_positive / 2.
        """
        values = self.df[col].dropna()
        non_zero = values[values > 0]
        if non_zero.empty:
            raise ValueError(f"Feature '{col}' contains non-positive values only.")
        shift = non_zero.min() / 2.0
        target_col = f"log_{col}"
        self.df[target_col] = np.log(self.df[col] + shift)
        return target_col, shift

    def fit_model(self, metabolite_col):
        """
        Fits two-group LMM with interaction term:
        target ~ time * C(group) + confounders + (1 | Patient_ID)
        """
        target_y, shift = self.log_transform(metabolite_col)
        cols_needed = [target_y, self.time_col, self.group_col] + [
            c for c in self.confounders if c in self.df.columns
        ]
        model_data = self.df.dropna(subset=cols_needed).copy()

        y_term = _safe_var(target_y)
        time_term = _safe_var(self.time_col)
        group_term = _safe_var(self.group_col)
        conf_terms = [_safe_var(c) for c in self.confounders if c in model_data.columns]
        conf_formula = (" + " + " + ".join(conf_terms)) if conf_terms else ""

        formula = f"{y_term} ~ {time_term} * C({group_term}){conf_formula}"
        try:
            model = smf.mixedlm(formula, data=model_data, groups=model_data[self.patient_id_col])
            fitted = model.fit()
            self.results[metabolite_col] = {
                'fitted': fitted,
                'target_col': target_y,
                'data': model_data,
                'shift': shift,
                'is_log': True,
                'is_single_group': False
            }
            print(f"[Success] LMM fitted for '{metabolite_col}' (N = {len(model_data)}).")
        except Exception as e:
            print(f"[Error] LMM for '{metabolite_col}' failed: {e}")

    def fit_single_group_model(self, feature_col, apply_log=True):
        """
        Fits single-cohort longitudinal trajectory LMM:
        target ~ time + confounders + (1 | Patient_ID)
        """
        if apply_log:
            values = self.df[feature_col].dropna()
            non_zero = values[values > 0]
            if non_zero.empty:
                print(f"[Error] Feature '{feature_col}' contains only non-positive values.")
                return
            shift = non_zero.min() / 2.0
            target_y = f"log_{feature_col}"
            self.df[target_y] = np.log(self.df[feature_col] + shift)
        else:
            shift = 0.0
            target_y = feature_col

        cols_needed = [target_y, self.time_col, self.patient_id_col] + [
            c for c in self.confounders if c in self.df.columns
        ]
        model_data = self.df.dropna(subset=cols_needed).copy()

        y_term = _safe_var(target_y)
        time_term = _safe_var(self.time_col)
        conf_terms = [_safe_var(c) for c in self.confounders if c in model_data.columns]
        conf_formula = (" + " + " + ".join(conf_terms)) if conf_terms else ""
        formula = f"{y_term} ~ {time_term}{conf_formula}"

        try:
            model = smf.mixedlm(formula, data=model_data, groups=model_data[self.patient_id_col])
            fitted = model.fit()
            self.results[feature_col] = {
                'fitted': fitted,
                'target_col': target_y,
                'data': model_data,
                'shift': shift,
                'is_log': apply_log,
                'is_single_group': True
            }
            status = f"ln({feature_col} + {shift:.4f})" if apply_log else "raw"
            print(f"[Success] Single-group LMM fitted for '{feature_col}' ({status}, N = {len(model_data)}).")
        except Exception as e:
            print(f"[Error] Single-group LMM for '{feature_col}' failed: {e}")

    def plot_spaghetti(self, metabolite_col):
        """
        Renders a single spaghetti plot in the log-transformed scale
        showing individual patient trajectories and population-averaged LMM group trends.
        """
        if metabolite_col not in self.results:
            print(f"[Warning] No fitted model found for '{metabolite_col}'.")
            return

        res_dict = self.results[metabolite_col]
        data = res_dict['data']
        fitted_model = res_dict['fitted']
        shift = res_dict['shift']
        target_log_col = res_dict['target_col']

        fig, ax = plt.subplots(figsize=(9, 6))

        palette = {0: '#e74c3c', 1: '#2ecc71'}
        trend_palette = {0: '#c0392b', 1: '#27ae60'}
        group_labels = {0: 'Group 0 (Non-modulation)', 1: 'Group 1 (MMP Modulation)'}

        for pid, p_data in data.groupby(self.patient_id_col):
            group = int(p_data[self.group_col].iloc[0])
            color = palette[group]
            p_data = p_data.sort_values(by=self.time_col)
            
            ax.plot(
                p_data[self.time_col], 
                p_data[target_log_col],
                marker='o', 
                markersize=4.0, 
                color=color, 
                alpha=0.5,
                linewidth=0.8, 
                linestyle='-'
            )

        time_grid = np.linspace(data[self.time_col].min(), data[self.time_col].max(), 100)
        mean_confounders = {conf: data[conf].mean() for conf in self.confounders if conf in data.columns}

        for group in [0,1]:
            pred_data = pd.DataFrame({self.time_col: time_grid})
            pred_data[self.group_col] = pd.Categorical([group] * len(time_grid), categories=[0, 1])
            for conf, val in mean_confounders.items():
                pred_data[conf] = val

            fe_formula = fitted_model.model.formula
            rhs_formula = fe_formula.split('~')[1].strip()
            X_pred = dmatrix(rhs_formula, pred_data, return_type='dataframe')

            fe_params = fitted_model.fe_params
            cov_params = fitted_model.cov_params().loc[fe_params.index, fe_params.index]

            log_pred = np.dot(X_pred, fe_params)
            log_se = np.sqrt(np.diag(np.dot(np.dot(X_pred, cov_params), X_pred.T)))

            log_ci_lower = log_pred - 1.96 * log_se
            log_ci_upper = log_pred + 1.96 * log_se

            ax.fill_between(
                time_grid, 
                log_ci_lower, 
                log_ci_upper,
                color=trend_palette[group], 
                alpha=0.15,
                label=f"95% CI: {group_labels[group]}"
            )
            ax.plot(
                time_grid, 
                log_pred, 
                color=trend_palette[group],
                linewidth=3.5, 
                label=f"Trend: {group_labels[group]}"
            )

        ax.set_title(
            f"Longitudinal Dynamics of {metabolite_col} (Log Scale)\n"
            f"Formula: ln({metabolite_col} + shift)", 
            fontsize=13, 
            weight='bold', 
            pad=12
        )
        ax.set_xlabel(f"Time ({self.time_col}, days)", fontsize=11, weight='semibold')
        ax.set_ylabel(f"Log-Transformed ({target_log_col})", fontsize=11, weight='semibold')
        
        ax.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='none', fontsize=9.5)
        ax.grid(True, linestyle=':', alpha=0.6)

        plt.tight_layout()
        plt.show()

    def display_summary_table(self, col):
        """
        Formats and returns parameter estimates, p-values, 95% CIs, and percentage deltas (% Delta).
        """
        if col not in self.results:
            print(f"[Warning] No fitted model found for '{col}'.")
            return None
        fitted = self.results[col]['fitted']
        ci = fitted.conf_int()
        df_res = pd.DataFrame({
            'Beta': fitted.params,
            'p-value': fitted.pvalues,
            '95% CI Lower': ci.iloc[:, 0],
            '95% CI Upper': ci.iloc[:, 1]
        })
        fe_mask = df_res.index != 'Group Var'
        df_res['Delta (%)'] = np.nan
        df_res.loc[fe_mask, 'Delta (%)'] = (np.exp(df_res.loc[fe_mask, 'Beta']) - 1) * 100
        return df_res.round(3)

    def check_assumptions(self, metabolites_list=None, display_table=True):
        """
        Evaluates 5 core LMM checklist assumptions across fitted models:
          1. Linearity: Coefficient of determination (R²) between fitted and observed values.
          2. Residual Normality: Shapiro-Wilk test on model residuals.
          3. Homoscedasticity: Breusch-Pagan test (or Spearman correlation backup).
          4. Random Effects Normality: Shapiro-Wilk test on patient-level random intercepts.
          5. Multicollinearity: Maximum Variance Inflation Factor (VIF).
        """
        if metabolites_list is None:
            metabolites_list = list(self.results.keys())

        valid_m = [m for m in metabolites_list if m in self.results]
        if not valid_m:
            print("[Warning] No fitted models available for checklist audit.")
            return pd.DataFrame()

        records = []

        for m in valid_m:
            res = self.results[m]
            fitted, data = res['fitted'], res['data']
            residuals = fitted.resid
            fitted_vals = fitted.fittedvalues
            observed_vals = data[res['target_col']]

            # 1. Linearity R²
            corr = np.corrcoef(fitted_vals, observed_vals)[0, 1]
            r2 = corr ** 2

            # 2. Residual Normality (Shapiro-Wilk)
            sh_stat, sh_p = sps.shapiro(residuals)

            # 3. Homoscedasticity (Breusch-Pagan)
            fe_formula = fitted.model.formula
            rhs_formula = fe_formula.split('~')[1].strip()
            X_design = dmatrix(rhs_formula, data, return_type='dataframe')
            try:
                _, bp_p, _, _ = het_breuschpagan(residuals, X_design)
            except Exception:
                _, bp_p = sps.spearmanr(np.abs(residuals), fitted_vals)

            # 4. Random Effects Normality (Shapiro-Wilk)
            re_arr = np.array([float(np.ravel(val)[0]) for val in fitted.random_effects.values()])
            sh_re_p = sps.shapiro(re_arr)[1] if len(re_arr) >= 3 else np.nan

            # 5. Multicollinearity (Max VIF, excluding intercept)
            vifs = [
                variance_inflation_factor(X_design.values, i)
                for i in range(1, X_design.shape[1])
            ]
            max_vif = max(vifs) if vifs else 1.0

            # Assumption thresholds
            crit_lin = r2 >= 0.30
            crit_resid = sh_p >= 0.05
            crit_homo = bp_p >= 0.05
            crit_re = sh_re_p >= 0.05 if not np.isnan(sh_re_p) else True
            crit_vif = max_vif <= 5.0

            passed_count = sum([crit_lin, crit_resid, crit_homo, crit_re, crit_vif])
            status = f"Passed {passed_count}/5" if passed_count >= 4 else f"Warning {passed_count}/5"

            records.append({
                'Biomarker': m,
                'Linearity (R²)': f"{r2:.3f}" + (" [OK]" if crit_lin else " [!]"),
                'Residuals Normality (p)': f"{sh_p:.3f}" + (" [OK]" if crit_resid else " [!]"),
                'Homoscedasticity (p)': f"{bp_p:.3f}" + (" [OK]" if crit_homo else " [!]"),
                'Random Intercepts (p)': f"{sh_re_p:.3f}" + (" [OK]" if crit_re else " [!]"),
                'Max VIF': f"{max_vif:.2f}" + (" [OK]" if crit_vif else " [!]"),
                'Checklist Status': status
            })

        df_report = pd.DataFrame(records).set_index('Biomarker')

        if display_table:
            print("=== LMM ASSUMPTIONS DIAGNOSTIC AUDIT REPORT ===")
            print("Reference thresholds: p >= 0.05 (Shapiro, Breusch-Pagan), Max VIF <= 5.0, R² >= 0.30\n")

        return df_report

    def plot_diagnostic_plots(self, metabolites_list=None, figsize_per_row=(22, 4.5)):
        """
        Renders an N x 4 diagnostic visualization matrix for LMM models:
          Column 1: Linearity (Fitted vs Observed).
          Column 2: Residual Q-Q Plot with Shapiro-Wilk test.
          Column 3: Homoscedasticity (Residuals vs Fitted).
          Column 4: Random Intercepts Distribution (Histogram with KDE).
        """
        if metabolites_list is None:
            metabolites_list = list(self.results.keys())

        valid_m = [m for m in metabolites_list if m in self.results]
        n_models = len(valid_m)
        if n_models == 0:
            print("[Warning] No fitted models available for diagnostic plots.")
            return

        fig_w, row_h = figsize_per_row
        figsize = (fig_w, row_h * n_models)
        fig, axes = plt.subplots(nrows=n_models, ncols=4, figsize=figsize)

        if n_models == 1:
            axes = np.array([axes])

        for i, m in enumerate(valid_m):
            res = self.results[m]
            fitted, data = res['fitted'], res['data']
            residuals = fitted.resid
            fitted_vals = fitted.fittedvalues
            observed_vals = data[res['target_col']]
            random_effects = np.array([float(np.ravel(val)[0]) for val in fitted.random_effects.values()])

            # 1. Linearity
            ax_lin = axes[i, 0]
            ax_lin.scatter(fitted_vals, observed_vals, color='#34495e', alpha=0.7, edgecolors='w', s=35)
            ideal = np.linspace(observed_vals.min(), observed_vals.max(), 100)
            ax_lin.plot(ideal, ideal, color='#c0392b', linestyle='--', linewidth=1.8, label='Ideal (1:1)')
            r2 = (np.corrcoef(fitted_vals, observed_vals)[0, 1]) ** 2
            ax_lin.set_title(f"[{m}] 1. Linearity\n(R² = {r2:.3f})", fontsize=11, weight='bold', pad=8)
            ax_lin.set_xlabel("Fitted Values", fontsize=9.5)
            ax_lin.set_ylabel("Observed Values (Y)", fontsize=9.5)
            ax_lin.grid(True, linestyle=':', alpha=0.6)
            ax_lin.legend(loc='upper left', fontsize=8.5)

            # 2. Q-Q Plot
            ax_qq = axes[i, 1]
            sps.probplot(residuals, dist="norm", plot=ax_qq)
            scatter_line = ax_qq.get_lines()[0]
            ref_line = ax_qq.get_lines()[1]
            scatter_line.set_marker('o')
            scatter_line.set_markersize(4.5)
            scatter_line.set_color('#2980b9')
            scatter_line.set_alpha(0.7)
            scatter_line.set_markeredgecolor('white')
            scatter_line.set_markeredgewidth(0.4)
            ref_line.set_color('#c0392b')
            ref_line.set_linestyle('--')
            ref_line.set_linewidth(1.8)

            sh_stat, sh_p = sps.shapiro(residuals)
            qq_title_color = '#27ae60' if sh_p >= 0.05 else '#c0392b'
            ax_qq.set_title(
                f"[{m}] 2. Residual Q-Q Plot\n(Shapiro W = {sh_stat:.3f}, p = {sh_p:.3f})",
                fontsize=11, weight='bold', color=qq_title_color, pad=8
            )
            ax_qq.set_xlabel("Theoretical Quantiles", fontsize=9.5)
            ax_qq.set_ylabel("Sample Quantiles", fontsize=9.5)
            ax_qq.grid(True, linestyle=':', alpha=0.6)

            # 3. Homoscedasticity
            ax_homo = axes[i, 2]
            ax_homo.scatter(fitted_vals, residuals, color='#9b59b6', alpha=0.7, edgecolors='w', s=35)
            ax_homo.axhline(y=0, color='#c0392b', linestyle='--', linewidth=1.8)
            ax_homo.set_title(f"[{m}] 3. Homoscedasticity\n(Residuals vs Fitted)", fontsize=11, weight='bold', pad=8)
            ax_homo.set_xlabel("Fitted Values", fontsize=9.5)
            ax_homo.set_ylabel("Residuals", fontsize=9.5)
            ax_homo.grid(True, linestyle=':', alpha=0.6)

            # 4. Random Effects
            ax_re = axes[i, 3]
            sns.histplot(random_effects, kde=True, color='#2ecc71', ax=ax_re, edgecolor='w', alpha=0.7)
            if len(random_effects) >= 3:
                re_stat, re_p = sps.shapiro(random_effects)
                re_color = '#27ae60' if re_p >= 0.05 else '#c0392b'
                re_title = f"[{m}] 4. Random Intercepts\n(Shapiro W = {re_stat:.3f}, p = {re_p:.3f})"
            else:
                re_color = 'black'
                re_title = f"[{m}] 4. Random Intercepts"

            ax_re.set_title(re_title, fontsize=11, weight='bold', color=re_color, pad=8)
            ax_re.set_xlabel("Random Intercept Estimate", fontsize=9.5)
            ax_re.set_ylabel("Patient Count", fontsize=9.5)
            ax_re.grid(True, linestyle=':', alpha=0.6)

        fig.suptitle(
            "Diagnostic Atlas of Linear Mixed-Effects Model Assumptions",
            fontsize=14, weight='bold', y=1.005
        )
        plt.tight_layout()
        plt.show()

    # Alias for backwards compatibility
    plot_qq_plots = plot_diagnostic_plots

    def plot_spaghetti_single_group(
        self, feature_col, figsize=None, pt_color="#27ae60", trend_color="#1e8449"
    ):
        """
        Renders longitudinal trajectory plots for single-cohort biomarkers.
        Patient-level markers and trajectory segments are visualized in green.
        Overlaid with the population-averaged fixed LMM trajectory and 95% CI.
        """
        if feature_col not in self.results:
            print(f"[Warning] No fitted model found for '{feature_col}'.")
            return

        res_dict = self.results[feature_col]
        data = res_dict["data"]
        fitted_model = res_dict["fitted"]
        shift = res_dict["shift"]
        is_log = res_dict.get("is_log", True)
        target_col = res_dict["target_col"]

        # Continuous time grid for trajectory prediction
        t_min, t_max = data[self.time_col].min(), data[self.time_col].max()
        time_grid = np.linspace(t_min, t_max, 100)
        pred_data = pd.DataFrame({self.time_col: time_grid})

        # Hold adjustment covariates constant at their empirical sample means
        valid_conf = [c for c in self.confounders if c in data.columns]
        for conf in valid_conf:
            pred_data[conf] = data[conf].mean()

        # Predict fixed effects and standard errors
        fe_formula = fitted_model.model.formula
        rhs_formula = fe_formula.split("~")[1].strip()
        X_pred = dmatrix(rhs_formula, pred_data, return_type="dataframe")

        fe_params = fitted_model.fe_params
        cov_params = fitted_model.cov_params().loc[fe_params.index, fe_params.index]

        pred_link = np.dot(X_pred, fe_params)
        pred_se = np.sqrt(np.diag(np.dot(np.dot(X_pred, cov_params), X_pred.T)))
        ci_lower_link = pred_link - 1.96 * pred_se
        ci_upper_link = pred_link + 1.96 * pred_se

        if is_log:
            if figsize is None:
                figsize = (16, 6)
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

            # 1. Patient-level trajectories (green lines and markers)
            for pid, p_data in data.groupby(self.patient_id_col):
                p_data = p_data.sort_values(by=self.time_col)
                ax1.plot(
                    p_data[self.time_col],
                    p_data[feature_col],
                    marker="o",
                    markersize=4.5,
                    color=pt_color,
                    alpha=0.6,
                    linewidth=0.9,
                )
                ax2.plot(
                    p_data[self.time_col],
                    p_data[target_col],
                    marker="o",
                    markersize=4.5,
                    color=pt_color,
                    alpha=0.6,
                    linewidth=0.9,
                )

            # Inverse logarithmic transformation for natural-scale visualization
            pred_orig = np.maximum(np.exp(pred_link) - shift, 0)
            ci_low_orig = np.maximum(np.exp(ci_lower_link) - shift, 0)
            ci_up_orig = np.maximum(np.exp(ci_upper_link) - shift, 0)

            # Natural scale axis
            ax1.plot(
                time_grid,
                pred_orig,
                color=trend_color,
                linewidth=3.5,
                label="LMM Fixed Trend",
            )
            ax1.fill_between(
                time_grid,
                ci_low_orig,
                ci_up_orig,
                color=pt_color,
                alpha=0.18,
                label="95% Confidence Interval",
            )
            ax1.set_title("Natural Measurement Scale", fontsize=12, weight="bold")
            ax1.set_xlabel(f"Time ({self.time_col})", fontsize=11)
            ax1.set_ylabel(f"Concentration ({feature_col})", fontsize=11)
            ax1.grid(True, linestyle=":", alpha=0.6)
            ax1.legend(loc="upper right", fontsize=10)

            # Log-transformed scale axis
            ax2.plot(
                time_grid,
                pred_link,
                color=trend_color,
                linewidth=3.5,
                label="LMM Fixed Trend",
            )
            ax2.fill_between(
                time_grid,
                ci_lower_link,
                ci_upper_link,
                color=pt_color,
                alpha=0.18,
                label="95% Confidence Interval",
            )
            ax2.set_title(
                f"Log Scale: ln({feature_col} + offset)",
                fontsize=12,
                weight="bold",
            )
            ax2.set_xlabel(f"Time ({self.time_col})", fontsize=11)
            ax2.set_ylabel(f"{target_col}", fontsize=11)
            ax2.grid(True, linestyle=":", alpha=0.6)
            ax2.legend(loc="upper right", fontsize=10)

        else:
            if figsize is None:
                figsize = (9, 6)
            fig, ax1 = plt.subplots(figsize=figsize)

            for pid, p_data in data.groupby(self.patient_id_col):
                p_data = p_data.sort_values(by=self.time_col)
                ax1.plot(
                    p_data[self.time_col],
                    p_data[feature_col],
                    marker="o",
                    markersize=5,
                    color=pt_color,
                    alpha=0.6,
                    linewidth=1.0,
                )

            ax1.plot(
                time_grid,
                pred_link,
                color=trend_color,
                linewidth=3.5,
                label="LMM Fixed Trend",
            )
            ax1.fill_between(
                time_grid,
                ci_lower_link,
                ci_upper_link,
                color=pt_color,
                alpha=0.2,
                label="95% Confidence Interval",
            )
            ax1.set_title(
                f"Trajectory Profile for {feature_col}",
                fontsize=12,
                weight="bold",
            )
            ax1.set_xlabel(f"Time ({self.time_col})", fontsize=11)
            ax1.set_ylabel(f"Concentration ({feature_col})", fontsize=11)
            ax1.grid(True, linestyle=":", alpha=0.6)
            ax1.legend(loc="upper right", fontsize=10)

        fig.suptitle(
            f"Longitudinal Trajectory Dynamics: {feature_col}\n"
            "(Green Lines: Patient Profiles; Bold Line: Population-Level LMM Trend with 95% CI)",
            fontsize=13,
            weight="bold",
            y=1.03,
        )
        plt.tight_layout()
        plt.show()

    def plot_coefficients_heatmap(
        self,
        metabolites_list=None,
        figsize=None,
        cmap="coolwarm",
        annot_fontsize=12,
        linthresh=0.05,
    ):
        """
        Renders publication-ready heatmap summarizing LMM fixed effect estimates.
        Employs symmetric logarithmic scaling (SymLogNorm).
        Annotation syntax:
          Line 1: Beta (95% CI Lower - 95% CI Upper)
          Line 2: * or ** (for p < 0.05 or p < 0.01)
        """
        if metabolites_list is None:
            metabolites_list = list(self.results.keys())

        valid_metabolites = [m for m in metabolites_list if m in self.results]
        if not valid_metabolites:
            print("[Warning] No fitted models available for heatmap generation.")
            return

        def get_stars(p):
            if p < 0.01:
                return "**"
            elif p < 0.05:
                return "*"
            return ""

        name_mapping = {
            "Intercept": "Intercept",
            f"C({self.group_col})[T.1]": "MMP Modulation",
            f"{self.group_col}": "MMP Modulation",
            self.time_col: (
                "Time (days)" if self.time_col == "timepoint" else self.time_col
            ),
            f"{self.time_col}:C({self.group_col})[T.1]": (
                "Time * MMP Modulation"
                if self.time_col == "timepoint"
                else f"Time * {self.group_col}"
            ),
            f"C({self.group_col})[T.1]:{self.time_col}": (
                "Time * MMP Modulation"
                if self.time_col == "timepoint"
                else f"Time * {self.group_col}"
            ),
        }

        coef_rows = []
        annot_rows = []

        for m in valid_metabolites:
            res = self.results[m]
            fitted = res["fitted"]

            fe_params = fitted.fe_params
            pvalues = fitted.pvalues[fe_params.index]
            conf_int = fitted.conf_int().loc[fe_params.index]

            coef_dict = {}
            annot_dict = {}

            for param in fe_params.index:
                col_title = name_mapping.get(param, param)
                val = fe_params[param]
                p = pvalues[param]
                ci_low = conf_int.loc[param, 0]
                ci_up = conf_int.loc[param, 1]

                stars = get_stars(p)
                coef_dict[col_title] = val

                cell_text = f"{val:.2f} ({ci_low:.2f} - {ci_up:.2f})"
                if stars:
                    cell_text += f"\n{stars}"

                annot_dict[col_title] = cell_text

            coef_rows.append(pd.Series(coef_dict, name=m))
            annot_rows.append(pd.Series(annot_dict, name=m))

        df_coef = pd.DataFrame(coef_rows)
        df_annot = pd.DataFrame(annot_rows)

        if figsize is None:
            figsize = (
                max(16, df_coef.shape[1] * 3.4),
                max(7, len(valid_metabolites) * 1.35 + 2),
            )

        fig, ax = plt.subplots(figsize=figsize)

        max_abs = max(abs(df_coef.values.min()), abs(df_coef.values.max()))
        norm = SymLogNorm(
            linthresh=linthresh, linscale=1.0, vmin=-max_abs, vmax=max_abs, base=10
        )

        hm = sns.heatmap(
            df_coef,
            annot=df_annot,
            fmt="",
            cmap=cmap,
            norm=norm,
            cbar_kws={"label": "Effect Size (Beta, log-scale)", "shrink": 0.85},
            linewidths=0.8,
            linecolor="grey",
            annot_kws={
                "fontsize": annot_fontsize,
                "linespacing": 1.4,
                "weight": "semibold",
            },
            ax=ax,
        )

        cbar = hm.collections[0].colorbar
        cbar.set_label("Effect Size (Beta, log-scale)", fontsize=14, labelpad=12)
        cbar.ax.tick_params(labelsize=12)

        ax.set_title(
            "Heatmap of Linear Mixed-Effects Model Estimates (Beta, 95% CI)",
            fontsize=18,
            pad=22,
            weight="bold",
        )
        ax.set_xlabel("Model Terms", fontsize=15, labelpad=12, weight="bold")
        ax.set_ylabel(
            "Biomarkers & Metabolites", fontsize=15, labelpad=12, weight="bold"
        )

        plt.xticks(rotation=30, ha="right", fontsize=13, weight="semibold")
        plt.yticks(rotation=0, fontsize=13, weight="semibold")

        plt.figtext(
            0.5,
            -0.04,
            "* p < 0.05,   ** p < 0.01.   Cell annotation: Beta Coefficient (95% CI Lower - 95% CI Upper)",
            ha="center",
            fontsize=12,
            style="italic",
        )

        plt.tight_layout()
        plt.show()


