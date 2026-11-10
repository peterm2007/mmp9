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

        # Initial filtering for mandatory columns (group_col is verified only if needed later)
        essential_cols = [patient_id_col, time_col] + confounders
        self.df = self.df.dropna(subset=[c for c in essential_cols if c in self.df.columns])
        self.df[patient_id_col] = self.df[patient_id_col].astype(str)
        self.df[time_col] = self.df[time_col].astype(float)
        if group_col in self.df.columns:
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

    def fit_model(self, feature_col, apply_log=True, single_group=False):
        """
        Unified LMM Fitting Engine.
        Supports binary log-transformation switch and dynamic structural toggling 
        between single-cohort models and two-group interaction specifications.
        """
        # 1. Handle dynamic variable scaling and shift factor registration
        if apply_log:
            try:
                target_y, shift = self.log_transform(feature_col)
            except Exception as e:
                print(f"[Error] Log transformation failed for '{feature_col}': {e}")
                return
        else:
            target_y = feature_col
            shift = 0.0

        # 2. Compile and clean specific analytical columns needed for matrix execution
        cols_needed = [target_y, self.time_col, self.patient_id_col]
        if not single_group:
            cols_needed.append(self.group_col)
        cols_needed += [c for c in self.confounders if c in self.df.columns]
        
        model_data = self.df.dropna(subset=cols_needed).copy()

        # 3. Dynamic syntax formula composition with safe Patsy parsing
        y_term = _safe_var(target_y)
        time_term = _safe_var(self.time_col)
        conf_terms = [_safe_var(c) for c in self.confounders if c in model_data.columns]
        conf_formula = (" + " + " + ".join(conf_terms)) if conf_terms else ""

        if single_group:
            # Model specification for single group profile: Y ~ Time + Confounders
            formula = f"{y_term} ~ {time_term}{conf_formula}"
        else:
            # Interaction specification for two-group profile: Y ~ Time * C(Group) + Confounders
            group_term = _safe_var(self.group_col)
            formula = f"{y_term} ~ {time_term} * C({group_term}){conf_formula}"

        # 4. Maximum-Likelihood estimation via statsmodels structural engine
        try:
            model = smf.mixedlm(formula, data=model_data, groups=model_data[self.patient_id_col])
            fitted = model.fit()
            self.results[feature_col] = {
                'fitted': fitted,
                'target_col': target_y,
                'data': model_data,
                'shift': shift,
                'is_log': apply_log,
                'is_single_group': single_group
            }
            log_status = f"ln({feature_col} + {shift:.3f})" if apply_log else "raw"
            type_status = "Single-Group" if single_group else "Two-Group Interaction"
            print(f"[Success] LMM fitted for '{feature_col}' ({type_status}, scale: {log_status}, N = {len(model_data)}).")
        except Exception as e:
            print(f"[Error] LMM execution for '{feature_col}' failed: {e}")

    def display_summary_table(self, col):
        """
        Formats and returns parameter estimates, p-values, 95% CIs, and percentage deltas (% Delta).
        """
        if col not in self.results:
            print(f"[Warning] No fitted model found for '{col}'.")
            return None
        res_dict = self.results[col]
        fitted = res_dict['fitted']
        is_log = res_dict['is_log']
        
        ci = fitted.conf_int()
        df_res = pd.DataFrame({
            'Beta': fitted.params,
            'p-value': fitted.pvalues,
            '95% CI Lower': ci.iloc[:, 0],
            '95% CI Upper': ci.iloc[:, 1]
        })
        
        # Exponential percentage transformation is mathematically valid ONLY for log-transformed scales
        if is_log:
            fe_mask = df_res.index != 'Group Var'
            df_res['Delta (%)'] = np.nan
            df_res.loc[fe_mask, 'Delta (%)'] = (np.exp(df_res.loc[fe_mask, 'Beta']) - 1) * 100
            
        return df_res.round(3)



    def plot_spaghetti(self, metabolite_col):
        """
        Renders a single publication-grade spaghetti plot in the log-transformed scale
        showing individual patient trajectories and population-averaged LMM group trends.
        Title and legend elements are omitted for seamless multi-panel compilation.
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

        # 1. Plot individual patient trajectories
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

        # 2. Extract and plot LMM predicted trends and 95% Confidence Intervals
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

            # Render 95% CI bands
            ax.fill_between(
                time_grid, 
                log_ci_lower, 
                log_ci_upper,
                color=trend_palette[group], 
                alpha=0.15
            )
            
            # Render population fixed-effects trend line
            ax.plot(
                time_grid, 
                log_pred, 
                color=trend_palette[group],
                linewidth=3.5
            )

        # Axis typography and grid styling (Title and Legend are deleted)
        ax.set_xlabel(f"Time ({self.time_col}, days)", fontsize=11, weight='semibold')
        ax.set_ylabel(f"Log-Transformed Concentration ({target_log_col})", fontsize=11, weight='semibold')
        ax.grid(True, linestyle=':', alpha=0.6)

        plt.tight_layout()
        plt.show()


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
    
    def plot_spaghetti(self, metabolite_col):
        """
        Unified publication-grade single-panel spaghetti plot engine.
        Automatically adapts to log/raw scales and single/two-group model structures.
        Titles and legends are omitted for seamless multi-panel composition.
        """
        if metabolite_col not in self.results:
            print(f"[Warning] No fitted model found for '{metabolite_col}'.")
            return

        res_dict = self.results[metabolite_col]
        data = res_dict['data']
        fitted_model = res_dict['fitted']
        shift = res_dict['shift']
        target_col = res_dict['target_col']
        is_log = res_dict.get('is_log', True)
        is_single_group = res_dict.get('is_single_group', False)

        fig, ax = plt.subplots(figsize=(9, 6))

        # Define dynamic professional color palettes based on the cohort structure
        if is_single_group:
            palette = {0: '#2ecc71', 1: '#2ecc71'}       # Green for all single cohort profiles
            trend_palette = {0: '#1e8449', 1: '#1e8449'} # Bold green for LMM single trend
            group_list = [0]
        else:
            palette = {0: '#e74c3c', 1: '#2ecc71'}       # Red: Control, Green: MMP Modulation
            trend_palette = {0: '#c0392b', 1: '#27ae60'} # Bold variants for fixed effect curves
            group_list = [0, 1]

        # 1. Plot individual patient-level longitudinal trajectories
        for pid, p_data in data.groupby(self.patient_id_col):
            if is_single_group:
                group = 0
            else:
                group = int(p_data[self.group_col].iloc[0])
                
            color = palette.get(group, '#2ecc71')
            p_data = p_data.sort_values(by=self.time_col)
            
            ax.plot(
                p_data[self.time_col], 
                p_data[target_col],
                marker='o', 
                markersize=4.0, 
                color=color, 
                alpha=0.45,
                linewidth=0.8, 
                linestyle='-'
            )

        # 2. Extract and plot population-averaged fixed LMM trends with 95% CI
        time_grid = np.linspace(data[self.time_col].min(), data[self.time_col].max(), 100)
        mean_confounders = {conf: data[conf].mean() for conf in self.confounders if conf in data.columns}

        for group in group_list:
            pred_data = pd.DataFrame({self.time_col: time_grid})
            if not is_single_group:
                pred_data[self.group_col] = pd.Categorical([group] * len(time_grid), categories=[0, 1])
                
            for conf, val in mean_confounders.items():
                pred_data[conf] = val

            fe_formula = fitted_model.model.formula
            rhs_formula = fe_formula.split('~')[1].strip()
            X_pred = dmatrix(rhs_formula, pred_data, return_type='dataframe')

            fe_params = fitted_model.fe_params
            cov_params = fitted_model.cov_params().loc[fe_params.index, fe_params.index]

            # Project matrix estimations directly onto the fitted scale (either log or raw)
            pred_link = np.dot(X_pred, fe_params)
            pred_se = np.sqrt(np.diag(np.dot(np.dot(X_pred, cov_params), X_pred.T)))

            ci_lower_link = pred_link - 1.96 * pred_se
            ci_upper_link = pred_link + 1.96 * pred_se

            # Render 95% Confidence Interval bands
            ax.fill_between(
                time_grid, 
                ci_lower_link, 
                ci_upper_link,
                color=trend_palette.get(group, '#27ae60'), 
                alpha=0.14
            )
            
            # Render fixed-effects linear trajectory trend line
            ax.plot(
                time_grid, 
                pred_link, 
                color=trend_palette.get(group, '#27ae60'),
                linewidth=3.5
            )

        # 3. Apply high-precision academic grid and typography styling
        scale_label = f"Log-Transformed ({target_col})" if is_log else f"Raw Level ({target_col})"
        ax.set_xlabel(f"Time ({self.time_col}, days)", fontsize=11, weight='semibold')
        ax.set_ylabel(scale_label, fontsize=11, weight='semibold')
        ax.grid(True, linestyle=':', alpha=0.6)

        plt.tight_layout()
        plt.show()

    def plot_coefficients_heatmap(self, metabolites_list=None, figsize=None, cmap="coolwarm", annot_fontsize=12):
        """
        Dual-mode summary engine:
        1. Compiles and returns a DataFrame with raw unscaled LMM regression parameters and 95% CIs.
        2. Renders a publication-grade heatmap using percentage daily changes (for log models) 
           or raw steps (for linear models), mapped linearly from max to min (Red = increase, Blue = decrease).
        """
        if metabolites_list is None:
            metabolites_list = list(self.results.keys())

        valid_metabolites = [m for m in metabolites_list if m in self.results]
        if not valid_metabolites:
            print("[Warning] No fitted models available for summary generation.")
            return pd.DataFrame()

        def get_stars(p):
            if pd.isna(p): return ""
            if p < 0.01: return " **"
            if p < 0.05: return " *"
            return ""

        records = []
        heatmap_coef_rows = []
        heatmap_annot_rows = []

        name_mapping = {
            "Intercept": "Intercept",
            f"C({self.group_col})[T.1]": "MMP Modulation",
            f"{self.group_col}": "MMP Modulation",
            self.time_col: "Time (days)" if self.time_col == "timepoint" else self.time_col,
            f"{self.time_col}:C({self.group_col})[T.1]": "Time * MMP Modulation",
            f"C({self.group_col})[T.1]:{self.time_col}": "Time * MMP Modulation",
        }

        for m in valid_metabolites:
            res = self.results[m]
            fitted = res['fitted']
            is_log = res['is_log']
            is_single_group = res['is_single_group']

            # --- MODE 1: Extract Raw Parameters for DataFrame Output ---
            beta_0 = fitted.fe_params.get('Intercept', 0.0)
            p_0 = fitted.pvalues.get('Intercept', np.nan)
            ci_0 = fitted.conf_int().loc['Intercept']
            intercept_str = f"{beta_0:.3f} ({ci_0.iloc[0]:.3f} to {ci_0.iloc[1]:.3f}){get_stars(p_0)}"

            beta_time = fitted.fe_params.get(self.time_col, 0.0)
            p_time = fitted.pvalues.get(self.time_col, np.nan)
            ci_time = fitted.conf_int().loc[self.time_col]
            time_g0_str = f"{beta_time:.3f} ({ci_time.iloc[0]:.3f} to {ci_time.iloc[1]:.3f}){get_stars(p_time)}"
            
            group_term = f"C({self.group_col})[T.1]"
            if group_term in fitted.fe_params and not is_single_group:
                beta_g = fitted.fe_params[group_term]
                p_g = fitted.pvalues[group_term]
                ci_g = fitted.conf_int().loc[group_term]
                group_baseline_str = f"{beta_g:.3f} ({ci_g.iloc[0]:.3f} to {ci_g.iloc[1]:.3f}){get_stars(p_g)}"
            else:
                group_baseline_str = "N/A"

            int_term_list = [k for k in fitted.fe_params.index if f"{self.time_col}:" in k or f":{self.time_col}" in k]
            
            if int_term_list and not is_single_group:
                int_term = int_term_list[0]
                beta_int = fitted.fe_params[int_term]
                p_int = fitted.pvalues[int_term]
                ci_int = fitted.conf_int().loc[int_term]
                interaction_str = f"{beta_int:.3f} ({ci_int.iloc[0]:.3f} to {ci_int.iloc[1]:.3f}){get_stars(p_int)}"
                
                beta_g1 = beta_time + beta_int
                try:
                    hypothesis = f"{self.time_col} + {int_term} = 0"
                    wald_res = fitted.wald_test(hypothesis)
                    p_g1 = float(np.squeeze(wald_res.pvalue))
                    cov_matrix = fitted.cov_params()
                    se_g1 = np.sqrt(cov_matrix.loc[self.time_col, self.time_col] + 
                                    cov_matrix.loc[int_term, int_term] + 
                                    2 * cov_matrix.loc[self.time_col, int_term])
                    time_g1_str = f"{beta_g1:.3f} ({beta_g1 - 1.96 * se_g1:.3f} to {beta_g1 + 1.96 * se_g1:.3f}){get_stars(p_g1)}"
                except Exception:
                    time_g1_str = f"{beta_g1:.3f} (N/A)"
            else:
                interaction_str = "N/A"
                time_g1_str = time_g0_str if is_single_group else "N/A"

            records.append({
                'Biomarker / Index': m,
                'Scale / Design': f"{'Log' if is_log else 'Raw'} ({'Single' if is_single_group else 'Two'}-Group)",
                'Baseline Intercept (Beta 0)': intercept_str,
                'Group Baseline Diff (Beta 2)': group_baseline_str,
                'Daily Slope, Control (Beta 1)': "N/A" if is_single_group else time_g0_str,
                'Daily Slope, Modulation (Beta 1 + Beta 3)': time_g1_str,
                'Interaction Effect (Beta 3)': interaction_str
            })

            # --- MODE 2: Exponentiation and Formatting for Heatmap Matrix ---
            hm_coef_dict = {}
            hm_annot_dict = {}
            
            for param in fitted.fe_params.index:
                col_title = name_mapping.get(param, param)
                val = fitted.fe_params[param]
                p_val = fitted.pvalues[param]
                stars = get_stars(p_val)
                
                # Apply anti-log transformation ONLY where log scale was utilized
                if is_log:
                    scaled_val = (np.exp(val) - 1) * 100
                    cell_text = f"{scaled_val:+.1f}%{stars}"
                else:
                    scaled_val = val
                    cell_text = f"{scaled_val:+.2f}{stars}"
                    
                hm_coef_dict[col_title] = scaled_val
                hm_annot_dict[col_title] = cell_text
                
            heatmap_coef_rows.append(pd.Series(hm_coef_dict, name=m))
            heatmap_annot_rows.append(pd.Series(hm_annot_dict, name=m))

        # --- GENERATE AND RENDER HEATMAP ---
        df_coef_hm = pd.DataFrame(heatmap_coef_rows).fillna(0.0)
        df_annot_hm = pd.DataFrame(heatmap_annot_rows).fillna("")

        if figsize is None:
            figsize = (max(14, df_coef_hm.shape[1] * 3.5), max(7, len(valid_metabolites) * 1.2 + 2))

        fig, ax = plt.subplots(figsize=figsize)
        
        # Continuous linear scale normalized using symmetric bounds anchored at exactly zero
        max_abs_val = max(abs(df_coef_hm.values.min()), abs(df_coef_hm.values.max()))
        norm = TwoSlopeNorm(vcenter=0.0, vmin=-max_abs_val, vmax=max_abs_val)

        sns.heatmap(
            df_coef_hm, annot=df_annot_hm, fmt="", cmap=cmap, norm=norm,
            cbar_kws={"label": "Daily Relative Change (%) / Absolute Step", "shrink": 0.85},
            linewidths=0.8, linecolor="grey",
            annot_kws={"fontsize": annot_fontsize, "weight": "semibold"}, ax=ax
        )

        ax.set_title("LMM Fixed Effects Summary Atlas", fontsize=15, pad=18, weight="bold")
        plt.xticks(rotation=25, ha="right", fontsize=11, weight="semibold")
        plt.yticks(rotation=0, fontsize=11, weight="semibold")
        plt.tight_layout()
        plt.show()

        # Return the unscaled raw database tracking DataFrame
        summary_df = pd.DataFrame(records).set_index('Biomarker / Index')
        return summary_df






