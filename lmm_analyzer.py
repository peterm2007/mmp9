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

    def fit_model(self, feature_col, apply_log=True, single_group=False, target_group=1):
        """
        Unified LMM Fitting Engine.
        Supports binary log-transformation switch and dynamic structural toggling 
        between single-cohort models and two-group interaction specifications.
        When single_group=True, strictly filters data for target_group (default: 1, Modulation).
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

        # 2. Compile analytical columns needed
        cols_needed = [target_y, self.time_col, self.patient_id_col]
        if not single_group:
            cols_needed.append(self.group_col)
        cols_needed += [c for c in self.confounders if c in self.df.columns]
        
        # 3. Фильтрация данных: при single_group=True оставляем ТОЛЬКО целевую группу
        if single_group:
            model_data = self.df[self.df[self.group_col] == target_group].dropna(subset=cols_needed).copy()
        else:
            model_data = self.df.dropna(subset=cols_needed).copy()

        # 4. Dynamic syntax formula composition with safe Patsy parsing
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

        # 5. Maximum-Likelihood estimation via statsmodels structural engine
        try:
            model = smf.mixedlm(formula, data=model_data, groups=model_data[self.patient_id_col])
            fitted = model.fit()
            self.results[feature_col] = {
                'fitted': fitted,
                'target_col': target_y,
                'data': model_data,
                'shift': shift,
                'is_log': apply_log,
                'is_single_group': single_group,
                'target_group': target_group if single_group else None
            }
            log_status = f"ln({feature_col} + {shift:.3f})" if apply_log else "raw"
            type_status = f"Single-Group (Group {target_group})" if single_group else "Two-Group Interaction"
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
        Unified publication-grade single-panel spaghetti plot engine.
        Automatically adapts to log/raw scales and single/two-group model structures.
        When single_group=True, strictly visualizes ONLY patients from the target group in green.
        """
        if metabolite_col not in self.results:
            print(f"[Warning] No fitted model found for '{metabolite_col}'.")
            return

        res_dict = self.results[metabolite_col]
        data = res_dict['data']
        fitted_model = res_dict['fitted']
        target_col = res_dict['target_col']
        is_log = res_dict.get('is_log', True)
        is_single_group = res_dict.get('is_single_group', False)

        fig, ax = plt.subplots(figsize=(9, 6))

        # Палитры и список отображаемых групп
        if is_single_group:
            palette = {0: '#2ecc71', 1: '#2ecc71'}       # Исключительно зелёный цвет
            trend_palette = {0: '#1e8449', 1: '#1e8449'} # Тёмно-зелёный тренд
            group_list = [res_dict.get('target_group', 1)]
        else:
            palette = {0: '#e74c3c', 1: '#2ecc71'}       # 0: Контроль (красный), 1: Модуляция (зелёный)
            trend_palette = {0: '#c0392b', 1: '#27ae60'}
            group_list = [0, 1]

        # 1. Отрисовка индивидуальных линий пациентов
        for pid, p_data in data.groupby(self.patient_id_col):
            if is_single_group:
                group = res_dict.get('target_group', 1)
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

        # 2. Расчет и нанесение фиксированных трендов LMM с 95% ДИ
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

            pred_link = np.dot(X_pred, fe_params)
            pred_se = np.sqrt(np.diag(np.dot(np.dot(X_pred, cov_params), X_pred.T)))

            ci_lower_link = pred_link - 1.96 * pred_se
            ci_upper_link = pred_link + 1.96 * pred_se

            # Доверительный интервал 95%
            ax.fill_between(
                time_grid, 
                ci_lower_link, 
                ci_upper_link,
                color=trend_palette.get(group, '#27ae60'), 
                alpha=0.14
            )
            
            # Линия фиксированного тренда
            ax.plot(
                time_grid, 
                pred_link, 
                color=trend_palette.get(group, '#27ae60'),
                linewidth=3.5
            )

        # 3. Оформление осей без заголовка и легенды
        scale_label = f"Log-Transformed ({target_col})" if is_log else f"Raw Level ({target_col})"
        ax.set_xlabel(f"Time ({self.time_col}, days)", fontsize=11, weight='semibold')
        ax.set_ylabel(scale_label, fontsize=11, weight='semibold')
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

    def _extract_model_metrics(self, m):
        """Internal helper: extracts parameters, covariance-adjusted net slope, and p-values."""
        from scipy import stats
        res = self.results[m]
        fitted = res["fitted"]
        is_single = res.get("is_single_group", False)
        fe, pvals, conf, cov = fitted.fe_params, fitted.pvalues, fitted.conf_int(), fitted.cov_params()

        beta_time = fe.get(self.time_col, 0.0)
        p_time = pvals.get(self.time_col, np.nan)

        int_terms = [k for k in fe.index if f"{self.time_col}:" in k or f":{self.time_col}" in k]
        if int_terms and not is_single:
            int_key = int_terms[0]  # Strict string extraction (fixes previous list bug)
            beta_int, p_int = fe[int_key], pvals[int_key]
            beta_mod = beta_time + beta_int
            var_sum = cov.loc[self.time_col, self.time_col] + cov.loc[int_key, int_key] + 2 * cov.loc[self.time_col, int_key]
            se_mod = float(np.sqrt(max(var_sum, 0.0)))
            p_mod = float(2 * (1 - stats.norm.cdf(abs(beta_mod / se_mod)))) if se_mod > 0 else np.nan
            ci_mod = (beta_mod - 1.96 * se_mod, beta_mod + 1.96 * se_mod)
        else:
            int_key, beta_int, p_int = None, 0.0, np.nan
            beta_mod, p_mod = beta_time, p_time
            ci_mod = tuple(conf.loc[self.time_col]) if self.time_col in fe.index else (np.nan, np.nan)

        has_creat = "Creatinine" in fe.index
        return {
            "fitted": fitted, "fe": fe, "pvals": pvals, "conf": conf,
            "is_log": res.get("is_log", True), "is_single": is_single,
            "beta_time": beta_time, "p_time": p_time,
            "int_key": int_key, "beta_int": beta_int, "p_int": p_int,
            "beta_mod": beta_mod, "p_mod": p_mod, "ci_mod": ci_mod,
            "has_creat": has_creat,
            "beta_creat": fe.get("Creatinine", 0.0),
            "p_creat": pvals.get("Creatinine", np.nan)
        }

    def get_raw_summary_table(self, metabolites_list=None):
        """1. Returns a clean DataFrame of unscaled coefficients paired with exact p-value columns."""
        valid = [m for m in (metabolites_list or self.results.keys()) if m in self.results]
        time_lbl = "Time (days)" if self.time_col == "timepoint" else self.time_col
        fmt_p = lambda p: "N/A" if pd.isna(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")

        rows = []
        for m in valid:
            d = self._extract_model_metrics(m)
            fe, pvals, conf = d["fe"], d["pvals"], d["conf"]

            def fmt_term(key, dec=2):
                if not key or key not in fe.index:
                    return "N/A", "N/A"
                lo, hi = conf.loc[key, 0], conf.loc[key, 1]
                return f"{fe[key]:.{dec}f} ({lo:.{dec}f} - {hi:.{dec}f})", fmt_p(pvals[key])

            grp_key = next((k for k in [f"C({self.group_col})[T.1]", self.group_col] if k in fe.index), None)
            ic_v, ic_p = fmt_term("Intercept")
            gr_v, gr_p = ("N/A", "N/A") if d["is_single"] else fmt_term(grp_key)
            tm_v, tm_p = ("N/A", "N/A") if d["is_single"] else fmt_term(self.time_col)
            in_v, in_p = ("N/A", "N/A") if d["is_single"] else fmt_term(d["int_key"])
            cr_v, cr_p = fmt_term("Creatinine", dec=3)

            lo_m, hi_m = d["ci_mod"]
            mod_v = f"{d['beta_mod']:.2f} ({lo_m:.2f} - {hi_m:.2f})" if not pd.isna(lo_m) else "N/A"

            rows.append(pd.Series({
                "Intercept": ic_v, "Intercept p-value": ic_p,
                "MMP Modulation": gr_v, "MMP Modulation p-value": gr_p,
                time_lbl: tm_v, f"{time_lbl} p-value": tm_p,
                "Time * MMP Modulation": in_v, "Time * MMP Modulation p-value": in_p,
                "Modulation Net Slope": mod_v, "Modulation Net Slope p-value": fmt_p(d["p_mod"]),
                "Creatinine": cr_v, "Creatinine p-value": cr_p,
                "Log-Likelihood": f"{d['fitted'].llf:.2f}",
                "Convergence": str(getattr(d["fitted"], "converged", True))
            }, name=m))

        return pd.DataFrame(rows)

    def plot_coefficients_heatmap(self, metabolites_list=None, figsize=None, cmap="coolwarm", annot_fontsize=11):
        """2. Renders the publication-grade heatmap of daily % shifts and renal clearance impact."""
        from matplotlib.colors import TwoSlopeNorm
        import seaborn as sns
        import matplotlib.pyplot as plt

        valid = [m for m in (metabolites_list or self.results.keys()) if m in self.results]
        if not valid:
            return
        stars = lambda p: "" if pd.isna(p) else (" **" if p < 0.01 else (" *" if p < 0.05 else ""))

        hm_vals, hm_txt = [], []
        for m in valid:
            d = self._extract_model_metrics(m)
            sc, sm, si, scr = stars(d["p_time"]), stars(d["p_mod"]), stars(d["p_int"]), stars(d["p_creat"])

            if d["is_log"]:
                vc = (np.exp(d["beta_time"]) - 1) * 100
                vm = (np.exp(d["beta_mod"]) - 1) * 100
                vi = (np.exp(d["beta_int"]) - 1) * 100
                vcr = (np.exp(d["beta_creat"] * 10.0) - 1) * 100 if d["has_creat"] else np.nan
                u, fmt = "%", ".1f"
            else:
                vc, vm, vi = d["beta_time"], d["beta_mod"], d["beta_int"]
                vcr = d["beta_creat"] * 10.0 if d["has_creat"] else np.nan
                u, fmt = "", ".2f"

            tc = "N/A" if d["is_single"] else f"{vc:+{fmt}}{u}{sc}"
            tm = f"{vm:+{fmt}}{u}{sm}" if d["is_single"] else f"{vm:+{fmt}}{u}{sm} ({vi:+{fmt}}{u}{si})"
            tcr = f"{vcr:+{fmt}}{u}{scr}" if d["has_creat"] else "N/A"

            cols = ["Daily Change (Control)", "Daily Change (Modulation)", "Creatinine (+10 µmol/L)"]
            hm_vals.append(pd.Series([np.nan if d["is_single"] else vc, vm, vcr], index=cols, name=m))
            hm_txt.append(pd.Series([tc, tm, tcr], index=cols, name=m))

        df_v, df_t = pd.DataFrame(hm_vals), pd.DataFrame(hm_txt)
        lim = max(np.nanmax(np.abs(df_v.values)), 1.0)
        fig, ax = plt.subplots(figsize=figsize or (12, max(5, len(valid) * 0.9 + 1.5)))

        sns.heatmap(
            df_v, annot=df_t, fmt="", cmap=cmap, norm=TwoSlopeNorm(0.0, -lim, lim),
            cbar_kws={"label": "Rate of Change (%) / Absolute Step", "shrink": 0.8},
            linewidths=0.8, linecolor="lightgrey", annot_kws={"fontsize": annot_fontsize, "weight": "semibold"}, ax=ax
        )
        ax.set_title("Longitudinal Dynamics by Treatment Cohort and Renal Clearance Impact", fontsize=14, weight="bold", pad=15)
        ax.set_ylabel("Biomarkers & Indices", fontsize=12, weight="bold")
        plt.xticks(rotation=0, fontsize=11, weight="semibold")
        plt.yticks(rotation=0, fontsize=11, weight="semibold")
        plt.figtext(0.5, -0.05, "* p < 0.05, ** p < 0.01. Annotation: Group Rate (Interaction Added Rate) | Creatinine: shift per +10 µmol/L", ha="center", fontsize=10, style="italic")
        plt.tight_layout()
        plt.show()










