#==================================================================================================================
# - 1. Import
#==================================================================================================================
import pandas as pd
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, expit
import scipy.stats as stats
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold

# Set seed for reproducibility
np.random.seed(33+1)

#==================================================================================================================
# - 2. Read Data
#==================================================================================================================
years = 1
# data = pd.read_csv('Data/Model_Input/Uheld.csv')
data = pd.read_csv('Data/Model_Input/Uheld_2023_v5.csv')

# Set exposure (vehicle km)
data['exposure_vehicle_km'] = years * (data['Traf_Car_Van'] + data['Traf_Truck']) * data['Length']

# Use exposure
data['Personskade_rate']   = data['Personskade']   / data['exposure_vehicle_km']
data['Materielskade_rate'] = data['Materielskade'] / data['exposure_vehicle_km']

# Feature engineering
data['Frac_Truck']        = data['Traf_Truck'] / (data['Traf_Car_Van'] + data['Traf_Truck'])
data['SpeedDiff_Car_Van'] = data['FreeSpeed'] - data['AvgSpeed_Car_Van']
data['SpeedDiff_Truck']   = np.minimum(data['FreeSpeed'], 80) - data['AvgSpeed_Truck']
data['occupancy']         = (data['Lanes'] * data['LaneHC']) / (data['Traf_Car_Van'] + 3 * data['Traf_Truck'])

#==================================================================================================================
# - 3. Functions
#==================================================================================================================

def zinb2_loglik(params, X_count, X_zero, y, exposure, penalty='l2', lambda_= 0.1):
    """
    Negative log-likelihood for Zero-Inflated NB2 model with different design matrices.
    params = [beta (k_c), gamma (k_z), log_alpha]
    """
    EPS = 1e-12
    n, k_c = X_count.shape
    _, k_z = X_zero.shape

    beta   = params[:k_c]
    gamma  = params[k_c:k_c + k_z]
    log_a  = params[-1]
    alpha  = np.exp(log_a) + EPS        # > 0
    r      = 1.0 / alpha                # NB 'size'

    # Mean with exposure: mu = exp(X_count @ beta) * exposure
    eta = X_count @ beta + np.log(exposure + EPS)
    mu  = np.exp(eta)

    # Zero-inflation probability: pi = logistic(X_zero @ gamma)
    pi = expit(X_zero @ gamma)

    # NB2 log pmf (mean mu, dispersion alpha -> size r=1/alpha, p=r/(r+mu))
    log_r = np.log(r + EPS)
    log_r_plus_mu = np.log(r + mu + EPS)
    log_nb = (
        gammaln(y + r)
        - gammaln(r)
        - gammaln(y + 1)
        + r * (log_r - log_r_plus_mu)
        + y * (np.log(mu + EPS) - log_r_plus_mu)
    )

    # y == 0 branch
    log_nb0 = r * (log_r - log_r_plus_mu)

    ll = np.empty_like(mu)
    zero = (y == 0)
    ll[zero]  = np.log(pi[zero] + (1.0 - pi[zero]) * np.exp(log_nb0[zero]) + EPS)
    ll[~zero] = np.log(1.0 - pi[~zero] + EPS) + log_nb[~zero]

    NLL = -np.sum(ll)

    # optional penalties
    if penalty == 'l1' and lambda_ > 0:
        NLL += lambda_ * np.sum(np.abs(params))
    elif penalty == 'l2' and lambda_ > 0:
        NLL += lambda_ * np.sum(params**2)

    return NLL

def avg_loglik_ZINB2(params, X_count, X_zero, y, exposure):
    """
    Average log-likelihood per observation for ZINB2.
    """
    NLL = zinb2_loglik(params, X_count, X_zero, y, exposure)
    return -NLL / len(y)


def var_extract(data,
                accident_type,
                cont_cols_count=['Frac_Truck', 'SpeedDiff_Car_Van', 'SpeedDiff_Truck', 'Lanes'],
                cat_cols_count=['URBAN', 'Region Hovedstaden', 'Region Sjælland',
                                'Region Syddanmark', 'Region Midtjylland', 'Region Nordjylland',
                                'Merging', 'Diverging'],
                cont_cols_zero=['Frac_Truck', 'Lanes'],
                cat_cols_zero=['URBAN', 'Merging', 'Diverging']):
    
    data_filtered = data.copy()
    if data_filtered.empty:
        raise ValueError("No data for this accident_type.")
    
    # Count part
    param_names_count = ['Intercept'] + cont_cols_count + cat_cols_count
    Xc = pd.concat([data_filtered[cont_cols_count], data_filtered[cat_cols_count]], axis=1)
    Xc.insert(0, 'Intercept', 1)
    X_count = Xc.values

    # Zero part
    param_names_zero = ['Intercept'] + cont_cols_zero + cat_cols_zero
    Xz = pd.concat([data_filtered[cont_cols_zero], data_filtered[cat_cols_zero]], axis=1)
    Xz.insert(0, 'Intercept', 1)
    X_zero = Xz.values

    exposure = data_filtered['exposure_vehicle_km'].values
    y = data_filtered[accident_type].values
    
    return y, X_count, X_zero, exposure, param_names_count, param_names_zero


def Estimate_params(data, accident_type, lambda_ = 0.1, penalty='l2'):
    
    y, X_count, X_zero, exposure, param_names_count, param_names_zero = var_extract(data, accident_type)
    k_c = X_count.shape[1]
    k_z = X_zero.shape[1]

    # init: count intercept ~ 1, zero part ~ -1, log_alpha ~ 0
    init_params = np.zeros(k_c + k_z + 1)
    init_params[0]    = 1.0
    init_params[k_c]  = -1.0
    init_params[-1]   = 0.0   # log_alpha

    result = minimize(
        zinb2_loglik, init_params, args=(X_count, X_zero, y, exposure, penalty, lambda_),
        method='L-BFGS-B',
        bounds=[(None, None)] * (k_c + k_z) + [(None, None)],
        tol=1e-8,
        options={'maxfun': 100000, 'maxiter': 100000}
    )

    if not result.success:
        raise RuntimeError("MLE failed: " + result.message)
    
    beta_hat       = result.x[:k_c]
    gamma_hat      = result.x[k_c:k_c + k_z]
    log_alpha_hat  = result.x[-1]
    alpha_hat      = np.exp(log_alpha_hat)

    return beta_hat, gamma_hat, alpha_hat, param_names_count, param_names_zero


# -------- ZINB2 CDF & RQR (for validation) ------------------------------------

def zinb2_cdf(y, mu, pi, alpha):
    """
    ZINB2 CDF at integer y for arrays (broadcasting).
    NB part uses r = 1/alpha, p = r/(r+mu).
    """
    r = 1.0 / (alpha + 1e-12)
    p = r / (r + mu + 1e-12)
    # SciPy nbinom.cdf(y, n=r, p=p) with mean r(1-p)/p = mu
    cdf = np.where(
        y < 0, 0.0,
        pi + (1.0 - pi) * stats.nbinom.cdf(y, r, p)
    )
    return cdf

def RQR_ZINB2(y, mu, pi, alpha):
    """
    Randomized Quantile Residuals for ZINB2.
    """
    lower = zinb2_cdf(y - 1, mu, pi, alpha)
    upper = zinb2_cdf(y,     mu, pi, alpha)
    # uniform draw in [F(y-1), F(y)]
    u = np.random.uniform(lower, upper)
    return stats.norm.ppf(u)


# -------- Stats tests ---------------------------------------------------------

def t_test(rqr, only_p_val=False):
    stat, p_val = stats.ttest_1samp(rqr, popmean=0)
    return p_val if only_p_val else (stat, p_val)

def chi2_test(rqr, only_p_val=False):
    n = len(rqr)
    sample_var = np.var(rqr, ddof=1)
    stat = (n - 1) * sample_var
    df = n - 1
    p_val = 2 * min(stats.chi2.cdf(stat, df), 1 - stats.chi2.cdf(stat, df))
    return p_val if only_p_val else (stat, p_val)

def KS_test(rqr, only_p_val=False):
    stat, p_val = stats.kstest(rqr, 'norm')
    return p_val if only_p_val else (stat, p_val)

# -------- Validation plotting -------------------------------------------------

def Validation_plot(rqr, mu_hat, pi_hat, accident_type, fold = None):
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))

    stats.probplot(rqr, dist="norm", plot=axs[0])
    axs[0].set_title('QQ-plot (RQRs)')

    axs[1].hist(rqr, bins=30, edgecolor='k', alpha=0.7, density=True)
    x = np.linspace(-4, 4, 500)
    axs[1].plot(x, stats.norm.pdf(x), 'r--')
    axs[1].set_title('Histogram (RQRs)')
    axs[1].set_xlabel('RQR')
    axs[1].set_ylabel('Density')

    axs[2].scatter((1.0 - pi_hat) * mu_hat, rqr, alpha=0.5)
    axs[2].axhline(0, color='red', linestyle='--')
    axs[2].set_title('RQR vs. Fitted Values')
    axs[2].set_xlabel('Fitted count $(1 - \\pi) \\hat{\\mu}$')
    axs[2].set_ylabel('RQR')
    if fold is not None:
        plt.suptitle(f"{accident_type} — Fold {fold}", fontsize=16)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(f'Results/Figures/{accident_type}_{fold}_ZINB2.PNG')
    else:
        plt.suptitle(f"{accident_type}", fontsize=16)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(f'Results/Figures/{accident_type}_all_ZINB2.PNG')       
    plt.show()

def Get_lambda(data, accident_type, lambdas=np.logspace(-3, 3, 10), k=5):

    # Dummy array to define fold indices
    n_samples = len(data)
    dummy_idx = np.arange(n_samples)
    
    RMSE_per_lambda = []
    kf = KFold(n_splits=k, shuffle=True, random_state=33)

    for lam in lambdas:
        RMSE_inner = []

        for train_idx, test_idx in kf.split(dummy_idx):
            # Slice dataframe for current fold
            train_data = data.iloc[train_idx].copy()
            test_data  = data.iloc[test_idx].copy()
            
            # Fit model
            beta_hat, gamma_hat, alpha_hat, names_count, names_zero = Estimate_params(
                train_data, accident_type, lambda_=lam, penalty='l2'
            )
            
            # Extract variables for validation
            y, X_count, X_zero, exposure, _, _ = var_extract(test_data, accident_type)
            
            # Predictions
            eta_count = X_count @ beta_hat
            mu_hat    = exposure * np.exp(eta_count)
            eta_zero  = X_zero @ gamma_hat
            pi_hat    = expit(eta_zero)
            predicted = (1.0 - pi_hat) * mu_hat
            
            # Compute RMSE for this fold
            RMSE_inner.append(np.sqrt(np.mean((predicted - y)**2)))

        # Average RMSE across inner folds
        RMSE_per_lambda.append(np.mean(RMSE_inner))
    
    # Select lambda with lowest RMSE
    best_lambda = lambdas[np.argmin(RMSE_per_lambda)]
    return best_lambda


#==================================================================================================================
# - 4. MODEL VALIDATION
#==================================================================================================================

params_records   = []   # to store parameters
summary_records  = []   # to store totals and avg_ll
p_value_records  = []   # to store p-values

accident_types = ['Personskade', 'Materielskade']

for accident_type_idx, accident_type in enumerate(accident_types):
    # Extract response once (for splitting)
    y_all, X_count_all, X_zero_all, exposure_all, _, _ = var_extract(data, accident_type)

    kf = KFold(n_splits=5, shuffle=True, random_state=42+1)
    
    # store all fold predictions and observed
    all_observed = []
    all_predicted = []
    
    for fold, (train_idx, test_idx) in enumerate(kf.split(y_all), 1):
        print(f"\n=== {accident_type} | Fold {fold} ===")

        # Use iloc to slice the original dataframe
        train_data = data.iloc[train_idx].copy()
        test_data  = data.iloc[test_idx].copy()
        
        # Get optimal lambda
        best_lambda = Get_lambda(train_data, accident_type)
        
        # Fit on training fold
        beta_hat, gamma_hat, alpha_hat, names_count, names_zero = Estimate_params(train_data, accident_type, lambda_= best_lambda, penalty='l2')
        
        # Validation on test fold
        y, X_count, X_zero, exposure, _, _ = var_extract(test_data, accident_type)

        eta_count = X_count @ beta_hat
        mu_hat    = exposure * np.exp(eta_count)

        eta_zero  = X_zero @ gamma_hat
        pi_hat    = expit(eta_zero)
        
        observed  = y
        predicted = (1.0 - pi_hat) * mu_hat
        
        # Collect for all-fold metrics
        all_observed.append(observed)
        all_predicted.append(predicted)
        
        observed_total  = np.sum(observed)
        predicted_total = np.sum(predicted)
        RMSE = np.sqrt(np.mean((predicted-observed)**2))
        MAE = np.mean(np.abs(predicted-observed))
        print(f"Observed={observed_total:.1f}, Predicted={predicted_total:.1f}")
        
        # RQR
        rqr = RQR_ZINB2(y, mu_hat, pi_hat, alpha_hat)
        
        Validation_plot(rqr, mu_hat, pi_hat, accident_type, fold)
        # add param to params_records
        params_hat = np.concatenate([beta_hat, gamma_hat, [np.log(alpha_hat)], [best_lambda]])
        # Append _X to count names, _Z to zero names, keep log_alpha as is
        param_names = [name + '_X' for name in names_count] + [name + '_Z' for name in names_zero] + ['log_alpha', 'l2-param']
        
        # Create row dictionary
        row = {
            'AccidentType': accident_type,
            'Fold': fold,
        }
        row.update({name: val for name, val in zip(param_names, params_hat)})
                
        params_records.append(row)

        
        # --- Store totals and avg_ll ---
        summary_records.append({
            'AccidentType': accident_type,
            'Fold': fold,
            'ObservedTotal': observed_total,
            'PredictedTotal': predicted_total,
            'Error' : np.abs(observed_total - predicted_total),
            'RMSE' : RMSE,
            'MAE' : MAE
        })
        p_value_records.append({
            'AccidentType': accident_type,
            'Fold': fold,
            'T-test':   t_test(rqr, only_p_val=True),
            'Chi2-test': chi2_test(rqr, only_p_val=True),
            'KS-test':   KS_test(rqr, only_p_val=True)
        })
    # --- Aggregate across all folds for this accident type ---
    all_observed = np.concatenate(all_observed)
    all_predicted = np.concatenate(all_predicted)
    summary_records.append({
        'AccidentType': accident_type,
        'Fold': 'All',
        'ObservedTotal': np.sum(all_observed),
        'PredictedTotal': np.sum(all_predicted),
        'Error' : np.abs(np.sum(all_observed) - np.sum(all_predicted)),
        'RMSE': np.sqrt(np.mean((all_predicted-all_observed)**2)),
        'MAE': np.mean(np.abs(all_predicted-all_observed))
    })

    #=================================================================================================================
    # - 4. PARAMETER ESTIMATION (FINAL)
    #=================================================================================================================

    # Extract response
    y, X_count, X_zero, exposure, _, _ = var_extract(data, accident_type)
    
    # Get optimal lambda
    best_lambda = Get_lambda(data, accident_type)
    # Fit
    beta_hat, gamma_hat, alpha_hat, names_count, names_zero = Estimate_params(data, accident_type, lambda_= best_lambda, penalty='l2')

    # add param to params_records
    params_hat = np.concatenate([beta_hat, gamma_hat, [np.log(alpha_hat)], [best_lambda]])
    param_names = [name + '_X' for name in names_count] + [name + '_Z' for name in names_zero] + ['log_alpha', 'l2-param']
    
    # Create row dictionary
    row = {
        'AccidentType': accident_type,
        'Fold': None,
    }
    row.update({name: val for name, val in zip(param_names, params_hat)})
            
    params_records.append(row)

params_records = pd.DataFrame(params_records)
params_records.to_csv('Results/ZINB2_params_cross_validation.csv',index=None)
summary_records = pd.DataFrame(summary_records)
summary_records.to_csv('Results/ZINB2_summary_cross_validation.csv',index=None)
p_value_records = pd.DataFrame(p_value_records)
p_value_records.to_csv('Results/ZINB2_p_values_cross_validation.csv',index=None)
