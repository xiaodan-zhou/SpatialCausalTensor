import os
import platform
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import kneighbors_graph
import math
import numpy as np
from scipy.linalg import lstsq
import pickle
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

system_name = platform.system()
if system_name == "Darwin":  # Mac
    ############## Local PC PyCharm Project ############
    from src.src import *
    from src.utils import *
    job_index = 0
    project_folder = os.getcwd()
else:
    ################### HPC Environment ################
    from src import *
    from utils import *
    job_index = os.getenv('LSB_JOBINDEX')
    job_index = int(job_index) - 1
    project_folder = '/share/bjreich/xzhou34/Spatial_Causal_Tensor'
    ####################################################

########################################################################################################################
# Job Creation
########################################################################################################################
N = 5495 # manual set, just for convenience
nb = 4
spatial = True
max_eigen = 100
pct_eigen_list = (np.array(np.arange(1, max_eigen+1) / N)).tolist()
more_covariate = False
weight = 'logit'
truncation = 0.01

cases = []
for r1 in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:
    for r2 in [1, 2, 3]:
        for r3 in [1, 2, 3, 4, 5]:
            if r1*r2*r3 <= 52:
                r1_list = [r1]
                r2_list = [r2]
                r3_list = [r3]
                cases.extend([
                    ['Spatial-Tensor', r1_list, r2_list, r3_list, nb, more_covariate, spatial, pct_eigen_list, weight],
                ])

# Model parameters
stepsize = 0.05
max_niter = 10000
tol = 1e-5
n_cv = 5
n_cf = 5
verbose = True

# Output path setup
outpath = os.getcwd() + f'/output/PFAS/'
os.makedirs(outpath, exist_ok=True)

########################################################################################################################
# Job Creation
########################################################################################################################
jobs = cases

num_jobs = 200
jobs_batch = [[] for _ in range(num_jobs)]
for idx, job in enumerate(jobs):
    jobs_batch[idx % num_jobs].append(job)

job_counts = [len(batch) for batch in jobs_batch]
print(f"Jobs per batch: {job_counts}")
print(f"Total jobs distributed: {sum(job_counts)}")


########################################################################################################################
# Execute Jobs
########################################################################################################################
jobs_to_execute = jobs_batch[job_index]
results = []
for a_job in jobs_to_execute:
    print(f'Running case: {a_job}')
    case_id, r1_list, r2_list, r3_list, nb, more_covariate, spatial, pct_eigen_list, weight = a_job

    ####################################################################################################################
    # Load Data
    ####################################################################################################################
    with open(project_folder + f'/data/pfas_all.pkl', 'rb') as file:
        data = pickle.load(file)

    data['Z']['pct_over_65'] = data['Z']['pct_male_over_65'] + data['Z']['pct_female_over_65']
    data['Z']['pct_health_insurance'] = data['Z']['pct_health_insurance_19_to_34'] + data['Z']['pct_health_insurance_35_to_64']

    Y_obs = np.array(data['Y'])
    diseases = data['Y'].columns

    treatments = ['trt_PFOA', 'trt_PFOS']
    coords = data['coords']

    A_nk = np.array(data['A'][treatments].astype(int))

    N, K = A_nk.shape
    R = len(diseases)
    B = 2**K

    A_vector = A_matrix_to_A_vector(A_nk)
    mask = A_matrix_to_A_tensor(A_nk, R)

    ## disease share the same mean
    Y_obs = Y_obs - Y_obs.mean(axis=0)

    ## shift and log transform
    Y_obs = Y_obs - np.min(Y_obs) + 1
    Y_obs_log = np.log(Y_obs + 1)

    ## shift the whole tensor to have mean zero
    log_mean = Y_obs_log.mean()
    log_std = Y_obs_log.std()

    Y_obs_log_scaled = Y_obs_log - Y_obs_log.mean()
    Y_obs_log_scaled = Y_obs_log_scaled / Y_obs_log_scaled.std()

    Y_tensor_log = Y_obs_to_Y_tensor(Y_obs_log, A_vector, K)
    Y_tensor_log_scaled = Y_obs_to_Y_tensor(Y_obs_log_scaled, A_vector, K)

    Y_tensor = np.nan_to_num(Y_tensor_log_scaled, nan=0.0)

    with open(project_folder + f'/data/pfas_Q{nb}.pkl', 'rb') as file:
        spatial_info = pickle.load(file)
    Q, V = spatial_info['Q'], spatial_info['V']

    acs_variables = [
        'density',
        'median_home_value',
        'pct_hispanic_or_latino',
        'pct_foreign_born',
        'median_income',
        'pct_health_insurance',
        'pct_bachelor_or_higher',

        'pct_employed_agriculture', 'pct_employed_construction',
        'pct_employed_manufacturing', 'pct_employed_wholesale',
        'pct_employed_retail', 'pct_employed_transportation',
        'pct_employed_information', 'pct_employed_finance',
        'pct_employed_professional', 'pct_employed_education',
        'pct_employed_arts', 'pct_employed_other_services',
        'pct_employed_public_administration'
    ]

    Z = np.array(data['Z'][acs_variables])
    Z = StandardScaler().fit_transform(Z)

    ## np.std(V) this value is 0.013, too small
    V = V * 10

    ####################################################################################################################
    # Run Complete TC Models
    ####################################################################################################################
    include = ['method_name', 'pct_eigen_list', 'stepsize', 'max_niter', 'final_niter', 'fold_niters', 'tol', 'runtime',
               'SP', 'CV', 'r1_list', 'r2_list', 'r3_list', 'lam_u1_list', 'r1_opt', 'r2_opt', 'r3_opt', 'lam_u1_opt',
               'spline_opt', 'spline', 'spline_n', 'spline_max', 'bic', 'loss', 'train_scores', 'val_scores',
               'effect_true', 'effect_oi', 'effect_acw', 'effect_cw', 'n_cv', 'n_cf',
               'effective_param', 'data_point',
               'tuning_param_results_', 'Core', 'U1', 'U2', 'U3']

    t0 = time.time()

    #### Step 1
    W = WeightClasses(Z, A_vector, B, methods=['equal'])
    w1_tensor_equal = W.get_w1('equal', R=R)
    rho_NB_equal = W.get_w('equal')

    m_init = SpatialCausalTensorCompletion(np.nan_to_num(Y_tensor_log_scaled, nan=0.0),
                                           mask, Z=np.array(Z), V=V, Q=Q, weight=w1_tensor_equal,
                                           stepsize=stepsize, max_niter=max_niter,
                                           r1_list=r1_list, r2_list=r2_list, r3_list=r3_list,
                                           pct_eigen_list=pct_eigen_list,
                                           verbose=verbose, n_folds=n_cv, tol=tol)
    m_init.progressive_tuning()
    spline_init = m_init.spline_opt

    #### Step 2
    if spatial:
        U_sp_to_balance = m_init.U1 - create_projection_matrix(np.array(Z)) @ m_init.U1
        if weight == 'entropy':
            pca = PCA(n_components=U_sp_to_balance.shape[1])
            U_sp_to_balance = pca.fit_transform(U_sp_to_balance)[:, [1]]
        Z_all = np.column_stack((Z, U_sp_to_balance))
        Z_all = (Z_all - Z_all.mean(axis=0)) / Z_all.std(axis=0)
    else:
        Z_all = np.array(Z)

    W = WeightClasses(Z_all, A_vector, B, methods=[weight], truncation=truncation)
    w1_tensor = W.get_w1(weight, R=R)
    rho_NB = W.get_w(weight)

    m_init = SpatialCausalTensorCompletion(np.nan_to_num(Y_tensor_log_scaled, nan=0.0),
                                       mask, Z=np.array(Z), V=V, Q=Q, weight=w1_tensor,
                                       stepsize=stepsize, max_niter=max_niter,
                                       r1_list=r1_list, r2_list=r2_list, r3_list=r3_list,
                                       pct_eigen_list=None, splines=spline_init,
                                       verbose=verbose, n_folds=n_cv, tol=tol, force_cv=True)
    m_init.progressive_tuning()

    #### Step 3
    m1 = SpatialCausalTensorCompletion(np.nan_to_num(Y_tensor_log_scaled, nan=0.0),
                                       mask, Z=np.array(Z), V=V, Q=Q, weight=w1_tensor,
                                       stepsize=stepsize, max_niter=max_niter,
                                       r1_list=[m_init.r1_opt], r2_list=[m_init.r2_opt], r3_list=[m_init.r3_opt],
                                       pct_eigen_list=pct_eigen_list,
                                       verbose=verbose, n_folds=n_cv, n_cf=n_cf, tol=tol)
    m1.init_ = [m_init.Core, m_init.U1, m_init.U2, m_init.U3]
    m1.progressive_tuning()

    if n_cf > 1:
        m1._gradient_optimizationCV(r1=m1.r1_opt, r2=m1.r2_opt, r3=m1.r3_opt, lam=0, spline=m1.spline_opt, finalize=True)

    if m1.spline_opt is not None:
        m1.spline_opt = np.sort(m1.spline_opt).tolist()

    m1_dict = {key: value for key, value in m1.__dict__.items() if key in include}
    m1_dict.update({'case_id': case_id})
    m1_dict.update({'weight_method': weight, 'weight_acw': weight, 'weight_tensor': weight})

    m1_dict.update({'runtime': time.time() - t0})
    m1_dict.update({'method_name': 'Tensor+'})

    m1_dict.update({'neighbor': nb})
    m1_dict.update({'truncation': truncation})

    theta_hat_log_scaled = m1.theta_hat
    theta_hat_log = theta_hat_log_scaled * log_std + log_mean

    stats = AIPW(None, theta_hat_log, mask, Y_obs_log, A_vector, rho_NB)

    m1_dict.update(stats)

    ## Store CV scores
    mean_val_score = np.min([v['mean_val_score'] for _, v in m_init.tuning_param_results_['cv'].items()])
    m1_dict.update({'mean_val_score': mean_val_score})

    ## Store CF scores
    temp = np.nan_to_num(Y_tensor_log_scaled, nan=0.0)
    m1_dict.update({'cf_score': relative_mse(temp[mask == 1], m1.theta_hat[mask == 1])})

    results.append(m1_dict)

    with open(outpath + f'r_{r1_list[0]}_{r2_list[0]}_{r3_list[0]}_spatial_{spatial*1}_more_covariate_{ \ 
            more_covariate*1}_nb{nb}_{weight}.pkl', 'wb') as file:
        pickle.dump(results, file)

########################################################################################################################
# Post-processing: Results Aggregation
########################################################################################################################
K = 2; B = int(2**K); R = 13

data_keys = ['case_id']

method_keys = ['method_name', 'method', 'weight_method', 'weight_acw', 'weight_tensor']

# tnesor level stats
metrics = ['r1_opt', 'r2_opt', 'r3_opt', 'lam_u1_opt', 'spline_n', 'spline_max', 'spline_opt',
           'loss', 'bic', 'effective_param', 'data_point'] + ['runtime', 'mean_val_score', 'cf_score']

dt = []
for weight in ['logit', 'entropy']:
    for r1 in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:
        for r2 in [1, 2, 3]:
            for r3 in [1, 2, 3, 4, 5]:
                for spatial in [0, 1]:
                    for more_covariate in [0, 1]:
                        file_name = os.path.join(outpath, f'r_{r1}_{r2}_{r3}_spatial_{spatial*1}_more_covariate_{ \
                            more_covariate*1}_nb{nb}_{weight}.pkl')

                        if os.path.exists(file_name):
                            print(file_name)
                            with (open(file_name, 'rb') as f):
                                results = pickle.load(f)

                            ### for result in results:
                            result = results[-1]

                            row = {key: result.get(key, None) for key in data_keys + method_keys + metrics}

                            if 'pct_eigen_list' in result.keys():
                                if result['pct_eigen_list'] is not None:
                                    row['spatial'] = 1
                                    row['pct_eigen_max'] = max(result['pct_eigen_list'])
                                    row['pct_eigen_min'] = min(result['pct_eigen_list'])
                            else:
                                row['spatial'] = 0
                                row['pct_eigen_max'] = None
                                row['pct_eigen_min'] = None

                            for b in np.arange(1, B):
                                for r in np.arange(R):
                                    row['b'] = b
                                    row['r'] = r
                                    row['acw_se'] = result['acw_se'][b - 1, r]
                                    row['effect_acw'] = result['effect_acw'][b-1, r]
                                    row['effect_oi'] = result['effect_oi'][b-1, r]
                                    row['effect_cw'] = result['effect_cw'][b-1, r]

                                    row['effect_acw_lower'] = result['acw_lower'][b - 1, r]
                                    row['effect_acw_upper'] = result['acw_upper'][b - 1, r]

                                    row['odds_ratio'] = np.exp(row['effect_acw'])
                                    row['odds_ratio_upper'] = row['odds_ratio'] * np.exp(1.96 * np.array(row['acw_se']))
                                    row['odds_ratio_lower'] = row['odds_ratio'] * np.exp(-1.96 * np.array(row['acw_se']))

                                    dt.append(row.copy())

dt = pd.DataFrame(dt)
dt.to_csv(outpath + f'results.csv', index=False)
