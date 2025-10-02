import os
import pickle
import platform
system_name = platform.system()


if system_name == "Darwin":  # Mac
    ############## Local PC PyCharm Project ############
    from src.src import *
    from src.utils import *
    job_index = 0
else:
    ################### HPC Environment ################
    from src import *
    from utils import *

    job_index = os.getenv('LSB_JOBINDEX')
    job_index = int(job_index) - 1
    ####################################################


########################################################################################################################
# Simulation Configuration
########################################################################################################################
# Data generation parameters
N = 400
K = 2
R = 10

d = 3
rank_data = [2,2,2]
spatial_factor_u1 = 5
log_odds_max = 1
SNR = 0.9
max_eigen = 20 # percentage
pct_eigen_list = (np.array(np.arange(1, max_eigen+1) / N)).tolist()  # select one by one
truncation = 0.05

cases = []
for weight_tensor in ['logit']:
    weight_acw = weight_tensor

    cases.extend([
    ['Baseline',             weight_acw, weight_tensor, SNR, pct_eigen_list, spatial_factor_u1, log_odds_max,  data1, rank_data, d, max_eigen],
    ['Dispersed Propensity', weight_acw, weight_tensor, SNR, pct_eigen_list, spatial_factor_u1, 2,             data1, rank_data, d, max_eigen],
    ['Noisier Outcome',      weight_acw, weight_tensor, .2,   pct_eigen_list, spatial_factor_u1, log_odds_max, data1, rank_data, d, max_eigen],
    ['Weaker Unmeasured',    weight_acw, weight_tensor, SNR, pct_eigen_list, 2,                 log_odds_max,  data1, rank_data, d, max_eigen],
    ['Lower Tucker Ranks',   weight_acw, weight_tensor, SNR, pct_eigen_list, spatial_factor_u1, log_odds_max,  data1, [1, 1, 1], d, max_eigen],
    ['More Covariates',      weight_acw, weight_tensor, SNR, pct_eigen_list, spatial_factor_u1, log_odds_max,  data1, rank_data, 10, max_eigen],
    ])

# Model parameters
stepsize = 0.05
max_niter = 10000
max_niter_bkm = 1000
tol = 1e-5
n_cv = 5
n_cf = 5
verbose = True

# Output path setup
outpath = os.getcwd() + f'/output/SIM/'
os.makedirs(outpath, exist_ok=True)

########################################################################################################################
# Job Creation
########################################################################################################################
Reps = [a for a in range(0, 500)]

jobs = []
for case, Rep in itertools.product(cases, Reps):
    jobs.append(case + [Rep])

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
    case_id, weight_acw, weight_tensor, snr, pct_eigen_list, spatial_factor_u1, log_odds_max, dataset, rank_data, \
        d, max_eigen, Rep = a_job
    r1_data, r2_data, r3_data = rank_data

    r1_list, r2_list, r3_list = [[1, 2, 3, 4, 5], [1, 2, 3, 4], [1, 2, 3, 4, 5]]

    theta_true, U1, U2, U3, Core, Y_tensor_full, Y_obs, A_vector, mask, A_prob, A_prob_tensor, log_odds, Q, Z, V, \
        eigenV, data_setting, _, _, _, _, _, _ = dataset(N=N, K=K, R=R, d=d, snr=snr, Rep=Rep,
            r1=r1_data, r2=r2_data, r3=r3_data,
            spatial_factor_u1=spatial_factor_u1,
            log_odds_max=log_odds_max, max_eigen=max_eigen)
    B = int(2 ** K)

    Y_tensor = np.where(mask.astype(bool), Y_tensor_full, np.nan)
    Y_tensor_fill0 = np.where(mask.astype(bool), Y_tensor_full, 0.0)

    include = ['method_name', 'pct_eigen_list', 'stepsize', 'max_niter', 'final_niter', 'fold_niters', 'tol', 'runtime',
               'SP', 'CV', 'r1_list', 'r2_list', 'r3_list', 'lam_u1_list', 'r1_opt', 'r2_opt', 'r3_opt', 'lam_u1_opt',
               'spline_opt', 'spline', 'spline_n', 'spline_max', 'bic', 'loss', 'train_scores', 'val_scores',
               'effect_true', 'effect_oi', 'effect_acw', 'effect_cw', 'n_cv', 'n_cf',
               'effective_param', 'data_point']

    ####################################################################################################################
    # Run Complete TC Models
    ####################################################################################################################
    try:
        print(f'Run TC Models.')
        t0 = time.time()

        #### Step 1
        W = WeightClasses(Z, A_vector, B, A_prob_tensor=A_prob_tensor, methods=['equal'], truncation=truncation)
        w1_tensor_equal = W.get_w1('equal', R=R)
        rho_NB_equal = W.get_w('equal')

        m_init = SpatialCausalTensorCompletion(Y_tensor_fill0, mask, Z=Z, V=V, Q=Q, weight=w1_tensor_equal,
                                           theta_true=theta_true, stepsize=stepsize, max_niter=max_niter,
                                           r1_list=r1_list, r2_list=r2_list, r3_list=r3_list,
                                           pct_eigen_list=pct_eigen_list,
                                           verbose=verbose, n_folds=n_cv, tol=tol)
        m_init.progressive_tuning()

        #### Step 2
        U_sp_to_balance = m_init.U1 - create_projection_matrix(Z) @ m_init.U1
        Z_all = np.column_stack((Z, U_sp_to_balance))
        Z_all = (Z_all - Z_all.mean(axis=0)) / Z_all.std(axis=0)

        W = WeightClasses(Z_all, A_vector, B, A_prob_tensor=A_prob_tensor, methods=[weight_acw, weight_tensor],
                          truncation=truncation)
        w1_tensor = W.get_w1(weight_tensor, R=R)
        rho_NB = W.get_w(weight_acw)

        #### Step 3
        m1 = SpatialCausalTensorCompletion(Y_tensor_fill0, mask, Z=Z, V=V, Q=Q, weight=w1_tensor,
                                           theta_true=theta_true, stepsize=stepsize, max_niter=max_niter,
                                           r1_list=[m_init.r1_opt], r2_list=[m_init.r2_opt], r3_list=[m_init.r3_opt],
                                           splines=m_init.spline_opt, pct_eigen_list=None,
                                           verbose=verbose, n_folds=n_cv, n_cf=n_cf, tol=tol)
        m1.init_ = [m_init.Core, m_init.U1, m_init.U2, m_init.U3]
        m1.progressive_tuning()

        if n_cf > 1:
            m1._gradient_optimizationCV(r1=m1.r1_opt, r2=m1.r2_opt, r3=m1.r3_opt, lam=0, spline=m1.spline_opt,
                                        finalize=True)

        m1_dict = {key: value for key, value in m1.__dict__.items() if key in include}
        m1_dict.update(data_setting)
        m1_dict.update({'case_id': case_id})
        m1_dict.update({'weight_method': weight_acw, 'weight_acw': weight_acw, 'weight_tensor': weight_tensor})
        m1_dict.update({'runtime': time.time() - t0})
        m1_dict.update({'method_name': 'Spatial-Tensor'})

        stats = AIPW(theta_true, m1.theta_hat, mask, Y_obs, A_vector, rho_NB)
        m1_dict.update(stats)
        results.append(m1_dict)

        if system_name != "Darwin":  # Run this on HPC
            del m1, m1_dict
    except:
        continue


    ####################################################################################################################
    # Run Complete TC Models
    ####################################################################################################################
    try:
        print(f'Run TC Models.')
        t0 = time.time()

        W = WeightClasses(Z, A_vector, B, A_prob_tensor=A_prob_tensor, methods=['equal'], truncation=truncation)
        w1_tensor_equal = W.get_w1('equal', R=R)
        rho_NB_equal = W.get_w('equal')

        m_init = SpatialCausalTensorCompletion(Y_tensor_fill0, mask, Z=Z, V=V, Q=Q, weight=w1_tensor_equal,
                                           theta_true=theta_true, stepsize=stepsize, max_niter=max_niter,
                                           r1_list=r1_list, r2_list=r2_list, r3_list=r3_list,
                                           pct_eigen_list=None,
                                           verbose=verbose, n_folds=n_cv, tol=tol)
        m_init.progressive_tuning()

        W = WeightClasses(Z, A_vector, B, A_prob_tensor=A_prob_tensor, methods=[weight_acw, weight_tensor],
                          truncation=truncation)
        w1_tensor = W.get_w1(weight_tensor, R=R)
        rho_NB = W.get_w(weight_acw)

        m1 = SpatialCausalTensorCompletion(Y_tensor_fill0, mask, Z=Z, V=V, Q=Q, weight=w1_tensor,
                                           theta_true=theta_true, stepsize=stepsize, max_niter=max_niter,
                                           r1_list=[m_init.r1_opt], r2_list=[m_init.r2_opt], r3_list=[m_init.r3_opt],
                                           splines=m_init.spline_opt, pct_eigen_list=None,
                                           verbose=verbose, n_folds=n_cv, n_cf = n_cf, tol=tol)

        if n_cf > 1:
            m1._gradient_optimizationCV(r1=m_init.r1_opt, r2=m_init.r2_opt, r3=m_init.r3_opt, lam=0,
                                        spline=m_init.spline_opt, finalize=True)
        else:
            m1.progressive_tuning()

        m1_dict = {key: value for key, value in m1.__dict__.items() if key in include}
        m1_dict.update(data_setting)
        m1_dict.update({'case_id': case_id})
        m1_dict.update({'weight_method': weight_acw, 'weight_acw': weight_acw, 'weight_tensor': weight_tensor})
        m1_dict.update({'runtime': time.time() - t0})
        m1_dict.update({'method_name': 'Tensor'})

        stats = AIPW(theta_true, m1.theta_hat, mask, Y_obs, A_vector, rho_NB)
        m1_dict.update(stats)
        results.append(m1_dict)

        if system_name != "Darwin":
            del m1, m1_dict
    except:
        continue


    ####################################################################################################################
    # Run KrigingCompletion
    ####################################################################################################################
    try:
        W = WeightClasses(Z, A_vector, B, A_prob_tensor=A_prob_tensor, methods=[weight_acw], truncation=truncation)
        rho_NB = W.get_w(weight_acw)

        m1 = KrigingCompletion(Y_tensor, mask, Z=Z)
        m1.fit()
        m1_dict = {key: value for key, value in m1.__dict__.items() if key in include}
        m1_dict.update(data_setting)
        m1_dict.update({'case_id': case_id})
        m1_dict.update(AIPW(theta_true, m1.theta_hat, mask, Y_obs, A_vector, rho_NB))
        m1_dict.update({'method_name': 'Kriging'})
        results.append(m1_dict)

        if system_name != "Darwin":
            del m1, m1_dict
    except:
        continue


    ####################################################################################################################
    # Regression
    ####################################################################################################################
    try:
        W = WeightClasses(Z, A_vector, B, methods=[weight_acw], truncation=truncation)
        rho_NB = W.get_w(weight_acw)

        m1 = RegressionCompletion(Y_tensor=Y_tensor, Y_obs=Y_obs, A_vector=A_vector, Z=Z)
        m1.fit()
        m1_dict = {key: value for key, value in m1.__dict__.items() if key in include}
        m1_dict.update(data_setting)
        m1_dict.update({'case_id': case_id})
        m1_dict.update(AIPW(theta_true, m1.theta_hat, mask, Y_obs, A_vector, rho_NB))
        m1_dict.update({'method_name': 'Regression'})
        results.append(m1_dict)

        if system_name != "Darwin":
            del m1, m1_dict
    except:
        continue


    ####################################################################################################################
    # Spatial PS + Regression
    ####################################################################################################################
    try:
        W_spatial = SpatialPropensityScore(Z, A_vector, B, V[:, ::-1][:, :max_eigen], truncation=truncation)
        rho_NB_spatial = W_spatial.get_w()

        m1 = RegressionCompletion(Y_tensor=Y_tensor, Y_obs=Y_obs, A_vector=A_vector, Z=Z)
        m1.fit()
        m1_dict = {key: value for key, value in m1.__dict__.items() if key in include}
        m1_dict.update(data_setting)
        m1_dict.update({'case_id': case_id})
        stats = AIPW(theta_true, m1.theta_hat, mask, Y_obs, A_vector, rho_NB_spatial)
        m1_dict.update(stats)
        m1_dict.update({'method_name': 'Spatial-PS'})
        results.append(m1_dict)

        if system_name != "Darwin":
            del m1, m1_dict
    except:
        continue

    ####################################################################################################################
    ####################################################################################################################
    if system_name != "Darwin":
        del Y_tensor, Z, V, mask, theta_true, U1, U2, U3, Core, Q, A_prob, A_prob_tensor, Y_obs

    with open(outpath + f'Job{job_index}.pkl', 'wb') as file:
        pickle.dump(results, file)





########################################################################################################################
# Post-processing: Results Aggregation
########################################################################################################################
file_index = np.arange(0, num_jobs)

data_keys = ['data_name', 'N', 'K', 'R', 'd', 'r1_true', 'r2_true', 'r3_true', 'snr', 'Rep', 'spatial', 'spatial_factor_u1',
             'extra_smoothing', 'log_odds_max', 'add_ATE', 'max_eigen'] + ['case_id']

method_keys = ['method_name', 'method', 'weight_method', 'weight_acw', 'weight_tensor']

metrics = ['r1_opt', 'r2_opt', 'r3_opt', 'lam_u1_opt', 'spline_n', 'spline_max',
           'loss', 'bic', 'effective_param', 'data_point', 'runtime']

dt = []
for job_index in file_index:
    file_name = os.path.join(outpath, f'Job{job_index}.pkl')
    if os.path.exists(file_name):
        print(file_name)
        with (open(file_name, 'rb') as f):
            results = pickle.load(f)
        for result in results:
            print(result['snr'], np.mean(result['acw_coverage']))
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
                    row['acw_coverage'] = result['acw_coverage'][b-1, r]
                    row['effect_true'] = result['effect_true'][b-1, r]
                    row['effect_acw'] = result['effect_acw'][b-1, r]
                    row['effect_oi'] = result['effect_oi'][b-1, r]
                    row['effect_cw'] = result['effect_cw'][b-1, r]

                    dt.append(row.copy())

dt = pd.DataFrame(dt)
dt.to_csv(outpath + 'results.csv', index=False)