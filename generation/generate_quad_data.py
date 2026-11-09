from utils.quadratic_model import QuadModel
import numpy as np
import matplotlib.pyplot as plt

from tqdm import tqdm

def unif_simplex_measure(d):
    pre_normalized = np.random.exponential(1, size = (d))
    return pre_normalized / sum(pre_normalized)

def generate_samples(samples, d, lower_bound=0.0, upper_bound=1.0, oversample_zero=False, oversample_ratio=0.2):
    data = np.zeros((samples, 2 * d))
    for i in range(samples):
        data[i, :d] = np.random.uniform(lower_bound, upper_bound, d)
        data[i, d:] = unif_simplex_measure(d)

    if oversample_zero:
        for i in range(int(samples * oversample_ratio)):
            data = np.vstack([data, np.concatenate([np.zeros(d), unif_simplex_measure(d)])])

    return data

def generate_flows(init_data, model):
    samples = init_data.shape[0]
    flow_data = np.zeros((samples, model.d, model.Nt + 1))
    mu_data = np.zeros((samples, model.d, model.Nt + 1))

    for i, sample in enumerate(tqdm(init_data)):
        theta = sample[:model.d]
        mu_0 = sample[model.d:]
        u_T = np.zeros(model.d)
        mu, u = model.picard_iteration(mu_0, u_T, theta=theta)
        flow_data[i, :] = u.T
        mu_data[i, :] = mu.T

    return flow_data, mu_data

if __name__ == '__main__':
    d = 3
    Nt = 200
    model = QuadModel(name=f'gen_data_d={d}', d=d, Nt=Nt)

    samples = 4000
    lower_bound = 0.0
    upper_bound = 1.0

    os_zero = False
    os_ratio = 0.2

    init_data = generate_samples(samples, d, lower_bound, upper_bound, oversample_zero=os_zero, oversample_ratio=os_ratio)
    print(f'Sampled {samples + os_zero * os_ratio * samples} initializations, solving MFG systems')

    flow_data = generate_flows(init_data, model)

    # Save data
    np.savez(f'data/quad_data_d={d}', init_data, flow_data)
