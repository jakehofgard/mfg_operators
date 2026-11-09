from utils.mfg_operator import MFGOperator
from utils.quadratic_model import QuadModel
from generation.generate_quad_data import generate_samples, generate_flows
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 16})

np.random.seed(128)

from torch.optim.lr_scheduler import CosineAnnealingLR
import torch.optim as optim
import torch.nn as nn

d = 3
quad_model = QuadModel('operator_train', d=d)
no_eta = False
plot_errors = True
eta_flag = 'no_eta' if no_eta else 'eta'

# Load data
data = np.load(f'data/quad_data_d={d}.npz')
init_data, flow_data = data['arr_0'], data['arr_1']
flow_data = flow_data[0, :, :, :]

# Augment initial parameters and flows by randomly sampling a time step
ts = np.zeros(init_data.shape[0])
sampled_flows = np.zeros((flow_data.shape[0], flow_data.shape[1]))

for i in range(init_data.shape[0]):
    t = np.random.choice(quad_model.Nt + 1)
    sampled_flows[i] = flow_data[i, :, t]
    ts[i] = t * quad_model.T / quad_model.Nt

init_data = np.hstack((init_data, ts.reshape(-1, 1)))

if no_eta:
    init_data = np.hstack([init_data[:, :d], init_data[:, -1].reshape(init_data.shape[0], -1)])

print(f'Input data shape: {init_data.shape}')
print(f'Output data shape: {sampled_flows.shape}')

# Initialize MFGOperator
input_dim = init_data.shape[1]
output_dim = sampled_flows.shape[1]

# Flag for resnet architecture
resnet = False

# Plot two random examples
n_trials = 5
rand_samples = 2
d = quad_model.d
lower_bound = 0.
upper_bound = 1.

rand_inits = generate_samples(rand_samples, d, lower_bound, upper_bound)
rand_flows, _ = generate_flows(rand_inits, quad_model)

times = np.linspace(0, quad_model.T, quad_model.Nt + 1)

fig, axes = plt.subplots(1, rand_samples, figsize=(20, 5))
if rand_samples == 1:
    axes = [axes]

for i in range(rand_samples):
    preds = np.zeros((n_trials, quad_model.d, len(times)))
    for trial in range(n_trials):
        model_path = f'a100_results/quad_operator_time_d={d}_trial={trial}_{eta_flag}.pt'
        if resnet:
            mfg_operator = MFGOperator(
                input_dim=input_dim,
                architecture={'width': 128, 'depth': 4, 'dropout': 0.05},
                output_dim=output_dim,
                resnet=True,
                scheduler=CosineAnnealingLR,
                optimizer=optim.AdamW,
                loss_function=nn.SmoothL1Loss(reduction='sum'),
                learning_rate=8e-4
            )
            mfg_operator.load_model(f'a100_results/quad_operator_time_d={d}_trial={trial}_resnet.pt')
        else:
            width = 64 if d < 10 else 128
            mfg_operator = MFGOperator(
                input_dim=input_dim,
                architecture=4 * [width],
                output_dim=output_dim,
                resnet=False,
                scheduler=CosineAnnealingLR,
                optimizer=optim.AdamW,
                loss_function=nn.SmoothL1Loss(reduction='sum'),
                learning_rate=8e-4
            )
            mfg_operator.load_model(model_path)
        for time in times:
            if no_eta:
                input = np.append(rand_inits[i, 0:d], time)
            else:
                input = np.append(rand_inits[i], time)
            preds[trial, :, round(time * quad_model.Nt / quad_model.T)] = mfg_operator.predict(input)
    for iS in range(0, np.min([quad_model.d, 10]), 1):
        if plot_errors:
            axes[i].semilogy(
                times,
                np.mean(np.abs(preds[:, iS, :] - rand_flows[i, iS, :]), axis=0),
                label=rf"$|u({iS}) - \hat{{u}}({iS})|$",
                color=quad_model.colors[iS],
                # linestyle=quad_model.linestyles[iS],
                linewidth=4,
                alpha=0.8
            )
            axes[i].fill_between(
                times,
                np.maximum(1e-5, np.mean(np.abs(preds[:, iS, :] - rand_flows[i, iS, :]), axis=0) - np.std(np.abs(preds[:, iS, :] - rand_flows[i, iS, :]), axis=0)),
                np.mean(np.abs(preds[:, iS, :] - rand_flows[i, iS, :]), axis=0) + np.std(np.abs(preds[:, iS, :] - rand_flows[i, iS, :]), axis=0),
                # label=rf"$\hat{{u}}({iS})$",
                color=quad_model.colors[iS],
                alpha=0.1
            )

            axes[i].set_ylim(1e-5, 1.)
            axes[i].set_ylabel(r'Absolute Error')
        else:
            axes[i].plot(
                times,
                rand_flows[i, iS, :],
                label=rf"$u({iS})$",
                color=quad_model.colors[iS],
                linestyle=quad_model.linestyles[iS],
                linewidth=quad_model.linewidths[iS]
            )

            axes[i].fill_between(
                times,
                np.mean(preds[:, iS, :], axis=0) - np.std(preds[:, iS, :], axis=0),
                np.mean(preds[:, iS, :], axis=0) + np.std(preds[:, iS, :], axis=0),
                label=rf"$\hat{{u}}({iS})$",
                color=quad_model.colors[iS],
                alpha=0.5
            )
            axes[i].set_ylim(0.0, 1.4)
            axes[i].set_ylabel(r'$u$')
            axes[i].grid(True, which="both", ls="--", linewidth=0.5)

    axes[i].set_xlabel('Time ($t$)')
    axes[i].legend()

plt.tight_layout()
if plot_errors:
    plt.savefig(f'plots/quad_mfg_relu_time_d={d}_avg_{eta_flag}_errors.pdf', dpi=200)
else:
    plt.savefig(f'plots/quad_mfg_relu_time_d={d}_avg_{eta_flag}.pdf', dpi=200)
plt.show()

n_eval_flows = 10
eval_inits = generate_samples(n_eval_flows, d, lower_bound, upper_bound)
eval_flows, _ = generate_flows(eval_inits, quad_model)

models = []
for trial in range(n_trials):
    model_path = f'a100_results/quad_operator_time_d={d}_trial={trial}_{eta_flag}.pt'
    model = MFGOperator(
        input_dim=input_dim,
        architecture=4 * [64],
        output_dim=output_dim,
        resnet=False,
        scheduler=CosineAnnealingLR,
        optimizer=optim.AdamW,
        loss_function=nn.SmoothL1Loss(reduction='sum'),
        learning_rate=8e-4
    )
    model.load_model(model_path)
    models.append(model)

err = np.zeros((n_trials, n_eval_flows, quad_model.d, len(times)))

for trial, model in enumerate(models):
    for f in range(n_eval_flows):
        for ti, time in enumerate(times):
            x = np.append(eval_inits[f, 0:d], time) if no_eta else np.append(eval_inits[f], time)
            pred = model.predict(x)
            err[trial, f, :, ti] = np.abs(pred - eval_flows[f, :, ti])

mean_err = err.mean(axis=(0, 1))
std_err = err.std(axis=(0, 1))

fig, ax = plt.subplots(1, 1, figsize=(8, 5))

for iS in range(quad_model.d):
    ax.semilogy(
        times,
        mean_err[iS, :],
        label=rf"$|u({iS}) - \hat{{u}}({iS})|$",
        color=quad_model.colors[iS],
        linewidth=4,
        alpha=0.8
    )

    ax.fill_between(
        times,
        np.maximum(1e-5, mean_err[iS, :] - std_err[iS, :]),
        mean_err[iS, :] + std_err[iS, :],
        color=quad_model.colors[iS],
        alpha=0.1
    )

ax.set_xlabel('Time ($t$)')
ax.set_ylabel('Absolute Error')
ax.set_ylim(1e-5, 1.)
ax.legend()

plt.tight_layout()
plt.savefig(f'plots/quad_mfg_relu_time_d={d}_avg_{eta_flag}_mean_errors.pdf', dpi=200)
plt.show()
