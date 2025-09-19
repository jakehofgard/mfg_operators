from utils.mfg_operator import MFGOperator
from utils.cs_model import CSModel
from utils.generate_cs_data import generate_flows
import numpy as np
import matplotlib.pyplot as plt

# Replicate figures from Mathieu's paper with MFGOperator
cs_model = CSModel('operator_test')

c = 0.

mu_1 = [0.25, 0.25, 0.25, 0.25]
mu_2 = [1.0, 0., 0., 0.]
mu_3 = [.0, 0., 0., 1.0]
init_data = np.vstack([[c] + mu_1, [c] + mu_2, [c] + mu_3])
flow_data = generate_flows(init_data, cs_model)
times = np.linspace(0, cs_model.T, cs_model.Nt + 1)

input_dim = init_data.shape[1] + 1
output_dim = flow_data.shape[1]
architecture = [64, 64, 64, 64]

# Load trained model
mfg_operator = MFGOperator(input_dim, architecture, output_dim)
mfg_operator.load_model('models/cs_operator_time.pt')

fig, axes = plt.subplots(1, init_data.shape[0], figsize=(20, 5))

for i in range(init_data.shape[0]):
    preds = np.zeros((cs_model.NS, len(times)))
    for time in times:
        preds[:, round(time * cs_model.Nt / cs_model.T)] = mfg_operator.predict(np.append(init_data[i], time))
    for iS in range(cs_model.NS):
        axes[i].plot(
            np.linspace(0, cs_model.T, cs_model.Nt + 1), 
            flow_data[i, iS, :], 
            label=rf"$u({cs_model.get_state(iS)})$",
            color=cs_model.colors[iS], 
            linestyle=cs_model.linestyles[iS], 
            linewidth=cs_model.linewidths[iS]
        )
        axes[i].plot(
            np.linspace(0, cs_model.T, cs_model.Nt + 1), 
            preds[iS, :], 
            label=rf"$\hat{{u}}({cs_model.get_state(iS)})$",
            color=cs_model.colors[iS],
            linestyle=cs_model.linestyles[iS], 
            linewidth=4,
            alpha=0.5
        )

    axes[i].set_xlabel('Time ($t$)')
    axes[i].set_ylabel(r'$u$')
    axes[i].set_title(rf'$\mu_0 = {init_data[i, 1:].tolist()}$')
    axes[i].legend()

plt.tight_layout()
plt.savefig('plots/cs_mfg_paper_examples_time.png', dpi=200)
plt.show()
