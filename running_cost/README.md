# Variable-cost quadratic MFG experiments on RunPod

Start with [`experiments/gpu_run.py`](experiments/gpu_run.py). It generates the
training, validation, and test sets; trains five networks on one GPU; evaluates
value functions and population flows; and exports the paper-style figures.
Run every command below from the **repository root**.

## Directory guide

| Path | Purpose |
| --- | --- |
| `experiments/gpu_run.py` | Complete, resumable RunPod workflow and CLI defaults |
| `experiments/data.py` | Bounded training-data preparation and JSON output |
| `experiments/evaluation.py` | Whole-test-set value and population metrics |
| `experiments/plotting.py` | Paper-style figures and cross-dimension summaries |
| `generation/` | CPU reference solver sampling and chunked archive generation |
| `utils/` | Quadratic model, neural network, preprocessing, grids, and memory safeguards |
| `train_quad_operator_time.py` | Time sampling and standalone training API |
| `validate_quad_operator.py` | Checkpoint inference and fresh-sample validation |
| `tests/` | Solver, preprocessing, device, memory, and workflow verification |
| `requirements.txt` | Python dependencies, including the test runner |

The plotting code reuses the original repository's
[`utils/quadratic_model.py`](../utils/quadratic_model.py) colors and line styles.
Clone the complete repository. All generated artifacts stay inside `running_cost`.

## RunPod setup

Use one H100 with a CUDA-enabled PyTorch environment, at least 16 GiB host RAM,
and preferably eight or more assigned CPU cores. The official RunPod PyTorch
2.8.0 template uses `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`; see
[RunPod's template reference](https://github.com/runpod/runpod-plugins-official/blob/main/plugins/runpod/skills/runpod-templates/reference/pytorch.md).
Keep the repository on approximately 100 GB of persistent storage under
`/workspace`, such as a [RunPod network volume](https://docs.runpod.io/storage/network-volumes).

```sh
cd /workspace
git clone https://github.com/jakehofgard/mfg_operators.git
cd /workspace/mfg_operators
python -m pip install -r running_cost/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
```

For an existing checkout, run `git pull` instead of cloning. Use Python 3.10 or
newer. The template supplies PyTorch and CUDA; installing the requirements does
not request an upgrade of an already-satisfying PyTorch installation. The runner
fails before generation if a GPU run cannot access CUDA. See
[PyTorch's installation selector](https://pytorch.org/get-started/locally/) for
other CUDA environments.

First run the tests and a small GPU smoke experiment:

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -B -m pytest running_cost/tests -q

python -B -u -m running_cost.experiments.gpu_run \
  --d 3 4 5 10 20 --name h100_smoke \
  --samples 32 --validation-samples 8 --test-samples 8 \
  --epochs 2 --seeds 731 --checkpoint-every 1 --workers 2
```

CUDA tests run when a GPU is available. CPU tests include simulated Linux
resource allocations and exact interrupted-training recovery. The smoke
experiment verifies the workflow; its small sample count is not an accuracy test.

## Full experiments

| d | Training trajectories | Hidden width | Validation trajectories | Test trajectories |
| --- | ---: | ---: | ---: | ---: |
| 3 | 32,000 | 128 | 1,024 | 1,024 |
| 4 | 32,000 | 128 | 1,024 | 1,024 |
| 5 | 32,000 | 128 | 1,024 | 1,024 |
| 10 | 64,000 | 512 | 1,024 | 1,024 |
| 20 | 100,000 | 512 | 1,024 | 1,024 |

Each command runs the complete experiment, including all five training seeds:

```sh
python -B -u -m running_cost.experiments.gpu_run --d 3
python -B -u -m running_cost.experiments.gpu_run --d 4
python -B -u -m running_cost.experiments.gpu_run --d 5
python -B -u -m running_cost.experiments.gpu_run --d 10
python -B -u -m running_cost.experiments.gpu_run --d 20
```

Run them sequentially. Alternatively, run all dimensions in the background so
an SSH disconnect does not interrupt the job:

```sh
mkdir -p running_cost/results
nohup python -B -u -m running_cost.experiments.gpu_run \
  --d 3 4 5 10 20 > running_cost/results/gpu_h100_all.log 2>&1 &
tail -f running_cost/results/gpu_h100_all.log
```

Run `python -B -m running_cost.experiments.gpu_run --help` for overrides.
`--samples` and `--width` override the defaults for every requested dimension.

## Model and training protocol

The costs are

\[
F_c(x,\mu)=c_x+\mu_x,\qquad
f_b(x,a)=\sum_{y\ne x}b_y(a_y-2)^2,\qquad
g_\theta(x,\mu)=\theta_x+\mu_x.
\]

Each trajectory independently samples `theta,c` uniformly from `[0,10]^d`,
`b` uniformly from `[2,10]^d`, and `mu_0` uniformly on the probability simplex.
`b_y` weights the destination state. The horizon is `T=1`, with action rates in
`[1,3]`. Reference solutions use float64, 200 integration intervals (201 saved
times), Picard tolerance `1e-8`, relaxation `0.5`, and at most 1,000 iterations.
Unconverged reference solutions are rejected. Dataset seeds are
3100/3101/3102 for training/validation/test; parameter overlap is checked.

The network maps `[theta,c,b,mu_0,t]` to `u(t)`. Defaults are three ReLU hidden
layers, 300 epochs, batch size 256, AdamW with learning rate `0.002` and weight
decay `0.01`, and cosine scheduling. Smooth L1 loss uses beta 1 and is summed
for gradients; reported losses are means per scalar output. Each trajectory
supplies 16 sampled times, including both endpoints, shared across seeds
731--735. Time-sampling seeds are 4100/4101 for training/validation.

Exact common-cost centering learns
`u(t) - mean(theta) - (1-t)*mean(c)`. Normalization is fitted on training data
only, and inference restores physical units. Training uses float32 with TF32
disabled and deterministic algorithms requested. No solver correction is
applied to network predictions.

All five final-epoch networks are reported. Validation RMSE identifies one
representative checkpoint; test data are not used for model or epoch selection.
Errors are measured against the saved numerical reference grid. These budgets
are starting experiments, not established accuracy guarantees.

## Memory limits and resuming

Generation stays on the CPU and automatically uses up to eight workers, limited
by detected CPU affinity/container quotas and a one-GiB-per-worker RAM planning
allowance. Each worker owns at most one 128-trajectory chunk. Completed chunks
are reused, and archives are assembled without loading all trajectories at once.
Training reads one chunk at a time to construct float32 sampled rows, which then
remain in host memory. Keep both chunks and assembled archives for resuming.

The parent-process RSS guard defaults to 70% of detected host/container RAM.
System/container headroom checks pause below 10% and resume at 15%; clean
inactive file cache is treated as reclaimable. These are cooperative checks,
not an OS-enforced aggregate memory quota. PyTorch allocations are capped at
80% of GPU memory; CUDA-context and other non-PyTorch allocations are outside
that cap. GPU fits run one at a time.

Override runtime limits using `--workers`, `--threads`, `--max-rss-mib`,
`--max-gpu-memory-mib`, `--min-free-percent`, or `--resume-free-percent`.
For example, `--workers 16` enables more generation parallelism on a Pod with
at least 16 assigned CPU cores. Explicit GPU limits remain capped at 80%.
If RAM-capacity queries are restricted, supply `--max-rss-mib` explicitly.
Effective resources are logged at startup and saved in `environment.json`.

Checkpoints are saved atomically every 25 epochs and at the last epoch, including
optimizer, scheduler, shuffle RNG, CPU/CUDA RNG, and loss history. **Rerun the
same command to resume and skip completed fits.** An interrupted epoch can be
repeated. Retain the same software environment and visible GPU count for
reproducibility. A run lock prevents concurrent writers for the same dimension.
Changing scientific settings requires a new `--name`; worker counts, memory
limits, and checkpoint frequency can change when resuming.

Individual stages are `--stage generate`, `train`, `evaluate`, and `plot`.
Generation and plotting do not require CUDA. CPU generation can use
`--stage generate` with the default intended training device `cuda`, followed
by transfer of the complete generated dataset directory to the Pod.

## Outputs and fresh-sample inference

For dimension `d`, the default paths are:

- `data/gpu_h100_d{d}/`: training, validation, and test datasets plus chunks.
- `models/gpu_h100_d{d}/`: five inference checkpoints and resumable `_last.pt` files.
- `results/gpu_h100_d{d}/`: protocol, environment, memory logs, loss histories,
  per-network metrics, predictions, JSON/CSV summaries, and PDF/PNG figures.

These paths are relative to `running_cost`. `summary.json` reports the mean,
population standard deviation, minimum, and maximum of individual-network
metrics. Metrics include value RMSE, absolute maximum error, relative L2 error,
terminal RMSE, population errors, and maximum pointwise relative error in percent
(`100 * max(abs(prediction-reference)/abs(reference))`). Every held-out
trajectory, state, and saved time is included.

Figures include a single-example value/error/population comparison, four random
held-out value examples, and training/validation loss curves. Value bands show
variation across the five fits. The population panel uses the first seed,
following the paper's plotting convention. For `d=20`, figures display the
first ten states; metrics include all twenty. Selected parameters are recorded.

Validate a checkpoint on additional unseen samples with:

```sh
python -B -m running_cost.validate_quad_operator \
  --model models/gpu_h100_d20/n100000_w512_seed731_center_costs.pt \
  --device cuda --samples 100 --seed 98765 \
  --output results/gpu_h100_d20/fresh_validation.npz \
  --plot results/gpu_h100_d20/fresh_validation.png
```

Python inference uses `MFGOperator.from_checkpoint` and
`running_cost.validate_quad_operator.predict_flows`. The standalone validator
also supports independent finer-grid checks via `--Nt`.

## What belongs in GitHub

The published directory contains the RunPod workflow, its dependencies, tests,
and this guide. [`.gitignore`](.gitignore) excludes generated datasets,
checkpoints, results, exported Overleaf figures, caches, temporary files, local
history, and the older exploratory experiment drivers. These files can remain
on the local computer without being included by `git add running_cost`.

Historical experiment notes and superseded tests are preserved locally in
`local_archive/`; older drivers retain their original local paths. The current
RunPod workflow does not import them. Before committing, review the proposed
file list with:

```sh
git status --short --untracked-files=all -- running_cost
git ls-files --cached --others --exclude-standard -- running_cost
```

Generated data and checkpoints on the Pod are intentionally not pushed to
GitHub. Preserve them on persistent storage or download the results separately.
