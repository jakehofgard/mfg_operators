# Variable-cost quadratic MFG experiments on RunPod

Start with [`experiments/gpu_run.py`](experiments/gpu_run.py). It generates the
training, validation, and test sets; trains five networks on one GPU; evaluates
value functions and population flows; and exports the paper-style figures.
Run every command below from the **repository root**.

**For existing d=10 data from the earlier driver**, use a new training name and
reuse the data without copying or regenerating it:

```sh
git pull
python -B -u -m running_cost.experiments.gpu_run \
  --d 10 --name gpu_h100_fast --data-name gpu_h100
```

Stop the old training process first. The fast protocol starts fresh fits; old
checkpoints/results remain intact. Defaults are batch size 8,192 for d=20 and
2,048 otherwise, 600 epochs,
compiled CUDA training, fused AdamW, TF32, and a cumulative **60-minute limit per
dimension for all five fits plus preparation, evaluation, and plotting**.
Generation is timed separately. A measured forecast rejects a configuration
that is too slow; it does not guarantee that every GPU can finish the requested
experiment in an hour, or silently shorten the experiment. Details appear below.

## Directory guide

| Path | Purpose |
| --- | --- |
| `experiments/gpu_run.py` | Complete, resumable RunPod workflow and CLI defaults |
| `experiments/runtime.py` | Cumulative deadline and measured runtime forecasts |
| `experiments/data.py` | Bounded training-data preparation and JSON output |
| `experiments/evaluation.py` | Whole-test-set value and population metrics |
| `experiments/plotting.py` | Paper-style figures and cross-dimension summaries |
| `generation/` | NumPy and batched float64 CUDA reference solvers; chunked archives |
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
  --generation-device cuda --generation-batch-size 512 \
  --samples 32 --validation-samples 8 --test-samples 8 \
  --epochs 2 --seeds 731 --checkpoint-every 1 --workers 2
```

CUDA tests run when a GPU is available. CPU tests include simulated Linux
resource allocations and exact interrupted-training recovery. The smoke
experiment verifies the workflow; its small sample count is not an accuracy test.

## Full experiments

| d | Training trajectories | Hidden width | Training batch size | Validation trajectories | Test trajectories |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | 32,000 | 128 | 2,048 | 1,024 | 1,024 |
| 4 | 32,000 | 128 | 2,048 | 1,024 | 1,024 |
| 5 | 32,000 | 128 | 2,048 | 1,024 | 1,024 |
| 10 | 64,000 | 512 | 2,048 | 1,024 | 1,024 |
| 20 | 80,000 | 512 | 8,192 | 1,024 | 1,024 |

Each command runs the complete experiment, including all five training seeds:

```sh
python -B -u -m running_cost.experiments.gpu_run --d 3 --generation-device cuda
python -B -u -m running_cost.experiments.gpu_run --d 4 --generation-device cuda
python -B -u -m running_cost.experiments.gpu_run --d 5 --generation-device cuda
python -B -u -m running_cost.experiments.gpu_run --d 10 --generation-device cuda
python -B -u -m running_cost.experiments.gpu_run --d 20 --generation-device cuda
```

Run them sequentially. Alternatively, run all dimensions in the background so
an SSH disconnect does not interrupt the job:

```sh
mkdir -p running_cost/results
nohup python -B -u -m running_cost.experiments.gpu_run \
  --d 3 4 5 10 20 --generation-device cuda \
  > running_cost/results/gpu_h100_fast_all.log 2>&1 &
tail -f running_cost/results/gpu_h100_fast_all.log
```

Run `python -B -m running_cost.experiments.gpu_run --help` for overrides.
`--samples`, `--width`, and `--batch-size` override the defaults for every requested dimension.
Use `--data-name gpu_h100` to reuse earlier complete datasets for any of these
dimensions. Dataset parameters, solver settings, counts, chunks, and split
separation are checked. The source archives are never modified by this option.

The revised d=20 setup uses 80,000 trajectories and batches of 8,192, matching
the batch size found practical for the d=10 run. With 16 sampled times per
trajectory this is 157 updates per epoch, compared with 125 for d=10 using
64,000 trajectories and the same batch size. GPU acceleration, five seeds,
width 512, three hidden layers, 600 epochs, and the one-hour budget remain in
place. Actual d=20 runtime is checked on the Pod; these update counts do not
guarantee the same elapsed time or accuracy.

Use a new run name if a previous d=20 run used the old 100,000-trajectory budget:

```sh
python -B -u -m running_cost.experiments.gpu_run \
  --d 20 --name gpu_h100_fast_80k --generation-device cuda
```

This generates the new 80,000-trajectory pool, trains all five networks, and
evaluates/plots them. Existing-data reuse requires a matching 80,000-trajectory
pool; an old 100,000-trajectory pool is not automatically truncated. To rerun
d=10 with the practical batch size, pass `--batch-size 8192` explicitly.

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
layers, 600 epochs, the dimension-specific batch size above, AdamW with learning rate `0.002` and weight
decay `0.01`, and cosine scheduling. Smooth L1 loss uses beta 1. The gradient
objective is `sum(loss) * 256 / batch_rows`: this matches the previous gradient
scale at batch size 256, independently of the new batch size or a short final
batch. Reported losses remain means per scalar output. Each trajectory
supplies 16 sampled times, including both endpoints, shared across seeds
731--735. Time-sampling seeds are 4100/4101 for training/validation.

Exact common-cost centering learns
`u(t) - mean(theta) - (1-t)*mean(c)`. Normalization is fitted on training data
only, and inference restores physical units. Parameters and optimizer states
remain float32; training enables TF32 through matmul precision `high`.
Validation and inference explicitly use matmul precision `highest` (full
float32 computation); the reference solver stays float64. Deterministic
algorithms are requested. No solver correction is applied to network predictions.

For each seed, the checkpoint with lowest physical-unit RMSE on the fixed sampled
validation times is retained. All five selected networks are reported. Their
full-grid validation RMSE identifies one representative checkpoint; test data
are not used for model or epoch selection. The selected epoch and sampled
validation RMSE are recorded; loss histories still cover the entire fit.
Errors are measured against the saved numerical reference grid. These budgets
are starting experiments, not established accuracy guarantees.

## Accelerating generation on the GPU

`--generation-device cuda` runs many independent MFG trajectories together on
one GPU. The default `--generation-batch-size 2048` is independent of the
128-trajectory disk chunk size. Time steps and Picard iterations retain their
original order; trajectories and states are parallelized. Reference arithmetic
remains float64, and each trajectory freezes at its own first converged iterate,
using the same undamped residual, tolerance, relaxation, and initial guess as
the NumPy solver. This changes how the reference equations are computed, not
their discretization or the learning method. No additional packages are needed.

The first new GPU batch in each split is checked against up to three NumPy
reference solves before saving. New chunks have `.generation.json` sidecars
recording the backend, precision, and GPU convergence diagnostics. Older chunks
without sidecars remain valid and are reused. GPU and CPU results can differ
by floating-point roundoff; bitwise equality across devices is not assumed.

To switch generation in an interrupted fast-protocol CPU run, first stop its
driver so it releases the run lock, and repeat the **same command and run name**
with `--generation-device cuda` added. For a new d=10 dataset:

```sh
python -B -u -m running_cost.experiments.gpu_run \
  --d 10 --generation-device cuda --generation-batch-size 2048
```

Keep existing scientific overrides such as `--epochs`, `--samples`, and `--Nt`.
Completed CPU chunks and completed fast-protocol fits are retained. The GPU solver groups
missing chunks into batches and saves them under the original filenames. GPU
batch size and generation device are runtime settings and can change on resume;
changing `--chunk-size` still requires a new run name.

Progress reports separate solver time/throughput from chunk-writing time.
Archive compression/assembly remains on CPU and disk. For an H100, try GPU
batch sizes 4096 or 8192 if throughput is low and memory headroom permits; reduce
the batch size if GPU memory is insufficient. Actual H100 throughput must be
measured on the Pod. `--workers` controls only the NumPy backend; GPU generation
uses one CUDA process. `--device` continues to control network training/inference.

## Training throughput and progress

The runner defaults to `--training-data-device auto`: normalized training and
validation rows are copied to CUDA once per fit when they fit comfortably within
the GPU limit. Batches are indexed on the GPU. For the default d=10 budget, these
tensors occupy about 202 MiB combined (199 MiB training); for d=20, about 499 MiB.
This avoids CPU collation and CPU-to-GPU copies on every training batch. The
fast runner also creates its shuffle permutations directly on CUDA, with a
separate seeded generator whose state is checkpointed. This changes sample order
relative to the old CPU sampler, so the fast protocol uses a new run name.
GPU loss totals are accumulated in float64, with finite
checks on the first batch, every 100 batches, at progress reports, and at the end
of an epoch; invalid losses abort before an epoch checkpoint is written.

`--training-data-device cuda` explicitly requests this mode and checks its memory
allowance; `--training-data-device cpu` retains host DataLoader batches. Automatic
placement falls back to CPU if tensors plus shuffle indices exceed 25% of available
GPU headroom within the configured allocator cap, leaving room for training.

Training compiles the forward/loss/backward computation with
`torch.compile(..., mode="reduce-overhead")` and uses `AdamW(fused=True)`.
The original module is retained for full-float32 validation and portable
checkpoints. Compilation is lazy: the first epoch includes warm-up, and a
short final batch can require a second compiled shape. TorchInductor/Triton
caches are kept under `running_cost/.cache`; compiler workers default to two.
Use the RunPod PyTorch 2.8 CUDA environment above for these features.

Overrides are `--compile-mode none|reduce-overhead|max-autotune`,
`--no-fused-optimizer`, and `--matmul-precision highest|high`.
CPU smoke runs automatically use eager execution, ordinary AdamW, and full
float32. No BF16/FP16 autocasting is enabled. Batch size, precision, and optimizer
execution settings are part of the saved training protocol: changes require a
new `--name` and can reuse the same `--data-name`.

Previously, `completed epochs=0` could be followed by silence until epoch 25.
The default d=10 run has 4,000 minibatches per epoch: that was 100,000 updates
before another progress line. The runner now reports the first/last minibatch,
approximately every `--log-every-seconds 10` seconds during training, and every
completed epoch with training/validation losses and elapsed time. The latest
status is also written to `results/gpu_h100_fast_d10/progress.json`. Memory guards run
at these progress boundaries and still print an explicit `Pausing` message if
headroom is low. Checkpoint frequency no longer controls reporting frequency.

For existing d=10 data, stop the old driver, push/pull the source update, and
start the fast fits separately:

```sh
python -B -u -m running_cost.experiments.gpu_run \
  --d 10 --name gpu_h100_fast --data-name gpu_h100 \
  --training-data-device cuda --checkpoint-every 5
```

This reuses the generated datasets and runs training, evaluation, and plotting.
Preserve any original dataset overrides such as `--samples`, `--Nt`, and
`--chunk-size`. Repeating this fast command resumes its last saved epoch;
unfinished work after that checkpoint is repeated. The driver saves epoch 1,
then every five epochs with this command, and the final epoch. Each recovery
checkpoint includes the best validation weights as well as the latest weights
and optimizer state. Hardware throughput and CUDA tests must be verified on the
Pod; CPU tests verify the workflow, gradient scaling, selection, and recovery.

## One-hour runtime budget

`--max-run-minutes 60` is the maximum supported budget per dimension, covering
all seeds and subsequent evaluation/plotting. The clock starts after generation
and before checking/loading existing data. Compilation and memory-pressure
pauses count. The budget is cumulative across resumed invocations; time while
the driver is stopped does not count. Individual `train`, `evaluate`, and `plot`
stages share it. Fresh generation is excluded and reported separately.

After one warm-up epoch plus five measured epochs of a seed, the runner projects
the remaining fits using the median of the latest five epoch times. It includes
future seed warm-up allowances, a 15% margin, and
`--evaluation-reserve-minutes 10`. The forecast and elapsed time are saved in
`runtime.json`. An over-budget forecast saves the completed epoch and exits
with an error, rather than proceeding with an hours-long job. A deadline also
interrupts work if actual runtime reaches the limit. Interrupted or rejected
runs are marked incomplete, and completed checkpoints remain available.

If a configuration is rejected, benchmark a larger batch in a separate run:

```sh
python -B -u -m running_cost.experiments.gpu_run \
  --d 10 --name gpu_h100_fast_b4096 --data-name gpu_h100 --batch-size 4096
```

The runner does not silently reduce epochs, trajectories, width, or seed count
to pass the time limit. Larger batches reduce the number of optimizer updates;
check validation accuracy before adopting them. For d=10, the default 2,048
batch and 600 epochs give 300,000 updates per seed. A successful runtime forecast
is an estimate, not evidence of improved accuracy. Final test metrics use only
the validation-selected checkpoints and the untouched test set.

## Memory limits and resuming

Without `--generation-device cuda`, generation uses the existing NumPy backend
with up to eight CPU workers, limited by detected CPU affinity/container quotas
and a one-GiB-per-worker RAM planning allowance. Each CPU worker owns at most one
128-trajectory chunk. Completed chunks are reused by either backend, and
archives are assembled without loading all trajectories at once.
Training reads one chunk at a time to construct float32 sampled rows, which then
remain in host memory for reuse across seeds. Each fit normally keeps its
normalized rows on the GPU as described above. Keep both chunks and assembled
archives for resuming.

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

Checkpoints are saved atomically at epoch 1, every 25 epochs, and at the last epoch, including
optimizer, scheduler, shuffle RNG, CPU/CUDA RNG, and loss history. **Rerun the
same command to resume and skip completed fits.** An interrupted epoch can be
repeated. Retain the same software environment and visible GPU count for
reproducibility. A run lock prevents concurrent writers for the same dimension.
Changing scientific settings requires a new `--name`; worker counts, memory
limits, progress interval, and checkpoint frequency can change when resuming.
Keep training-data placement unchanged on fast-protocol resumes, because the
CUDA and CPU shuffle generators have different states and sample orders.

Individual stages are `--stage generate`, `train`, `evaluate`, and `plot`.
Plotting and NumPy generation do not require CUDA. CPU generation can use
`--stage generate --generation-device cpu` with the default intended training
device `cuda`, followed by transfer of the complete generated dataset directory
to the Pod. GPU generation also enforces the configured CUDA allocation limit,
including when it runs as a separate `--stage generate` command.

## Outputs and fresh-sample inference

For dimension `d`, the default paths are:

- `data/gpu_h100_fast_d{d}/`: datasets and chunks (or the existing `--data-name` directory).
- `models/gpu_h100_fast_d{d}/`: five selected inference checkpoints and resumable `_last.pt` files.
- `results/gpu_h100_fast_d{d}/`: protocol, environment, memory/runtime logs, current progress, loss histories,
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
  --model models/gpu_h100_fast_d20/n80000_w512_seed731_center_costs.pt \
  --device cuda --samples 100 --seed 98765 \
  --output results/gpu_h100_fast_d20/fresh_validation.npz \
  --plot results/gpu_h100_fast_d20/fresh_validation.png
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
