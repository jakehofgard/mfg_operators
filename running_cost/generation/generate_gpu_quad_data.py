"""Float64 batched Picard solves, using the same time steps as the NumPy solver.

Trajectories and states are parallelized; time steps and Picard iterations retain
their original order. The CPU device is useful for reference-agreement tests.
"""
import numpy as np
import torch

from running_cost.utils.data import validate_init_data
from running_cost.utils.grids import positive_integer


@torch.jit.script
def picard_sweep(u: torch.Tensor, mu_0: torch.Tensor, theta: torch.Tensor,
                 c: torch.Tensor, b: torch.Tensor, dt: float, a_l: float, a_u: float):
    # Time-first storage makes each batch of state vectors contiguous.
    Nt = u.size(0) - 1
    mu_new = torch.empty_like(u)
    u_new = torch.empty_like(u)
    mu_new[0] = mu_0
    weights = b.unsqueeze(1)  # destination-state coefficients
    for it in range(Nt):
        p = u[it].unsqueeze(1) - u[it].unsqueeze(2)
        q = torch.clamp(2. - p / (2. * weights), a_l, a_u)
        q.diagonal(dim1=1, dim2=2).zero_()
        q.diagonal(dim1=1, dim2=2).copy_(-q.sum(dim=2))
        mu_new[it + 1] = mu_new[it] + dt * torch.bmm(mu_new[it].unsqueeze(1), q).squeeze(1)
    u_new[-1] = theta + mu_new[-1]
    for it in range(Nt - 1, -1, -1):
        p = u_new[it + 1].unsqueeze(1) - u_new[it + 1].unsqueeze(2)
        a = torch.clamp(2. - p / (2. * weights), a_l, a_u)
        terms = weights * torch.square(a - 2.) + a * p
        terms.diagonal(dim1=1, dim2=2).zero_()
        hamiltonian = terms.sum(dim=2) + c + mu_new[it + 1]
        u_new[it] = u_new[it + 1] + dt * hamiltonian
    return mu_new, u_new


@torch.inference_mode()
def generate_flows_batched(init_data, model, tol=1e-6, max_iter=1000, relaxation=.5,
                           device='cuda', batch_size=2048, output_Nt=None,
                           memory_guard=None, max_gpu_memory_mib=None,
                           return_diagnostics=False):
    """Return the first converged iterate for each sample, in original row order."""
    inputs = validate_init_data(init_data, model.d)
    batch_size = positive_integer(batch_size, 'batch_size')
    max_iter = positive_integer(max_iter, 'max_iter')
    output_Nt = model.Nt if output_Nt is None else positive_integer(output_Nt, 'output_Nt')
    if model.Nt % output_Nt:
        raise ValueError('output_Nt must divide the integration Nt')
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError('tol must be positive and finite')
    if not np.isfinite(relaxation) or not 0 < relaxation <= 1:
        raise ValueError('relaxation must lie in (0, 1]')
    device = torch.device(device)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('Float64 batched generation supports cpu and cuda')
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable for batched data generation')
    # Includes iterates, residual/update temporaries, and state-pair matrices.
    working_mib = min(batch_size, len(inputs)) * 8 * (10 * (model.Nt + 1) * model.d
                                                    + 10 * model.d**2) / 1024**2
    if device.type == 'cuda' and max_gpu_memory_mib is not None and working_mib > .7 * max_gpu_memory_mib:
        raise MemoryError(f'Estimated GPU solver workspace is {working_mib:.0f} MiB; '
                          'reduce --generation-batch-size or increase --max-gpu-memory-mib')
    values = np.empty((len(inputs), model.d, output_Nt + 1), dtype=np.float64)
    populations = np.empty_like(values)
    iterations = np.zeros(len(inputs), dtype=np.int64)
    residuals = np.empty(len(inputs), dtype=np.float64)
    stride = model.Nt // output_Nt
    for first in range(0, len(inputs), batch_size):
        stop = min(first + batch_size, len(inputs))
        if memory_guard is not None:
            memory_guard.check(f'batched solver {first}:{stop}', force=True)
        parameters = torch.as_tensor(inputs[first:stop], dtype=torch.float64, device=device)
        theta, c, b, mu_0 = parameters.split(model.d, dim=1)
        mu = mu_0.unsqueeze(0).repeat(model.Nt + 1, 1, 1)
        u = torch.zeros_like(mu)  # same initial guess as generate_flows
        active = torch.ones(stop-first, dtype=torch.bool, device=device)
        counts = torch.zeros(stop-first, dtype=torch.int64, device=device)
        last_residual = torch.full((stop-first,), float('inf'), dtype=torch.float64, device=device)
        for iteration in range(1, max_iter + 1):
            mu_new, u_new = picard_sweep(u, mu_0, theta, c, b, model.Dt, model.a_l, model.a_u)
            residual = torch.maximum((mu_new-mu).abs().amax(dim=(0, 2)),
                                     (u_new-u).abs().amax(dim=(0, 2)))
            invalid = active & ~torch.isfinite(residual)
            converged = active & (residual <= tol)
            last_residual = torch.where(active, residual, last_residual)
            counts = torch.where(converged, iteration, counts)
            # Freeze each trajectory at its own first successful undamped check.
            # A slower neighbour must not cause extra iterations of this sample.
            keep_new = converged[None, :, None]
            update = active[None, :, None]
            mu = torch.where(update, torch.where(keep_new, mu_new, (1-relaxation)*mu + relaxation*mu_new), mu)
            u = torch.where(update, torch.where(keep_new, u_new, (1-relaxation)*u + relaxation*u_new), u)
            active = active & ~converged
            # Synchronize once per Picard iteration, never inside the time loops.
            unfinished, nonfinite = torch.stack((active.any(), invalid.any())).cpu().tolist()
            if nonfinite:
                indices = (invalid.nonzero().flatten().cpu().numpy() + first).tolist()
                raise RuntimeError(f'Batched Picard iteration became non-finite at iteration {iteration}; samples {indices[:8]}')
            if not unfinished:
                break
            if memory_guard is not None:
                memory_guard.check(f'batched solver {first}:{stop}, iteration {iteration}')
        if unfinished:
            indices = (active.nonzero().flatten().cpu().numpy() + first).tolist()
            maximum = last_residual[active].max().item()
            raise RuntimeError(f'Batched Picard iteration failed after {max_iter} iterations; '
                               f'samples {indices[:8]}, maximum residual = {maximum:.3e}, tolerance = {tol:.3e}')
        values[first:stop] = u[::stride].permute(1, 2, 0).cpu().numpy()
        populations[first:stop] = mu[::stride].permute(1, 2, 0).cpu().numpy()
        iterations[first:stop] = counts.cpu().numpy()
        residuals[first:stop] = last_residual.cpu().numpy()
        del mu, u, mu_new, u_new, parameters, theta, c, b, mu_0
    if return_diagnostics:
        return values, populations, {'device': str(device), 'dtype': 'float64',
                                      'iterations': iterations.tolist(), 'residuals': residuals.tolist(),
                                      'estimated_workspace_mib': working_mib}
    return values, populations
