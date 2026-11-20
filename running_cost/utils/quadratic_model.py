import numpy as np


class QuadModel:
    """f(x, a) = sum_{y != x} b[y]*(a[y]-2)^2, F(x, mu) = c[x]+mu[x]."""

    def __init__(
            self,
            name,
            d,
            verbose=False,
            T=1.0,
            Nt=200,
            a_l=1.0,
            a_u=3.0,
            b=4.0,
            c=0.0
    ):
        if not isinstance(d, (int, np.integer)) or d < 2:
            raise ValueError('d must be an integer >= 2')
        if not isinstance(Nt, (int, np.integer)) or Nt < 1:
            raise ValueError('Nt must be a positive integer')
        if not np.isfinite(T) or T <= 0:
            raise ValueError('T must be positive and finite')
        if not np.isfinite([a_l, a_u]).all() or not 0 <= a_l <= 2 <= a_u:
            raise ValueError('Action bounds must satisfy 0 <= a_l <= 2 <= a_u')
        self.basename = name
        self.verbose = verbose
        self.T = float(T)
        self.Nt = int(Nt)
        self.Dt = self.T / self.Nt
        self.d = int(d)
        self.a = 2.0
        self.a_l = float(a_l)
        self.a_u = float(a_u)
        # This bound makes every explicit KFP step a stochastic matrix.
        if self.Dt * (self.d - 1) * self.a_u > 1 + 1e-12:
            raise ValueError('Nt is too small: require T/Nt * (d-1) * a_u <= 1')
        self.b = self._vector(b, 'b', positive=True)
        self.c = self._vector(c, 'c')
        self.states = np.arange(d)
        self.last_iterations = 0
        self.last_residual = np.inf

    def _vector(self, value, name, positive=False):
        value = np.asarray(value, dtype=float)
        if value.ndim == 0:
            value = np.full(self.d, value.item())
        if value.shape != (self.d,) or not np.isfinite(value).all():
            raise ValueError(f'{name} must be finite and have shape ({self.d},)')
        if positive and np.any(value <= 0):
            raise ValueError(f'{name} must be strictly positive')
        return value.copy()

    def _measure(self, mu_0):
        mu_0 = self._vector(mu_0, 'mu_0')
        if np.any(mu_0 < 0) or not np.isclose(mu_0.sum(), 1.0, atol=1e-10, rtol=0):
            raise ValueError('mu_0 must be a probability vector')
        return mu_0

    def running_cost(self, x, a, b=None):
        b = self.b if b is None else np.asarray(b)
        costs = b * np.square(np.asarray(a) - self.a)
        return np.sum(costs) - costs[x]

    def mean_field_cost(self, x, eta, c=None):
        c = self.c if c is None else np.asarray(c)
        return c[x] + eta[x]

    def final_cost(self, x, eta, theta):
        return theta[x] + eta[x]

    def get_gamma_hat(self, p, b=None):
        b = self.b if b is None else np.asarray(b)
        # b indexes the destination y, including when p is a matrix of differences.
        return np.clip(self.a - np.asarray(p) / (2 * b), self.a_l, self.a_u)

    def get_Hamiltonian(self, x, p, eta, c=None, b=None):
        a = self.get_gamma_hat(p, b=b)
        terms = a * np.asarray(p)
        return (self.running_cost(x, a, b=b) + np.sum(terms) - terms[x]
                + self.mean_field_cost(x, eta, c=c))

    def get_q_t(self, mu_t, u_t, b=None):
        u_t = np.asarray(u_t)
        q_t = self.get_gamma_hat(u_t[None, :] - u_t[:, None], b=b)
        np.fill_diagonal(q_t, 0.0)
        np.fill_diagonal(q_t, -q_t.sum(axis=1))
        return q_t

    def solve_KFP(self, mu, u, b=None):
        b = self.b if b is None else self._vector(b, 'b', positive=True)
        mu, u = np.asarray(mu), np.asarray(u)
        if mu.shape != (self.Nt + 1, self.d) or u.shape != mu.shape:
            raise ValueError('mu and u must have shape (Nt + 1, d)')
        if not np.isfinite(u).all():
            raise ValueError('u must be finite')
        new_mu = np.zeros_like(mu, dtype=float)
        new_mu[0] = self._measure(mu[0])
        for it in range(self.Nt):
            q_t = self.get_q_t(new_mu[it], u[it], b=b)
            # q_t has zero ROW sums; evolve mu as a row vector.
            new_mu[it + 1] = new_mu[it] + self.Dt * np.matmul(new_mu[it], q_t)
        return new_mu

    def solve_HJB(self, mu, theta, c=None, b=None):
        theta = self._vector(theta, 'theta')
        c = self.c if c is None else self._vector(c, 'c')
        b = self.b if b is None else self._vector(b, 'b', positive=True)
        mu = np.asarray(mu)
        if mu.shape != (self.Nt + 1, self.d) or not np.isfinite(mu).all():
            raise ValueError('mu must be finite and have shape (Nt + 1, d)')
        new_u = np.zeros((self.Nt + 1, self.d))
        new_u[-1] = theta + mu[-1]
        for it in range(self.Nt - 1, -1, -1):
            # Evaluate all states together, using the same constrained minimizer
            # as get_Hamiltonian and the KFP equation.
            p = new_u[it + 1][None, :] - new_u[it + 1][:, None]
            a = self.get_gamma_hat(p, b=b)
            terms = b * np.square(a - self.a) + a * p
            np.fill_diagonal(terms, 0.0)
            opt_H = terms.sum(axis=1) + c + mu[it + 1]
            new_u[it] = new_u[it + 1] + self.Dt * opt_H
        return new_u

    def picard_iteration(self, mu_0, u_T, theta, c=None, b=None,
                         tol=1e-6, max_iter=1000, relaxation=0.5):
        mu_0 = self._measure(mu_0)
        theta = self._vector(theta, 'theta')
        c = self.c if c is None else self._vector(c, 'c')
        b = self.b if b is None else self._vector(b, 'b', positive=True)
        if not np.isfinite(tol) or tol <= 0:
            raise ValueError('tol must be positive and finite')
        if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
            raise ValueError('max_iter must be a positive integer')
        if not np.isfinite(relaxation) or not 0 < relaxation <= 1:
            raise ValueError('relaxation must lie in (0, 1]')
        # u_T is only an initial guess, not the imposed terminal cost.
        u_T = theta + mu_0 if u_T is None else self._vector(u_T, 'u_T')
        mu = np.tile(mu_0, (self.Nt + 1, 1))
        u = np.tile(u_T, (self.Nt + 1, 1))
        for i in range(1, max_iter + 1):
            new_mu = self.solve_KFP(mu, u, b=b)
            new_u = self.solve_HJB(new_mu, theta=theta, c=c, b=b)
            residual = max(np.max(np.abs(new_mu - mu)), np.max(np.abs(new_u - u)))
            self.last_iterations = i
            self.last_residual = float(residual)
            if not np.isfinite(residual):
                raise RuntimeError(f'Picard iteration became non-finite at iteration {i}')
            if self.verbose:
                print(f'Iteration {i}: residual = {residual:.3e}, tolerance = {tol:.3e}')
            if residual <= tol:
                return new_mu, new_u
            mu = (1 - relaxation) * mu + relaxation * new_mu
            u = (1 - relaxation) * u + relaxation * new_u
        raise RuntimeError(f'Picard iteration failed after {max_iter} iterations; '
                           f'residual = {self.last_residual:.3e}, tolerance = {tol:.3e}')
