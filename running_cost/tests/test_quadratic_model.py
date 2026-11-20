import numpy as np
import pytest

from running_cost.utils.quadratic_model import QuadModel


def test_costs_and_destination_specific_feedback():
    model = QuadModel('test', d=3, b=[0.5, 2., 8.], c=[0.2, -0.3, 0.7])
    a = np.array([1., 1.5, 3.])
    mu = np.array([0.2, 0.3, 0.5])
    theta = np.array([0.1, 0.7, 0.2])
    assert model.running_cost(0, a) == pytest.approx(2 * 0.5**2 + 8)
    assert model.mean_field_cost(1, mu) == pytest.approx(0.)
    assert model.final_cost(2, mu, theta) == pytest.approx(0.7)
    np.testing.assert_allclose(model.get_gamma_hat([3., 2., -32.]), [1., 1.5, 3.])


def test_constrained_hamiltonian_against_grid_search():
    model = QuadModel('test', d=3, b=[0.5, 2., 8.], c=[0.2, -0.3, 0.7])
    p = np.array([100., 8., -8.])
    original_p = p.copy()
    mu = np.array([0.2, 0.3, 0.5])
    grid = np.linspace(1., 3., 2001)
    minimum = sum(np.min(model.b[y] * (grid - 2)**2 + p[y] * grid) for y in (1, 2))
    assert model.get_Hamiltonian(0, p, mu) == pytest.approx(minimum + 0.4)
    np.testing.assert_array_equal(p, original_p)


def test_kfp_conserves_mass_and_stays_nonnegative():
    model = QuadModel('test', d=3, Nt=60, b=[0.1, 2., 5.])
    u = np.tile([0., 4., -3.], (61, 1))
    mu = np.tile([0.2, 0.3, 0.5], (61, 1))
    q = model.get_q_t(mu[0], u[0])
    np.testing.assert_allclose(q.sum(axis=1), 0., atol=1e-14)
    result = model.solve_KFP(mu, u)
    np.testing.assert_allclose(result.sum(axis=1), 1., atol=1e-12)
    assert result.min() >= 0
    np.testing.assert_allclose(result[1], mu[0] + model.Dt * (mu[0] @ q))


def test_symmetric_problem_has_known_solution():
    model = QuadModel('test', d=3, Nt=60)
    mu, u = model.picard_iteration(np.ones(3)/3, None, np.full(3, 0.4),
                                  c=np.full(3, 0.7), b=[1., 4., 7.], tol=1e-10)
    times = np.linspace(0, 1, 61)
    exact = 0.4 + 1/3 + (1 - times) * (0.7 + 1/3)
    np.testing.assert_allclose(mu, np.full((61, 3), 1/3), atol=1e-12)
    np.testing.assert_allclose(u, np.repeat(exact[:, None], 3, axis=1), atol=1e-10)


def test_picard_residuals_and_constant_cost_shifts():
    model = QuadModel('test', d=3, Nt=60)
    mu_0, theta, c, b = ([0.2, 0.3, 0.5], np.array([0.3, 0.7, 0.1]),
                         np.array([0.8, 0.1, 0.5]), [2., 4., 6.])
    mu, u = model.picard_iteration(mu_0, None, theta, c=c, b=b, tol=1e-9)
    np.testing.assert_allclose(u[-1], theta + mu[-1], atol=1e-12)
    np.testing.assert_allclose(model.solve_KFP(mu, u, b=b), mu, atol=1e-8)
    np.testing.assert_allclose(model.solve_HJB(mu, theta, c=c, b=b), u, atol=1e-12)
    shifted_mu, shifted_u = model.picard_iteration(mu_0, None, theta + 0.2,
                                                  c=c + 0.4, b=b, tol=1e-9)
    np.testing.assert_allclose(shifted_mu, mu, atol=1e-8)
    shift = 0.2 + 0.4 * (1 - np.linspace(0, 1, 61))
    np.testing.assert_allclose(shifted_u, u + shift[:, None], atol=1e-8)
    # Each parameter block affects a non-symmetric problem independently.
    for kwargs in ({'theta': theta + [0.5, 0., 0.], 'c': c, 'b': b},
                   {'theta': theta, 'c': c + [0.5, 0., 0.], 'b': b},
                   {'theta': theta, 'c': c, 'b': [0.2, 4., 6.]}):
        changed_mu, changed_u = model.picard_iteration(mu_0, None, **kwargs)
        assert np.max(np.abs(changed_u - u)) > 1e-4
        assert np.max(np.abs(changed_mu - mu)) > 1e-4


def test_time_discretization_converges():
    values = []
    for Nt in (40, 80, 160):
        model = QuadModel('test', d=3, Nt=Nt)
        _, u = model.picard_iteration([0.6, 0.3, 0.1], None, [0.1, 0.8, 0.3],
                                      c=[0.5, 0.2, 0.9], b=[2., 4., 6.], tol=1e-10)
        values.append(u[0])
    assert np.linalg.norm(values[2] - values[1]) < 0.6 * np.linalg.norm(values[1] - values[0])


def test_invalid_parameters_and_nonconvergence_are_reported():
    with pytest.raises(ValueError, match='strictly positive'):
        QuadModel('test', d=3, b=[1., 0., 2.])
    with pytest.raises(ValueError, match='Nt is too small'):
        QuadModel('test', d=3, Nt=2)
    model = QuadModel('test', d=3, Nt=40)
    with pytest.raises(ValueError, match='probability'):
        model.picard_iteration([0.2, 0.2, 0.2], None, [0., 0., 0.])
    with pytest.raises(RuntimeError, match='failed after 1 iterations'):
        model.picard_iteration([0.2, 0.3, 0.5], None, [0.1, 0.3, 0.7], max_iter=1)
