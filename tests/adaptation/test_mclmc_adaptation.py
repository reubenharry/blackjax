"""Tests of the MCLMC adaptation: phases, budgets in samples, Fisher mass matrix, larger L."""

import math

import jax
import jax.numpy as jnp
import numpy as np
from absl.testing import absltest

import blackjax
from blackjax.adaptation.mclmc_adaptation import (
    default_aggressive_burn_in_params,
    default_L_adaptation_params,
    default_stepsize_adaptation_params,
    fisher_inverse_mass_matrix,
    make_step_size_search,
)

SCALES = jnp.array([0.1, 1.0, 10.0, 3.0, 0.3, 2.0])
NUM_SAMPLES = 400


def logdensity_fn(x):
    return -0.5 * jnp.sum(jnp.square(x / SCALES))


def kernel(inverse_mass_matrix):
    return blackjax.mcmc.mclmc.build_kernel(
        logdensity_fn=logdensity_fn,
        integrator=blackjax.mcmc.mclmc.isokinetic_mclachlan,
        inverse_mass_matrix=inverse_mass_matrix,
    )


def tune(position, num_samples=NUM_SAMPLES, **kwargs):
    init_key, tune_key = jax.random.split(jax.random.key(0))
    state = blackjax.mcmc.mclmc.init(position, logdensity_fn, init_key)
    return blackjax.mclmc_find_L_and_step_size(
        mclmc_kernel=kernel, state=state, rng_key=tune_key, num_samples=num_samples, **kwargs
    )


def start():
    return jax.random.normal(jax.random.key(1), (6,)) * SCALES


class MCLMCAdaptationTest(absltest.TestCase):
    def test_fisher_mass_matrix(self):
        variances = jnp.array([4.0, 1.0, 0.25])
        grad_squared = 1.0 / jnp.array([2.0, 1.0, 0.5])
        np.testing.assert_allclose(
            fisher_inverse_mass_matrix(variances, grad_squared), jnp.sqrt(variances / grad_squared)
        )

    def test_fisher_mass_matrix_falls_back_on_bad_moments(self):
        variances = jnp.array([4.0, 1.0])
        result = fisher_inverse_mass_matrix(variances, jnp.array([0.0, jnp.nan]))
        np.testing.assert_allclose(result, variances)

    def test_defaults_recover_scales_and_larger_L(self):
        _, params, steps = tune(start())
        np.testing.assert_allclose(jnp.sqrt(params.inverse_mass_matrix), SCALES, rtol=0.5)
        self.assertGreater(params.L, 2.0 * jnp.sqrt(6.0))
        self.assertTrue(jnp.isfinite(params.step_size) and params.step_size > 0)
        self.assertGreater(steps, 0)

    def test_budget_in_samples(self):
        spe = default_stepsize_adaptation_params.steps_per_sample
        expected = sum(
            math.ceil(round(NUM_SAMPLES * f * spe, 9)) for f in (3 / 7, 3 / 7, 1 / 7)
        )
        burn_in = default_aggressive_burn_in_params._replace(maxiter=0)
        _, _, steps = tune(start(), aggressive_burn_in_params=burn_in)
        self.assertEqual(int(steps), expected)  # no aggressive burn-in: only adaptation steps
        _, _, steps = tune(start())
        self.assertGreater(int(steps), expected)  # the search has its own budget on top
        self.assertLessEqual(int(steps), expected + default_aggressive_burn_in_params.maxiter)

    def test_num_adaptation_samples_defaults_to_num_samples(self):
        _, a, steps_a = tune(start())
        _, b, steps_b = tune(start(), num_adaptation_samples=NUM_SAMPLES)
        self.assertEqual(int(steps_a), int(steps_b))
        np.testing.assert_allclose(a.step_size, b.step_size)

    def test_no_preconditioning_keeps_mass_matrix_and_skips_readjustment(self):
        L_params = default_L_adaptation_params._replace(diagonal_preconditioning=False)
        burn_in = default_aggressive_burn_in_params._replace(maxiter=0)
        _, params, steps = tune(start(), aggressive_burn_in_params=burn_in, L_adaptation_params=L_params)
        np.testing.assert_allclose(params.inverse_mass_matrix, jnp.ones(6))
        spe = default_stepsize_adaptation_params.steps_per_sample
        self.assertEqual(int(steps), 2 * math.ceil(round(NUM_SAMPLES * 3 / 7 * spe, 9)))

    def test_fractions_must_leave_room_for_readjustment(self):
        for stepsize, L in ((0.5, 0.5), (0.7, 0.4), (0.0, 0.3)):
            with self.assertRaises(ValueError):
                tune(
                    start(),
                    stepsize_adaptation_params=default_stepsize_adaptation_params._replace(
                        fraction_of_adaptation=stepsize
                    ),
                    L_adaptation_params=default_L_adaptation_params._replace(fraction_of_adaptation=L),
                )

    def test_L_is_capped_by_step_size(self):
        cap = 8.0
        L_params = default_L_adaptation_params._replace(L_factor=1e6, max_L_over_step_size=cap)
        _, params, _ = tune(start(), L_adaptation_params=L_params)
        np.testing.assert_allclose(params.L, cap * params.step_size, rtol=1e-5)

    def test_L_override(self):
        _, default, _ = tune(start())
        _, custom, _ = tune(start(), L_adaptation_params=default_L_adaptation_params._replace(L_factor=16.0))
        np.testing.assert_allclose(custom.L, 2.0 * default.L, rtol=1e-4)  # same seed, only L scaled

    def test_initial_values(self):
        step_params = default_stepsize_adaptation_params._replace(step_size_init=0.5)
        L_params = default_L_adaptation_params._replace(inverse_mass_matrix_init=SCALES**2)
        burn_in = default_aggressive_burn_in_params._replace(maxiter=0)
        _, params, _ = tune(
            start(),
            aggressive_burn_in_params=burn_in,
            stepsize_adaptation_params=step_params,
            L_adaptation_params=L_params,
        )
        self.assertTrue(jnp.isfinite(params.step_size) and params.step_size > 0)

    def test_divergent_step_is_reverted_and_step_size_reduced(self):
        previous = blackjax.mcmc.mclmc.init(jnp.zeros(6), logdensity_fn, jax.random.key(0))
        moved = previous._replace(position=previous.position + 1.0)
        key = jax.random.key(1)
        handle = blackjax.adaptation.mclmc_adaptation.handle_nans
        success, state, step_size_max, _ = handle(previous, moved, 2.0, jnp.inf, 1e6, key, 1000.0)
        self.assertFalse(bool(success))
        np.testing.assert_allclose(state.position, previous.position)
        np.testing.assert_allclose(step_size_max, 1.6)
        success, state, _, _ = handle(previous, moved, 2.0, jnp.inf, 1.0, key, 1000.0)
        self.assertTrue(bool(success))
        np.testing.assert_allclose(state.position, moved.position)

    def test_search_stops_early_in_typical_set_and_grows_far_away(self):
        params = blackjax.adaptation.mclmc_adaptation.MCLMCAdaptationState(
            jnp.sqrt(6.0), 0.01, jnp.ones(6)
        )
        search = make_step_size_search(kernel, default_stepsize_adaptation_params.steps_per_sample)
        far = blackjax.mcmc.mclmc.init(30.0 * SCALES, logdensity_fn, jax.random.key(2))
        _, far_params, far_steps = search(far, params, jax.random.key(3))
        self.assertGreater(far_params.step_size, 10 * 0.01)  # grew while log-density increased
        np.testing.assert_allclose(
            far_params.L, default_stepsize_adaptation_params.steps_per_sample * far_params.step_size, rtol=1e-6
        )
        near = blackjax.mcmc.mclmc.init(0.0 * SCALES, logdensity_fn, jax.random.key(4))
        _, _, near_steps = search(near, params, jax.random.key(5))
        self.assertLess(near_steps, default_aggressive_burn_in_params.maxiter)


if __name__ == "__main__":
    absltest.main()
