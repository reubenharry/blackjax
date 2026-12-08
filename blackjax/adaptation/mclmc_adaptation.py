# Copyright 2020- The Blackjax Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Algorithms to adapt the MCLMC kernel parameters, namely step size and L."""

import math
from typing import Any, NamedTuple, Optional

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from blackjax.util import generate_unit_vector, incremental_value_update, pytree_size


class MCLMCAdaptationState(NamedTuple):
    """Represents the tunable parameters for MCLMC adaptation.

    L
        The momentum decoherent rate for the MCLMC algorithm.
    step_size
        The step size used for the MCLMC algorithm.
    inverse_mass_matrix
        A matrix used for preconditioning.
    """

    L: float
    step_size: float
    inverse_mass_matrix: float


class AggressiveBurnInParams(NamedTuple):
    """Bold-driver search that moves the chain to the typical set (its own step budget).

    The step size is multiplied by ``grow`` after a step that increased the log-density, and
    by ``shrink`` (the step is reverted) after one that did not.

    maxiter
        Maximum number of steps; 0 skips the search. These steps are not part of the adaptation budget.
    min_steps
        The search does not stop before this many steps.
    grow, shrink
        Step size factors after an improving / non-improving step.
    decay
        Smoothing of the running failure rate.
    fail_level
        The search stops once the running failure rate exceeds this (the chain reached the
        typical set) and ``min_steps`` are done.
    """

    maxiter: int = 40
    min_steps: int = 8
    grow: float = 1.3
    shrink: float = 0.5
    decay: float = 0.7
    fail_level: float = 0.45


class StepsizeAdaptationParams(NamedTuple):
    """Step size adaptation through the energy error variance per dimension (EEVPD).

    fraction_of_adaptation
        Fraction of ``num_adaptation_samples`` spent in the first stage, where only the step size adapts.
    desired_energy_var
        Target energy error variance per dimension.
    trust_in_estimate
        The trust in the estimate of optimal stepsize.
    num_effective_samples
        Averaging window (in steps) of the step size estimator.
    steps_per_sample
        ``L / step_size`` while the step size adapts; also converts samples to steps,
        ``steps = ceil(num_adaptation_samples * fraction_of_adaptation * steps_per_sample)``.
    step_size_init
        Initial step size; ``None`` means ``0.25 * sqrt(dim)``.
    max_energy_error
        A step with a larger energy error is a divergence: it is reverted and the step size
        is reduced (as for non-finite steps). 1000 is Stan's divergence threshold.
    """

    fraction_of_adaptation: float = 3.0 / 7.0
    desired_energy_var: float = 5e-4
    trust_in_estimate: float = 1.5
    num_effective_samples: int = 150
    steps_per_sample: float = 5.0
    step_size_init: Optional[float] = None
    max_energy_error: float = 1000.0


class LAdaptationParams(NamedTuple):
    """Mass matrix and L from the second-stage moments of the position and the gradient.

    fraction_of_adaptation
        Fraction of ``num_adaptation_samples`` of the second stage, where the step size keeps
        adapting while the moments are collected. What is left of the adaptation
        (``1 - stepsize fraction - this``) readjusts the step size to the new mass matrix.
    L_factor
        ``L = L_factor * sqrt(sum(var / inverse_mass_matrix))``, with the position variances ``var``.
    max_L_over_step_size
        Upper bound of ``L / step_size`` (as in the NUTS tree depth limit).
    diagonal_preconditioning
        Whether to adapt a diagonal mass matrix (and readjust the step size afterwards).
    fisher_mass_matrix
        Diagonal inverse mass matrix is ``sqrt(var / E[g^2])`` (``g`` the log-density gradient)
        if True, the position variance ``var`` if False.
    inverse_mass_matrix_init
        Initial inverse mass matrix; ``None`` means the identity.
    """

    fraction_of_adaptation: float = 3.0 / 7.0
    L_factor: float = 8.0
    max_L_over_step_size: float = 1024.0
    diagonal_preconditioning: bool = True
    fisher_mass_matrix: bool = True
    inverse_mass_matrix_init: Optional[Any] = None


default_aggressive_burn_in_params = AggressiveBurnInParams()
default_stepsize_adaptation_params = StepsizeAdaptationParams()
default_L_adaptation_params = LAdaptationParams()


def _num_steps(num_adaptation_samples, fraction, steps_per_sample):
    """Number of steps of an adaptation stage (rounded up; the rounding guards float noise)."""
    return math.ceil(round(num_adaptation_samples * fraction * steps_per_sample, 9))


def mclmc_find_L_and_step_size(
    mclmc_kernel,
    state,
    rng_key,
    num_samples,
    num_adaptation_samples=None,
    aggressive_burn_in_params=default_aggressive_burn_in_params,
    stepsize_adaptation_params=default_stepsize_adaptation_params,
    L_adaptation_params=default_L_adaptation_params,
):
    """
    Finds the step size, L and the diagonal mass matrix of the MCLMC algorithm.

    The tuning has four phases. (1) An aggressive burn-in with its own budget of at most
    ``maxiter`` steps. (2) Step size adaptation. (3) A stage in which the step size keeps adapting
    while the moments for the mass matrix and L are collected; they are evaluated at its end.
    (4) A readjustment of the step size to the new mass matrix. During (1)-(3) ``L = steps_per_sample * step_size``.
    The budgets of (2)-(4) are fractions of ``num_adaptation_samples``, converted to steps with
    ``steps_per_sample``.

    Parameters
    ----------
    mclmc_kernel
        The kernel function used for the MCMC algorithm.
    state
        The initial state of the MCMC algorithm.
    rng_key
        The random number generator key.
    num_samples
        The number of samples that will subsequently be drawn, after tuning.
    num_adaptation_samples
        The adaptation budget in samples. Defaults to ``num_samples``.
    aggressive_burn_in_params, stepsize_adaptation_params, L_adaptation_params
        Named tuples with the settings of the phases, e.g.
        ``default_L_adaptation_params._replace(L_factor=10.0)``.

    Returns
    -------
    The final state, the tuned :class:`MCLMCAdaptationState` and the number of tuning steps taken.

    Example
    -------
    .. code::
        kernel = lambda inverse_mass_matrix : blackjax.mcmc.mclmc.build_kernel(
        logdensity_fn=logdensity_fn,
        integrator=integrator,
        inverse_mass_matrix=inverse_mass_matrix,
        )

        (
            blackjax_state_after_tuning,
            blackjax_mclmc_sampler_params,
            num_tuning_steps,
        ) = blackjax.mclmc_find_L_and_step_size(
            mclmc_kernel=kernel,
            state=initial_state,
            rng_key=tune_key,
            num_samples=num_samples,
        )
    """
    step_params, L_params = stepsize_adaptation_params, L_adaptation_params
    frac_stepsize, frac_L = step_params.fraction_of_adaptation, L_params.fraction_of_adaptation
    if not (frac_stepsize > 0 and frac_L > 0 and frac_stepsize + frac_L < 1):
        raise ValueError(
            "fractions of adaptation must be positive and sum to less than 1 (the rest readjusts "
            f"the step size), got {frac_stepsize} and {frac_L}"
        )
    if num_adaptation_samples is None:
        num_adaptation_samples = num_samples
    steps_per_sample = step_params.steps_per_sample
    num_steps = tuple(
        _num_steps(num_adaptation_samples, fraction, steps_per_sample)
        for fraction in (frac_stepsize, frac_L, 1.0 - frac_stepsize - frac_L)
    )
    if not L_params.diagonal_preconditioning:
        num_steps = num_steps[:2] + (0,)

    dim = pytree_size(state.position)
    step_size = 0.25 * jnp.sqrt(dim) if step_params.step_size_init is None else step_params.step_size_init
    inverse_mass_matrix = (
        jnp.ones((dim,)) if L_params.inverse_mass_matrix_init is None else L_params.inverse_mass_matrix_init
    )
    params = MCLMCAdaptationState(steps_per_sample * step_size, step_size, inverse_mass_matrix)

    burn_in_key, adaptation_key = jax.random.split(rng_key)
    total_num_tuning_integrator_steps = 0
    if aggressive_burn_in_params.maxiter > 0:
        state, params, num_burn_in_steps = make_step_size_search(
            mclmc_kernel, steps_per_sample, aggressive_burn_in_params
        )(state, params, burn_in_key)
        total_num_tuning_integrator_steps += num_burn_in_steps

    state, params = make_L_step_size_adaptation(
        mclmc_kernel, dim, step_params, L_params
    )(state, params, num_steps, adaptation_key)
    total_num_tuning_integrator_steps += sum(num_steps)

    return state, params, total_num_tuning_integrator_steps


def make_step_size_search(kernel, steps_per_sample, aggressive_burn_in_params=default_aggressive_burn_in_params):
    """Bold-driver step size search, stopped once the log-density rarely increases."""
    max_steps, min_steps = aggressive_burn_in_params.maxiter, aggressive_burn_in_params.min_steps
    grow, shrink = aggressive_burn_in_params.grow, aggressive_burn_in_params.shrink
    decay, fail_level = aggressive_burn_in_params.decay, aggressive_burn_in_params.fail_level

    def search(state, params, rng_key):
        def cond(carry):
            n, _, _, fail, _ = carry
            return (n < max_steps) & ~((n >= min_steps) & (fail > fail_level))

        def body(carry):
            n, state, step_size, fail, key = carry
            key, step_key = jax.random.split(key)
            next_state, _ = kernel(params.inverse_mass_matrix)(
                rng_key=step_key, state=state, L=steps_per_sample * step_size, step_size=step_size
            )
            finite = (
                jnp.isfinite(next_state.logdensity)
                & jnp.all(jnp.isfinite(ravel_pytree(next_state.position)[0]))
                & jnp.all(jnp.isfinite(ravel_pytree(next_state.momentum)[0]))
                & jnp.all(jnp.isfinite(ravel_pytree(next_state.logdensity_grad)[0]))
            )
            improved = finite & (next_state.logdensity > state.logdensity)
            state = jax.tree_util.tree_map(
                lambda new, old: jnp.where(improved, new, old), next_state, state
            )
            step_size = step_size * jnp.where(improved, grow, shrink)
            fail = decay * fail + (1.0 - decay) * (1.0 - improved)
            return n + 1, state, step_size, fail, key

        n, state, step_size, _, _ = jax.lax.while_loop(
            cond, body, (0, state, params.step_size, 0.0, rng_key)
        )
        return state, params._replace(step_size=step_size, L=steps_per_sample * step_size), n

    return search


def make_L_step_size_adaptation(
    kernel,
    dim,
    stepsize_adaptation_params=default_stepsize_adaptation_params,
    L_adaptation_params=default_L_adaptation_params,
):
    """Adapts the stepsize, then the mass matrix and L of the MCLMC kernel. Designed for unadjusted MCLMC"""

    desired_energy_var = stepsize_adaptation_params.desired_energy_var
    trust_in_estimate = stepsize_adaptation_params.trust_in_estimate
    steps_per_sample = stepsize_adaptation_params.steps_per_sample
    num_effective_samples = stepsize_adaptation_params.num_effective_samples
    max_energy_error = stepsize_adaptation_params.max_energy_error
    decay_rate = (num_effective_samples - 1.0) / (num_effective_samples + 1.0)
    L_factor = L_adaptation_params.L_factor
    max_L_over_step_size = L_adaptation_params.max_L_over_step_size

    def make_run_steps(tie_L):
        """Scan of adaptation steps; with ``tie_L``, ``L = steps_per_sample * step_size`` throughout."""

        def predictor(previous_state, params, adaptive_state, rng_key):
            """does one step with the dynamics and updates the prediction for the optimal stepsize
            Designed for the unadjusted MCHMC"""

            time, x_average, step_size_max = adaptive_state

            rng_key, nan_key = jax.random.split(rng_key)

            # dynamics
            next_state, info = kernel(params.inverse_mass_matrix)(
                rng_key=rng_key,
                state=previous_state,
                L=params.L,
                step_size=params.step_size,
            )

            # step updating
            success, state, step_size_max, energy_change = handle_nans(
                previous_state,
                next_state,
                params.step_size,
                step_size_max,
                info.energy_change,
                nan_key,
                max_energy_error,
            )

            # Warning: var = 0 if there were nans, but we will give it a very small weight
            xi = (
                jnp.square(energy_change) / (dim * desired_energy_var)
            ) + 1e-8  # 1e-8 is added to avoid divergences in log xi
            xi = jnp.minimum(xi, 1e30)  # an overflowing xi would poison the running averages with nan
            weight = jnp.exp(
                -0.5 * jnp.square(jnp.log(xi) / (6.0 * trust_in_estimate))
            )  # the weight reduces the impact of stepsizes which are much larger on much smaller than the desired one.

            x_average = decay_rate * x_average + weight * (
                xi / jnp.power(params.step_size, 6.0)
            )
            time = decay_rate * time + weight
            step_size = jnp.power(
                x_average / time, -1.0 / 6.0
            )  # We use the Var[E] = O(eps^6) relation here.
            step_size = (step_size < step_size_max) * step_size + (
                step_size > step_size_max
            ) * step_size_max  # if the proposed stepsize is above the stepsize where we have seen divergences
            step_size = jnp.where(
                jnp.isfinite(step_size) & (step_size > 0), step_size, 0.5 * params.step_size
            )  # guard against under/overflow after huge energy errors
            params_new = params._replace(step_size=step_size)
            if tie_L:
                params_new = params_new._replace(L=steps_per_sample * step_size)

            adaptive_state = (time, x_average, step_size_max)

            return state, params_new, adaptive_state, success

        def step(iteration_state, weight_and_key):
            """does one step of the dynamics and updates the estimate of the posterior size and optimal stepsize"""

            mask, rng_key = weight_and_key
            state, params, adaptive_state, streaming_avg = iteration_state

            state, params, adaptive_state, success = predictor(
                state, params, adaptive_state, rng_key
            )

            x = ravel_pytree(state.position)[0]
            g = ravel_pytree(state.logdensity_grad)[0]
            # update the running average of x, x^2, g^2
            streaming_avg = incremental_value_update(
                expectation=jnp.array([x, jnp.square(x), jnp.square(g)]),
                incremental_val=streaming_avg,
                weight=mask * success * params.step_size,
            )

            return (state, params, adaptive_state, streaming_avg), None

        return lambda xs, state, params: jax.lax.scan(
            step,
            init=(
                state,
                params,
                (0.0, 0.0, jnp.inf),
                (0.0, jnp.zeros((3, dim))),
            ),
            xs=xs,
        )[0]

    run_steps_tied, run_steps_fixed_L = make_run_steps(True), make_run_steps(False)

    def L_step_size_adaptation(state, params, num_steps, rng_key):
        num_steps_stepsize, num_steps_L, num_steps_readjust = num_steps

        keys = jax.random.split(rng_key, num_steps_stepsize + num_steps_L + 1)
        keys, final_key = keys[:-1], keys[-1]

        # the moments are collected in the second stage only
        mask = jnp.concatenate((jnp.zeros(num_steps_stepsize), jnp.ones(num_steps_L)))
        state, params, _, (_, average) = run_steps_tied(
            xs=(mask, keys), state=state, params=params
        )

        if num_steps_L > 1:
            x_average, x_squared_average, g_squared_average = average
            variances = x_squared_average - jnp.square(x_average)
            usable = jnp.isfinite(variances) & (variances > 0)
            variances = jnp.where(usable, variances, params.inverse_mass_matrix)  # keep the previous scale

            if L_adaptation_params.diagonal_preconditioning:
                inverse_mass_matrix = (
                    fisher_inverse_mass_matrix(variances, g_squared_average)
                    if L_adaptation_params.fisher_mass_matrix
                    else variances
                )
                params = params._replace(inverse_mass_matrix=inverse_mass_matrix)

            L = L_factor * jnp.sqrt(jnp.sum(variances / params.inverse_mass_matrix))
            params = params._replace(L=L)

            if num_steps_readjust > 0:
                keys = jax.random.split(final_key, num_steps_readjust)
                state, params, _, _ = run_steps_fixed_L(
                    xs=(jnp.ones(num_steps_readjust), keys), state=state, params=params
                )
            params = params._replace(L=jnp.minimum(params.L, max_L_over_step_size * params.step_size))

        return state, MCLMCAdaptationState(params.L, params.step_size, params.inverse_mass_matrix)

    return L_step_size_adaptation


def fisher_inverse_mass_matrix(variances, grad_squared_average):
    """Fisher-based scale ``sqrt(var / E[g^2])``; falls back to ``var`` where the gradient moment is not usable."""
    fisher_scale = variances / grad_squared_average
    usable = jnp.isfinite(fisher_scale) & (fisher_scale > 0) & (variances > 0)
    return jnp.where(usable, jnp.sqrt(jnp.where(usable, fisher_scale, 1.0)), variances)


def handle_nans(
    previous_state,
    next_state,
    step_size,
    step_size_max,
    kinetic_change,
    key,
    max_energy_error=jnp.inf,
):
    """if there are nans or a divergence (energy error above ``max_energy_error``), let's reduce
    the stepsize, and not update the state. The function returns the old state in this case."""

    reduced_step_size = 0.8
    p, unravel_fn = ravel_pytree(next_state.position)
    q, unravel_fn = ravel_pytree(next_state.momentum)
    nonans = jnp.all(jnp.isfinite(p)) & jnp.all(jnp.isfinite(q)) & ~(kinetic_change > max_energy_error)
    state, step_size, kinetic_change = jax.tree_util.tree_map(
        lambda new, old: jax.lax.select(nonans, jnp.nan_to_num(new), old),
        (next_state, step_size_max, kinetic_change),
        (previous_state, step_size * reduced_step_size, 0.0),
    )

    state = jax.lax.cond(
        jnp.isnan(next_state.logdensity),
        lambda: state._replace(
            momentum=generate_unit_vector(key, previous_state.position)
        ),
        lambda: state,
    )

    return nonans, state, step_size, kinetic_change
