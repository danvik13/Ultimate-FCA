"""Numerical perturbation and neighborhood generators.

Enables controlled ablation across three neighborhood regimes:
1. Real observed training neighbors (on-manifold empirical data).
2. Distinct-donor interpolation (convex combinations within local hull).
3. Independent marginal perturbations (off-manifold Gaussian / empirical marginals).
"""

import numpy as np


def donor_interpolation(donors, n, rng):
    """Uniform ordered distinct donor pairs; coefficients in [.1,.9]."""
    if len(donors) < 2:
        raise ValueError("Interpolation needs at least two donors")
    a = rng.integers(len(donors), size=n)
    b = rng.integers(len(donors) - 1, size=n)
    b += b >= a
    t = rng.uniform(0.1, 0.9, n)
    rows = ((1 - t[:, None]) * donors[a] + t[:, None] * donors[b]).astype(np.float32)
    return rows, {
        "distribution": "donor_interpolation",
        "donor_a_positions": a.tolist(),
        "donor_b_positions": b.tolist(),
        "coefficients": t.tolist(),
    }


def marginal_gaussian_perturbation(x0, local_samples, n, rng, scale_factor=1.0):
    """Independent coordinate Gaussian perturbations centered at x0.

    Standard deviations match the local coordinate-wise standard deviation of local_samples.
    Diagnoses LIME-style independent off-manifold perturbations.
    """
    stds = np.std(local_samples, axis=0)
    # Guard against zero variance in any feature
    stds = np.maximum(stds, 1e-5) * scale_factor
    noise = rng.normal(0.0, stds, size=(n, len(x0))).astype(np.float32)
    rows = (x0[None, :] + noise).astype(np.float32)
    return rows, {
        "distribution": "marginal_gaussian",
        "stds": stds.tolist(),
        "scale_factor": scale_factor,
    }


def empirical_marginal_perturbation(x0, local_samples, n, rng):
    """Independent empirical marginal sampling from local neighbors.

    Each feature j is independently sampled from the local empirical marginal distribution.
    Destroys inter-feature correlations while preserving exact marginal support.
    """
    m, d = local_samples.shape
    rows = np.empty((n, d), dtype=np.float32)
    for j in range(d):
        choices = rng.choice(local_samples[:, j], size=n, replace=True)
        rows[:, j] = choices
    return rows, {"distribution": "empirical_marginal", "pool_size": m}
