# SPDX-FileCopyrightText: 2026 ZenteiQ AiTech Innovations Pvt. Ltd.
# SPDX-License-Identifier: LGPL-3.0-only
# Portions derived from neuraloperator (https://github.com/neuraloperator/neuraloperator),
# Copyright (c) 2023 NeuralOperator developers, MIT License; see
# THIRD_PARTY_NOTICES.md.

"""
Unit tests for UnitGaussianNormalizer (JAX/Flax).

Mirrors ``neuralop/data/transforms/tests/test_unit_gaussian_normalizer.py``:
the three reference tests (created-from-stats, fit-from-data, incremental
update) are reproduced against the functional JAX implementation. The
``dim`` argument of the PyTorch normalizer corresponds to ``axis`` here, and
``fit`` / ``partial_fit`` return new instances rather than mutating in place.
The spatial extent is reduced from the reference (40x50x60 -> 8x10x12) to keep
the JAX/XLA test fast while preserving the 5D reduction structure.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flaky import flaky

from scirex.data.transforms.normalizers import (
    DictUnitGaussianNormalizer,
    Normalizer,
    UnitGaussianNormalizer,
)
from tests import tolerances

EPS = 1e-6
REDUCE_AXIS = (0, 2, 3, 4)


def _sample(key=0):
    return jax.random.uniform(jax.random.PRNGKey(key), (16, 3, 8, 10, 12)) * 2.5


@flaky(max_runs=4, min_passes=3)
def test_UnitGaussianNormalizer_created_from_stats() -> None:
    """Initialised from ground-truth mean/std, transform is invertible and
    yields ~zero mean / ~unit std."""
    x = _sample(0)
    mean = jnp.mean(x, axis=REDUCE_AXIS, keepdims=True)
    std = jnp.std(x, axis=REDUCE_AXIS, keepdims=True)

    normalizer = UnitGaussianNormalizer(mean=mean, std=std, eps=EPS)
    x_normalized = normalizer.transform(x)
    x_unnormalized = normalizer.inverse_transform(x_normalized)

    assert jnp.allclose(x_unnormalized, x, atol=1e-4)
    assert jnp.mean(x_normalized) <= EPS
    assert (jnp.std(x_normalized) - 1) <= EPS


@flaky(max_runs=4, min_passes=3)
def test_UnitGaussianNormalizer_from_data() -> None:
    """Fitting the whole batch at once recovers mean/std and is invertible."""
    x = _sample(1)
    mean = jnp.mean(x, axis=REDUCE_AXIS, keepdims=True)
    std = jnp.std(x, axis=REDUCE_AXIS, keepdims=True)

    normalizer = UnitGaussianNormalizer.create(axis=REDUCE_AXIS, eps=EPS).fit(x)

    assert jnp.allclose(normalizer.mean, mean, atol=tolerances.atol(1e-5))
    assert jnp.allclose(normalizer.std, std, rtol=EPS, atol=EPS)

    x_normalized = normalizer.transform(x)
    x_unnormalized = normalizer.inverse_transform(x_normalized)

    assert jnp.allclose(x_unnormalized, x, atol=1e-4)
    assert jnp.mean(x_normalized) <= EPS
    assert (jnp.std(x_normalized) - 1) <= EPS


@flaky(max_runs=4, min_passes=3)
def test_UnitGaussianNormalizer_incremental_update() -> None:
    """Incremental (partial_fit) statistics match a single-pass fit and are
    invertible."""
    x = _sample(2)
    mean = jnp.mean(x, axis=REDUCE_AXIS, keepdims=True)

    normalizer = UnitGaussianNormalizer.create(axis=REDUCE_AXIS, eps=EPS).partial_fit(
        x, batch_size=2
    )

    x_normalized = normalizer.transform(x)
    x_unnormalized = normalizer.inverse_transform(x_normalized)

    assert jnp.allclose(x_unnormalized, x, atol=1e-4)
    assert jnp.mean(x_normalized) <= EPS
    assert (jnp.std(x_normalized) - 1) <= EPS
    # incremental mean matches the analytic mean
    assert jnp.allclose(normalizer.mean, mean, atol=1e-4)


def test_partial_fit_matches_fit() -> None:
    """partial_fit over several batches gives the same mean and population
    std (ddof 0) as fit on the concatenated data."""
    x = jax.random.normal(jax.random.PRNGKey(4), (4, 5)) * 2.0 + 3.0
    full = UnitGaussianNormalizer.create(axis=(0, 1)).fit(x)
    for batch_size in (1, 3):
        incremental = UnitGaussianNormalizer.create(axis=(0, 1)).partial_fit(
            x, batch_size=batch_size
        )
        assert incremental.n_elements == full.n_elements == 20
        assert jnp.allclose(incremental.mean, full.mean, rtol=1e-6)
        assert jnp.allclose(incremental.std, full.std, rtol=1e-5)
        assert jnp.allclose(incremental.std, jnp.std(x), rtol=1e-5)


def test_partial_fit_matches_fit_uneven_batches() -> None:
    """7 samples in batches of 3 (3 + 3 + 1) give the same statistics as fit,
    with and without a mask."""
    x = jax.random.normal(jax.random.PRNGKey(5), (7, 4)) * 2.0 + 3.0
    for mask in (None, jnp.array([1, 1, 0, 1])):
        full = UnitGaussianNormalizer.create(axis=(0, 1), mask=mask).fit(x)
        incremental = UnitGaussianNormalizer.create(axis=(0, 1), mask=mask).partial_fit(
            x, batch_size=3
        )
        assert jnp.array_equal(incremental.n_elements, full.n_elements)
        assert jnp.allclose(incremental.mean, full.mean, rtol=1e-6)
        assert jnp.allclose(incremental.std, full.std, rtol=1e-5)


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("offset", [300.0, 1e4])
def test_partial_fit_std_with_large_mean(offset: float, masked: bool) -> None:
    """The merged std keeps its precision when the mean is large compared with
    the std (here std 1)."""
    rng = np.random.default_rng(1)
    data = (rng.standard_normal((16, 1000)) + offset).astype(np.float32)
    mask = jnp.ones((1000,)) if masked else None
    normalizer = UnitGaussianNormalizer.create(axis=(0, 1), mask=mask).partial_fit(
        jnp.asarray(data), batch_size=4
    )
    expected = np.std(data.astype(np.float64))
    assert np.allclose(np.asarray(normalizer.std), expected, rtol=1e-4)


def test_partial_fit_skips_empty_batch() -> None:
    """partial_fit on an empty leading dim is a no-op (returns unfitted state)."""
    normalizer = UnitGaussianNormalizer.create(axis=REDUCE_AXIS, eps=EPS)
    empty = jnp.zeros((0, 3, 8, 10, 12))
    result = normalizer.partial_fit(empty)
    assert result.mean is None
    assert result.n_elements == 0


def test_basic_normalizer_round_trip() -> None:
    """The plain Normalizer struct transform/inverse_transform round-trips."""
    x = _sample(3)
    mean = jnp.mean(x, axis=REDUCE_AXIS, keepdims=True)
    std = jnp.std(x, axis=REDUCE_AXIS, keepdims=True)
    norm = Normalizer(mean=mean, std=std, eps=EPS)
    assert jnp.allclose(norm.inverse_transform(norm.transform(x)), x, atol=1e-4)


# ---------------------------------------------------------------------------
# UnitGaussianNormalizer.from_dataset and the masked reduction path
# ---------------------------------------------------------------------------


def test_UnitGaussianNormalizer_from_dataset() -> None:
    """from_dataset fits one normalizer per requested key over a dict-dataset."""
    dataset = [
        {"a": jnp.ones((3,)), "b": jnp.zeros((3,))},
        {"a": 3.0 * jnp.ones((3,)), "b": jnp.zeros((3,))},
    ]
    instances = UnitGaussianNormalizer.from_dataset(dataset, axis=(0,), keys=["a"])
    # only the requested key is fitted
    assert set(instances.keys()) == {"a"}
    # the mean over the two samples {1, 3} is 2
    assert jnp.allclose(instances["a"].mean, 2.0, atol=tolerances.atol(1e-5))


def test_UnitGaussianNormalizer_from_dataset_infers_keys() -> None:
    """When keys is None, every field in the first sample gets a normalizer."""
    dataset = [{"x": jnp.ones((4,)), "y": 2.0 * jnp.ones((4,))}]
    instances = UnitGaussianNormalizer.from_dataset(dataset, axis=(0,))
    assert set(instances.keys()) == {"x", "y"}


def test_UnitGaussianNormalizer_create_with_int_axis() -> None:
    """A scalar int axis is normalized to a one-tuple."""
    normalizer = UnitGaussianNormalizer.create(axis=0)
    assert normalizer.axis == (0,)


def test_UnitGaussianNormalizer_call_delegates_to_transform() -> None:
    """__call__ is an alias for transform()."""
    x = _sample(6)
    normalizer = UnitGaussianNormalizer.create(axis=REDUCE_AXIS).fit(x)
    assert jnp.allclose(normalizer(x), normalizer.transform(x))


def test_UnitGaussianNormalizer_masked_fit_runs() -> None:
    """The masked reduction path produces finite, correctly-shaped statistics."""
    data = jnp.arange(2 * 4, dtype=jnp.float32).reshape(2, 4)
    mask = jnp.array([1, 1, 0, 0])
    normalizer = UnitGaussianNormalizer.create(axis=(0, 1), mask=mask).fit(data)
    assert normalizer.mean.shape == (1, 1)
    assert jnp.all(jnp.isfinite(normalizer.mean))
    assert jnp.all(jnp.isfinite(normalizer.std))


def test_UnitGaussianNormalizer_masked_fit_ignores_padding() -> None:
    """mask == 0 marks padding: the statistics are those of the valid entries
    only (here 1, 2, 3, 3, 4, 5: mean 3, population variance 5/3)."""
    data = jnp.array(
        [
            [1.0, 2.0, 3.0, 1000.0, 1000.0, 1000.0],
            [3.0, 4.0, 5.0, 1000.0, 1000.0, 1000.0],
        ]
    )
    mask = jnp.array([1, 1, 1, 0, 0, 0])
    normalizer = UnitGaussianNormalizer.create(axis=(0, 1), mask=mask).fit(data)
    assert normalizer.mean.shape == normalizer.std.shape == (1, 1)
    assert jnp.allclose(normalizer.mean, 3.0, rtol=1e-6)
    assert jnp.allclose(normalizer.std, jnp.sqrt(5.0 / 3.0), rtol=1e-6)
    assert int(jnp.sum(normalizer.n_elements)) == 6


def test_UnitGaussianNormalizer_masked_matches_valid_entries_per_channel() -> None:
    """Per-channel masked statistics (axis over batch and points) equal the
    unmasked statistics of the valid entries of each channel, have the shape
    of the unmasked statistics, and partial_fit over several batches agrees
    with fit on all data."""
    key = jax.random.PRNGKey(7)
    data = jax.random.normal(key, (6, 2, 5)) * 3.0 + 1.0
    # channel 0 keeps points 0..2, channel 1 keeps points 0..3
    mask = jnp.array([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]])
    padded = jnp.where(mask == 1, data, 1e3)
    axis = (0, 2)

    masked = UnitGaussianNormalizer.create(axis=axis, mask=mask).fit(padded)
    unmasked = UnitGaussianNormalizer.create(axis=axis).fit(padded)
    assert masked.mean.shape == masked.std.shape == unmasked.mean.shape == (1, 2, 1)

    for c, n_valid in enumerate((3, 4)):
        valid = data[:, c, :n_valid]
        assert jnp.allclose(masked.mean[0, c, 0], jnp.mean(valid), rtol=1e-5)
        assert jnp.allclose(masked.std[0, c, 0], jnp.std(valid), rtol=1e-5)

    incremental = UnitGaussianNormalizer.create(axis=axis, mask=mask).partial_fit(
        padded, batch_size=2
    )
    assert incremental.mean.shape == masked.mean.shape
    assert jnp.allclose(incremental.mean, masked.mean, rtol=1e-5)
    assert jnp.array_equal(incremental.n_elements, masked.n_elements)


@pytest.mark.parametrize("offset", [300.0, 1e4])
def test_UnitGaussianNormalizer_masked_std_with_large_mean(offset: float) -> None:
    """The masked std keeps its precision when the mean is large compared with
    the std (here std 1); E[x^2] - E[x]^2 in float32 loses it to
    cancellation."""
    rng = np.random.default_rng(0)
    data = (rng.standard_normal((16, 1000)) + offset).astype(np.float32)
    mask = jnp.ones((1000,))
    normalizer = UnitGaussianNormalizer.create(axis=(0, 1), mask=mask).fit(
        jnp.asarray(data)
    )
    expected = np.std(data.astype(np.float64))
    assert np.allclose(np.asarray(normalizer.std), expected, rtol=1e-4)


def test_UnitGaussianNormalizer_masked_empty_channel_is_finite() -> None:
    """A channel without included entries gets mean 0 and std 0 instead of
    NaN, in fit and partial_fit, and transform stays finite."""
    data = jax.random.normal(jax.random.PRNGKey(3), (3, 2, 4))
    mask = jnp.array([[1, 1, 0, 0], [0, 0, 0, 0]])
    axis = (0, 2)
    for normalizer in (
        UnitGaussianNormalizer.create(axis=axis, mask=mask).fit(data),
        UnitGaussianNormalizer.create(axis=axis, mask=mask).partial_fit(
            data, batch_size=1
        ),
    ):
        assert jnp.allclose(normalizer.mean[0, 0, 0], jnp.mean(data[:, 0, :2]))
        assert normalizer.mean[0, 1, 0] == 0.0
        assert normalizer.std[0, 1, 0] == 0.0
        assert jnp.all(jnp.isfinite(normalizer.transform(data)))


def test_UnitGaussianNormalizer_masked_partial_fit_std_matches_fit() -> None:
    """Masked partial_fit over several batches gives the population std of the
    valid entries, as masked fit does."""
    data = jnp.array([[1.0, 2.0, 99.0], [3.0, 4.0, 99.0], [5.0, 6.0, 99.0]])
    mask = jnp.array([1, 1, 0])
    full = UnitGaussianNormalizer.create(axis=(0, 1), mask=mask).fit(data)
    incremental = UnitGaussianNormalizer.create(axis=(0, 1), mask=mask).partial_fit(
        data, batch_size=1
    )
    # valid entries 1..6: mean 3.5, population variance 35/12
    assert jnp.allclose(incremental.mean, 3.5, rtol=1e-6)
    assert jnp.allclose(incremental.std, jnp.sqrt(35.0 / 12.0), rtol=1e-5)
    assert jnp.allclose(incremental.std, full.std, rtol=1e-5)


def test_UnitGaussianNormalizer_masked_incremental_runs() -> None:
    """The masked incremental path runs across multiple partial_fit batches."""
    data = jnp.arange(4 * 4, dtype=jnp.float32).reshape(4, 4)
    mask = jnp.array([1, 0, 1, 0])
    normalizer = UnitGaussianNormalizer.create(axis=(0, 1), mask=mask).partial_fit(
        data, batch_size=2
    )
    assert normalizer.n_elements > 0
    assert jnp.all(jnp.isfinite(normalizer.mean))


# ---------------------------------------------------------------------------
# DictUnitGaussianNormalizer
# ---------------------------------------------------------------------------


def _dict_normalizer():
    field = UnitGaussianNormalizer(
        mean=jnp.array([1.0, 1.0, 1.0]), std=jnp.array([2.0, 2.0, 2.0])
    )
    return DictUnitGaussianNormalizer.create(
        normalizer_dict={"a": field},
        input_mappings={"a": slice(0, 3)},
        return_mappings={"a": slice(0, 3)},
    )


def test_DictUnitGaussianNormalizer_round_trip() -> None:
    """transform normalizes the mapped slice; inverse_transform recovers it."""
    norm = _dict_normalizer()
    x = jnp.arange(6.0)
    transformed = norm.transform(x)
    # the unmapped tail (indices 3..5) is left untouched
    assert jnp.allclose(transformed[3:], x[3:])
    # __call__ delegates to transform
    assert jnp.allclose(norm(x), transformed)
    # the mapped slice round-trips through inverse_transform
    assert jnp.allclose(
        norm.inverse_transform(transformed)[:3], x[:3], atol=tolerances.atol(1e-5)
    )


def test_DictUnitGaussianNormalizer_key_mismatch_asserts() -> None:
    """create asserts when normalizer keys do not match the input/return mappings."""
    field = UnitGaussianNormalizer(mean=jnp.zeros((3,)), std=jnp.ones((3,)))
    with pytest.raises(AssertionError):
        DictUnitGaussianNormalizer.create(
            normalizer_dict={"a": field},
            input_mappings={"b": slice(0, 3)},
            return_mappings={"a": slice(0, 3)},
        )
    with pytest.raises(AssertionError):
        DictUnitGaussianNormalizer.create(
            normalizer_dict={"a": field},
            input_mappings={"a": slice(0, 3)},
            return_mappings={"b": slice(0, 3)},
        )


def test_DictUnitGaussianNormalizer_from_dataset() -> None:
    """from_dataset builds and fits the composite normalizer over a dict-dataset."""
    dataset = [
        {"a": jnp.ones((3,)), "b": jnp.zeros((3,))},
        {"a": 3.0 * jnp.ones((3,)), "b": jnp.zeros((3,))},
    ]
    norm = DictUnitGaussianNormalizer.from_dataset(
        dataset,
        input_mappings={"a": slice(0, 3)},
        return_mappings={"a": slice(0, 3)},
        axis=(0,),
    )
    assert isinstance(norm, DictUnitGaussianNormalizer)
    assert set(norm.normalizer_dict.keys()) == {"a"}
    assert jnp.allclose(norm.normalizer_dict["a"].mean, 2.0, atol=tolerances.atol(1e-5))
