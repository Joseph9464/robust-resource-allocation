from dataclasses import fields, replace

import numpy as np
import pytest

from resource_allocation.data_generator import GeneratorConfig, generate_instance


def test_reproducibility():
    first = generate_instance(GeneratorConfig(seed=42))
    repeat = generate_instance(GeneratorConfig(seed=42))
    different = generate_instance(GeneratorConfig(seed=43))
    for field in fields(first):
        np.testing.assert_array_equal(
            getattr(first, field.name), getattr(repeat, field.name)
        )
    assert not np.array_equal(first.demand, different.demand)


@pytest.mark.parametrize("dimensions", [(1, 1, 1), (5, 10, 3), (100, 500, 30)])
def test_shapes_and_compatibility(dimensions):
    resources, requests, periods = dimensions
    instance = generate_instance(GeneratorConfig(*dimensions))
    assert instance.capacity.shape == (resources, periods)
    assert instance.demand.shape == (requests, periods)
    assert instance.compatible.shape == (resources, requests)
    assert instance.compatible.any(axis=0).all()
    np.testing.assert_allclose(instance.deviation, 0.2 * instance.demand)


def test_zero_uncertainty():
    instance = generate_instance(GeneratorConfig(uncertainty=0))
    assert np.count_nonzero(instance.deviation) == 0


@pytest.mark.parametrize(
    "overrides", [{"resources": 0}, {"seed": -1}, {"uncertainty": 1.1}]
)
def test_invalid_generator_configuration(overrides):
    with pytest.raises(ValueError):
        GeneratorConfig(**overrides)


def test_reject_inconsistent_horizon():
    instance = generate_instance(GeneratorConfig())
    with pytest.raises(ValueError, match="common horizon"):
        replace(instance, demand=instance.demand[:, :-1])


def test_reject_invalid_cost():
    instance = generate_instance(GeneratorConfig())
    with pytest.raises(ValueError, match="cost"):
        replace(instance, cost=np.full_like(instance.cost, np.nan))
