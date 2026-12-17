import numpy as np

from learning.kenyon import KenyonCellLayer, KenyonConfig


def test_cached_encoding_is_exact_and_owns_its_returned_arrays(monkeypatch):
    reference = KenyonCellLayer()
    cached = KenyonCellLayer(cache_repeated_inputs=True)
    inputs = np.random.default_rng(107).normal(size=(3, 128))
    expected = [reference.encode_vector(vector) for vector in inputs]
    for vector in inputs:
        actual = cached.encode_vector(vector)
        actual.activity.fill(0)
        actual.active_indices.fill(-1)

    def unexpected_encode(_vector):
        raise AssertionError("A recently encoded vector was recomputed")

    monkeypatch.setattr(cached, "_encode_array", unexpected_encode)
    for vector, state in zip(inputs, expected):
        actual = cached.encode_vector(vector)
        np.testing.assert_array_equal(actual.activity, state.activity)
        np.testing.assert_array_equal(actual.active_indices, state.active_indices)
        assert actual.active_count == state.active_count
        assert actual.sparsity == state.sparsity
        assert actual.has_input == state.has_input


def test_weight_replacement_bypasses_cache_and_default_weights_are_writable():
    config = KenyonConfig(n_inputs=4, n_kcs=8)
    input_vector = np.ones(4)
    cached = KenyonCellLayer(config, cache_repeated_inputs=True)
    assert cached.encode_vector(input_vector).has_input
    cached.weights = np.zeros_like(cached.weights)
    assert not cached.encode_vector(input_vector).has_input
    cached.weights.fill(1)
    assert cached.encode_vector(input_vector).has_input

    regular = KenyonCellLayer(config)
    regular.weights.fill(0)
    assert not regular.encode_vector(input_vector).has_input
