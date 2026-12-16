# Copyright 2020 The Cirq Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import numpy as np

import cirq


def test_produces_samples() -> None:
    a, b = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.H(a), cirq.CNOT(a, b), cirq.measure(a, key='a'), cirq.measure(b, key='b'))

    result = cirq.StabilizerSampler().sample(c, repetitions=100)
    assert 5 < sum(result['a']) < 95
    assert np.all(result['a'] ^ result['b'] == 0)


def test_reset() -> None:
    q = cirq.LineQubit(0)
    sampler = cirq.StabilizerSampler()
    c = cirq.Circuit(cirq.X(q), cirq.reset(q), cirq.measure(q))
    assert sampler.sample(c)['q(0)'][0] == 0
    c = cirq.Circuit(cirq.H(q), cirq.reset(q), cirq.measure(q))
    assert sampler.sample(c)['q(0)'][0] == 0
    c = cirq.Circuit(cirq.reset(q), cirq.measure(q))
    assert sampler.sample(c)['q(0)'][0] == 0


def test_repeated_measurement_key() -> None:
    q = cirq.LineQubit(0)
    c = cirq.Circuit(cirq.X(q), cirq.measure(q, key='m'), cirq.X(q), cirq.measure(q, key='m'))
    result = cirq.StabilizerSampler().run(c, repetitions=3)
    np.testing.assert_array_equal(result.records['m'], [[[1], [0]]] * 3)
    assert result.records['m'].shape == cirq.Simulator().run(c, repetitions=3).records['m'].shape


def test_repeated_measurement_key_multi_qubit() -> None:
    a, b = cirq.LineQubit.range(2)
    c = cirq.Circuit(
        cirq.X(a),
        cirq.measure(a, b, key='m'),
        cirq.X(b),
        cirq.measure(a, b, key='m'),
        cirq.measure(b, key='n'),
    )
    result = cirq.StabilizerSampler().run(c, repetitions=2)
    np.testing.assert_array_equal(result.records['m'], [[[1, 0], [1, 1]]] * 2)
    np.testing.assert_array_equal(result.records['n'], [[[1]]] * 2)
