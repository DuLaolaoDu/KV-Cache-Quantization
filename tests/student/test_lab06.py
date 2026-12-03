import pytest
from inference_labs.contracts import Observation
from inference_labs.lab06_dynamic import AdaptivePolicy

pytestmark = pytest.mark.student


def test_cold_start_and_feedback_produce_valid_k():
    policy = AdaptivePolicy()
    history = [1, 2, 3, 4]
    observations = []
    for accept_all in (False, True):
        k = policy(history.copy(), tuple(observations))
        assert k in {0, 1, 2, 4}
        accepted = k if accept_all else 0
        observations.append(Observation(k, k, accepted, accepted + 1, 1., 2.))
        history.extend([5] * (accepted + 1))
    assert policy(history, tuple(observations)) in {0, 1, 2, 4}
