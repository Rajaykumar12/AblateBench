"""GGUF evaluation helpers (llama-server itself runs on Modal)."""
import math

import torch

from eval_gguf import (
    approx_log_probs,
    completion_request,
    first_token_top_logprobs,
    letter_prediction,
    truncate_log_probs,
)
from eval_kl import mean_kl_divergence


def test_completion_request_is_greedy_and_asks_for_raw_logprobs():
    body = completion_request([1, 2, 3], n_predict=1, n_probs=50)
    assert body["prompt"] == [1, 2, 3] and body["temperature"] == 0.0 and body["top_k"] == 1
    assert body["n_probs"] == 50 and body["post_sampling_probs"] is False
    assert "n_probs" not in completion_request([1], n_predict=8)


def test_parses_llama_server_probabilities():
    response = {"completion_probabilities": [{
        "id": 5, "logprob": -0.1,
        "top_logprobs": [{"id": 5, "token": "A", "logprob": -0.1}, {"id": 9, "token": "B", "logprob": -2.5}],
    }]}
    assert first_token_top_logprobs(response) == {5: -0.1, 9: -2.5}


def test_approx_log_probs_spreads_the_missing_mass_and_sums_to_one():
    top = {3: math.log(0.5), 7: math.log(0.3)}
    lp = approx_log_probs(top, vocab_size=10)
    assert torch.isclose(lp.exp().sum(), torch.tensor(1.0), atol=1e-6)
    assert torch.isclose(lp[0].exp(), torch.tensor(0.2 / 8), atol=1e-7)
    assert torch.isclose(lp[3].exp(), torch.tensor(0.5), atol=1e-7)


def test_truncation_is_exact_when_the_tail_is_flat_and_small_otherwise():
    torch.manual_seed(0)
    logits = torch.randn(4, 500) * 3
    full = torch.log_softmax(logits, dim=-1)
    assert mean_kl_divergence(full, truncate_log_probs(full, 499)) < 1e-6
    assert mean_kl_divergence(full, truncate_log_probs(full, 100)) < 0.05


def test_letter_prediction_scores_missing_letters_as_minus_infinity():
    assert letter_prediction({10: -1.0, 11: -0.5, 12: -3.0}, [10, 11, 12]) == (1, True)
    assert letter_prediction({10: -1.0, 12: -3.0}, [10, 11, 12]) == (0, False)
