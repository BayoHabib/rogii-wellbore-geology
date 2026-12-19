import torch

from models.candidate_vote_energy import candidate_vote_energy


def test_vote_accumulates_local_wins_for_one_complete_curve() -> None:
    x = torch.linspace(0.0, 20.0, 512)
    observed = torch.sin(x) + 0.1 * torch.sin(4.0 * x)
    reference = torch.sin(x + 0.5)
    candidates = torch.stack([reference, observed, torch.sin(x + 1.0)])
    result = candidate_vote_energy(observed, candidates, reference, 1.0)
    assert int(torch.argmax(result["vote_score"])) == 1
    assert 0.0 <= float(result["vote_entropy"]) <= 1.0


def test_vote_rejects_invalid_shape() -> None:
    try:
        candidate_vote_energy(torch.zeros(16), torch.zeros(2, 15), torch.zeros(16), 1.0)
    except ValueError as error:
        assert "lengths" in str(error)
    else:
        raise AssertionError("shape mismatch should fail")
