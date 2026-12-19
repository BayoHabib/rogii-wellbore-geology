import torch

from tvt_contextual.decoder import StructuredViterbiDecoder
from tvt_contextual.model import ContextualTVTModel
from tvt_contextual.synthetic import make_synthetic_batch


def main() -> None:
    torch.manual_seed(7)
    batch, tvt_true, speed_true = make_synthetic_batch(batch_size=1)
    speed_grid = torch.tensor([-0.50, -0.25, 0.0, 0.25, 0.50])

    model = ContextualTVTModel(
        feature_dim=16,
        context_dim=16,
        matching_window=7,
    )
    local = model.local_potentials(batch, speed_grid)
    print("Score volume:", tuple(local.scores.shape))

    decoder = StructuredViterbiDecoder(
        kinematic_weight=30.0,
        acceleration_weight=0.5,
    )
    decoded, blended, _ = model.decode(batch, speed_grid, decoder)
    print("Decoded:", tuple(decoded.tvt_path.shape))
    print("Blended:", tuple(blended.shape))
    print("Future target available only outside the model:", tuple(tvt_true.shape))


if __name__ == "__main__":
    main()
