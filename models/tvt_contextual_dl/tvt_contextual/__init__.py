from .data import WellBatch, validate_scope, build_anchor_corridor
from .encoders import SharedTCNEncoder, AnchorContextEncoder, FiLMAdapter
from .matching import SpeedConditionedMatcher, sample_uniform_sequence
from .priors import (
    GeometrySignPrior,
    TransitionCueHead,
    add_geometry_sign_prior,
    add_transition_width_prior,
)
from .decoder import StructuredViterbiDecoder, DecodeResult
from .gating import ConservativeRetractionGate, blend_with_anchor
from .model import ContextualTVTModel, LocalPotentials
from .losses import (
    masked_huber_loss,
    local_state_cross_entropy,
    kinematic_consistency_loss,
)

from .preprocessing import (
    DEFAULT_AMP_WINDOWS,
    build_gr_context_features,
    build_single_well_batch,
    gr_context_feature_names,
    resample_typewell_uniform,
)
from .training import compute_supervised_losses, TrainingOutput
