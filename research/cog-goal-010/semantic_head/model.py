"""Native EventCOG with semantic scope scores on the four-scope TrackB1 interface."""
import torch
from torch import nn
from observations import FEATURE_LAYOUT, PHASES

FIELDS = {}
offset = 0
for name, width in FEATURE_LAYOUT:
    FIELDS[name] = slice(offset, offset + width)
    offset += width
ACTION = FIELDS["phase"].start + PHASES.index("action")
CANDIDATES = FIELDS["payload_candidates"]


def validate_action_candidates(features):
    """Check a batch at the data boundary. Requires the original four-scope schema."""
    selected = features[..., CANDIDATES][features[..., ACTION] > 0.5].reshape(-1, 4, 4)
    if selected.shape[0] == 0:
        return
    codes = selected[..., 0] * 16
    expected = torch.arange(4, dtype=codes.dtype, device=codes.device).expand_as(codes)
    if not torch.equal(codes.sort().values, expected) or torch.any(selected[..., 1:] != 0):
        raise ValueError("Every action needs exactly one of each scope 0..3 with zero trailing fields")


class SemanticScopeCOG(nn.Module):
    """Train the original four payload scores as scope scores on action steps.

    For actions, the backbone sees candidates in canonical scope order. The caller-facing
    payload logits are gathered into the actual offered order. The frozen environment
    and existing positional cross-entropy can use these scores directly.
    """
    def __init__(self, native):
        super().__init__()
        if native.arm != "cog":
            raise ValueError("Expected a native EventCOG controller")
        self.native = native
        candidates = torch.zeros((4, 4), dtype=native.encoder[0].weight.dtype,
                                 device=native.encoder[0].weight.device)
        candidates[:, 0] = torch.arange(4, device=candidates.device, dtype=candidates.dtype) / 16
        self.register_buffer("canonical_candidates", candidates.flatten(), persistent=False)
        self.arm = native.arm
        self.architecture = {**native.architecture, "semantic_action_scope": True}

    def forward(self, features, state=None):
        action = features[..., ACTION] > 0.5
        offered = features[..., CANDIDATES]
        visible_candidates = torch.where(action.unsqueeze(-1), self.canonical_candidates, offered)
        canonical_features = torch.cat((features[..., :CANDIDATES.start],
                                        visible_candidates,
                                        features[..., CANDIDATES.stop:]), dim=-1)
        logits, state = self.native(canonical_features, state)
        # Other phases have unrestricted payload items; use a valid placeholder
        # index for those rows and pass their original positional logits through.
        codes = torch.where(action.unsqueeze(-1), offered[..., ::4] * 16, 0).to(torch.long)
        positional = logits["payload"]
        action_output = positional.gather(-1, codes)
        return {**logits, "payload": torch.where(action.unsqueeze(-1), action_output, positional)}, state
