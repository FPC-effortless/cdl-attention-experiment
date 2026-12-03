"""Native EventCOG with tied per-layer direct-address selection."""

from torch.nn import functional as F

from cog_agent_memory_006.models import EventCOG


class RoutedEventCOG(EventCOG):
    """Use a fresh layer input for each direct address with the same 8 router rows.

    role and payload logits are computed once from the observation. The additional
    linear projection for layer two is 64 by 8. Both modes accept baseline state
    dictionaries and carry the same tensors between events.
    """

    def __init__(self, feature_dim, head_sizes, ff_width=256, *, routing="layer_address"):
        if routing not in ("shared", "layer_address"):
            raise ValueError("routing must be shared or layer_address")
        super().__init__(feature_dim, head_sizes, ff_width=ff_width)
        self.routing = routing
        self.architecture["direct_routing"] = routing

    def forward(self, features, state=None):
        hidden = self.encoder(features)
        role, first_address, payload = self.roles(hidden).split((4, 8, 8), dim=-1)
        next_state = []
        for index, block in enumerate(self.blocks):
            address = first_address
            if index > 0 and self.routing == "layer_address":
                address = F.linear(hidden, self.roles.weight[4:12], self.roles.bias[4:12])
            hidden, updated = block(
                hidden,
                (role, address, payload),
                self.payload_maps[index],
                None if state is None else state[index],
            )
            next_state.append(updated)
        return self.choices(self.norm(hidden)), next_state
