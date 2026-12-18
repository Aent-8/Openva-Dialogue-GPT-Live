"""Zero-initialized listener delta; speaker bypass calls the unchanged base layer."""
from contextlib import contextmanager
import math
import torch
from torch import nn


class ListenerProjection(nn.Module):
    def __init__(self, base, rank=8):
        super().__init__()
        if not isinstance(base, nn.Linear) or not 0 < rank <= min(base.in_features, base.out_features):
            raise ValueError('Expected a linear projection and a valid rank')
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device, dtype=base.weight.dtype)
        self.up = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device, dtype=base.weight.dtype)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        self.enabled = False

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        return y + self.up(self.down(x))

    @contextmanager
    def listening(self, enabled=True):
        old = self.enabled
        self.enabled = bool(enabled)
        try:
            yield self
        finally:
            self.enabled = old

    def delta_state(self):
        return {'down': self.down.weight.detach().cpu().clone(), 'up': self.up.weight.detach().cpu().clone()}

    def load_delta(self, state):
        with torch.no_grad():
            self.down.weight.copy_(state['down']); self.up.weight.copy_(state['up'])


def attach_listener(model, rank=8):
    """Call AFTER loading/folding base EMA; do not overwrite or recapture production graphs here."""
    if isinstance(model.audio_other_proj, ListenerProjection):
        raise ValueError('Listener adapter already installed')
    model.requires_grad_(False)
    model.eval()
    adapter = ListenerProjection(model.audio_other_proj, rank)
    model.audio_other_proj = adapter
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    expected = {'audio_other_proj.down.weight', 'audio_other_proj.up.weight'}
    if names != expected: raise AssertionError(names)
    return adapter
