"""Load the original adapter and gate it using the production worker's role."""
import hashlib
from pathlib import Path

import torch

from .adapter import attach_listener

CHECKPOINT_SHA256 = 'c6e9d2e7cc82ff84a419d78d0c7ae85d56adb2540f147de24e5ec44209afc466'
BASE_SHA256 = '15baf05196834ca54b4da7c2c9fd372b572e650b1edd84cb5a92c4be1689f29b'
DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / 'weights/step_001500.pt'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def read_checkpoint(path=DEFAULT_CHECKPOINT):
    if sha256(path) != CHECKPOINT_SHA256:
        raise ValueError('Expected the unchanged original step-1500 checkpoint')
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved['step'] != 1500 or saved['contract']['base_weights'] != 'EMA':
        raise ValueError('Unexpected step or base weight type')
    if saved['contract']['base_sha256'] != BASE_SHA256:
        raise ValueError('Unexpected base checkpoint contract')
    delta = saved['adapter']
    for name, shape in [('down', (8, 768)), ('up', (768, 8))]:
        if tuple(delta[name].shape) != shape or not torch.isfinite(delta[name]).all():
            raise ValueError('Invalid adapter tensor: ' + name)
    return saved


def install_loaded_app(app, checkpoint=DEFAULT_CHECKPOINT):
    """Call after app.load_dystream_model, with DYSTREAM_FOLD_EMA=1."""
    model = app._dystream_model
    if getattr(model, '_openva1500_adapter', None) is not None:
        return model._openva1500_adapter
    if app._dystream_ema is not None:
        raise ValueError('Fold base EMA before attaching the adapter: DYSTREAM_FOLD_EMA=1')
    if sha256(app._dystream_cfg.resume_ckpt) != BASE_SHA256:
        raise ValueError('Base last.ckpt does not match the original training base')
    saved = read_checkpoint(checkpoint)
    if getattr(model, 'cuda_graph_enabled', False):
        raise ValueError('Attach before production CUDA graph setup')
    adapter = attach_listener(model, 8)
    adapter.load_delta(saved['adapter'])
    # Avoid registering the same nn.Module twice in the model state_dict.
    object.__setattr__(model, '_openva1500_adapter', adapter)
    return adapter


def role_call(model, mode, **kwargs):
    """Keep the original sampler/history; enable only during USER_SPEAKING."""
    adapter = model._openva1500_adapter
    with adapter.listening(mode == 'USER_SPEAKING'):
        return model.one_clip_only_inference_cuda_graph(**kwargs)
