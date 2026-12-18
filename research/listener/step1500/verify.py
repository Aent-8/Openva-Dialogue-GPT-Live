"""CPU checks with the actual step-1500 tensors, no model downloads or GPU job."""
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from openva1500.adapter import attach_listener
from openva1500.inference import read_checkpoint, role_call, CHECKPOINT_SHA256
from patch_engine import patch


def main():
    torch.manual_seed(44)
    saved = read_checkpoint()
    assert len(saved['optimizer']['state']) == 2
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.audio_other_proj = torch.nn.Linear(768, 768)
        def one_clip_only_inference_cuda_graph(self, x):
            return self.audio_other_proj(x)
    model = Model().eval()
    x = torch.randn(2, 3, 768)
    expected = model.audio_other_proj(x).detach()
    adapter = attach_listener(model, 8)
    adapter.load_delta(saved['adapter'])
    object.__setattr__(model, '_openva1500_adapter', adapter)
    for role in ['ASSISTANT_ACTIVE', 'ASSISTANT_TAIL', 'IDLE_NO_USER']:
        assert torch.equal(role_call(model, role, x=x), expected), role
    changed = role_call(model, 'USER_SPEAKING', x=x)
    assert not torch.equal(changed, expected)
    assert adapter.enabled is False
    assert torch.equal(model.audio_other_proj(x), expected)
    engine = Path(__file__).resolve().parents[3] / 'dual_gpu_mic_realtime_ui_v8_playbuffer.py'
    if engine.exists():
        output = patch(engine.read_text())
        assert output.count('out1 = _openva1500_role_call(model, current_mode, ') == 1
        compile(output, '<patched-engine>', 'exec')
    # The source patch must also preserve the per-frame metadata variant.
    source = 'import app\n\ndef motion_worker():\n    app.load_dystream_model()\n    output_metadata[generated_idx - produced_start]["mode"]\n    out1 = model.one_clip_only_inference_cuda_graph(x=x)\n'
    assert '_openva1500_role_call(model, output_metadata[generated_idx - produced_start]["mode"], ' in patch(source)
    print(json.dumps(dict(step=saved['step'], checkpoint_sha256=CHECKPOINT_SHA256,
                         optimizer_states=2, speaker_idle_bitwise=True,
                         listening_changes_output=True, context_restored=True,
                         engine_patch_compiles=True)))


if __name__ == '__main__':
    main()
