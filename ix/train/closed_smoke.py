"""One real eight-image multimodal backward, with no answer tokens in the input."""
from __future__ import annotations

import time

from ix.data.cpu_protocol import cpu_clips
from ix.data.observability import OUTPUT
from ix.obs.runtime import atomic_json
from ix.train.closed_data import prepare_batch
from ix.train.closed_model import (
    balanced_closed_loss, class_weights, closed_logits, load_closed, to_device
)


def smoke() -> None:
    import numpy as np
    import torch

    model, processor, ids, report = load_closed()
    train = [clip for clip in cpu_clips() if clip.role == 'train']
    prior, weights = class_weights(np.array([clip.label for clip in train]))
    batch, audit = prepare_batch(train[0], 'gray8', processor, training=True)
    device = to_device(batch)
    frozen = {name: value._version for name, value in model.named_parameters()
              if not value.requires_grad}
    model.train()
    model.get_base_model().model.visual.eval()
    torch.cuda.synchronize()
    start = time.monotonic()
    logits = closed_logits(model, device, ids)
    loss = balanced_closed_loss(logits, torch.tensor([train[0].label], device='cuda'),
                                 torch.from_numpy(weights).cuda())
    assert torch.isfinite(loss)
    loss.backward()
    torch.cuda.synchronize()
    micro_seconds = time.monotonic() - start
    gradient_norm = sum(float(value.grad.float().norm()) for value in model.parameters()
                        if value.requires_grad and value.grad is not None)
    assert gradient_norm > 0
    assert all(value.grad is None and value._version == frozen[name]
               for name, value in model.named_parameters() if not value.requires_grad)
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.inference_mode():
        closed_logits(model, device, ids)
        torch.cuda.synchronize()
        start = time.monotonic()
        for _ in range(3):
            evaluation = closed_logits(model, device, ids)
        torch.cuda.synchronize()
    report.update(status='passed', loss=float(loss.detach()), logit_shape=list(logits.shape),
                  lora_gradient_norm=gradient_norm, frozen_parameter_versions_unchanged=True,
                  train_micro_seconds=micro_seconds,
                  warm_prefill_seconds=(time.monotonic() - start) / 3,
                  peak_gpu_bytes=torch.cuda.max_memory_allocated(), input=audit,
                  prior=prior.tolist(), no_answer_tokens_input=True)
    atomic_json(OUTPUT / 'closed_scoring_contract.json', report)
    print('closed scoring contract passed', report, flush=True)
    del model
    torch.cuda.empty_cache()


if __name__ == '__main__':
    smoke()
