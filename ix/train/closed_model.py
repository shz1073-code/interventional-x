"""Language-side rank-4 LoRA and exact six-row output-embedding closed scoring."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any

import numpy as np

from ix.obs.runtime import ROOT, read_json, sha256


@dataclass(frozen=True)
class ClosedConfig:
    rank: int = 4
    alpha: int = 8
    dropout: float = 0.0
    learning_rate: float = 0.0001
    accumulation: int = 8
    weight_decay: float = 0.01
    epochs: int = 2
    validate_every_updates: int = 64
    selection_budget_seconds: int = 1800
    hard_timeout_seconds: int = 2700
    taus: tuple[float, ...] = (0.0, 0.5, 1.0)
    seed: int = 42


def candidate_ids(tokenizer: Any) -> list[int]:
    encoded = [tokenizer.encode(str(label), add_special_tokens=False) for label in range(6)]
    assert all(len(value) == 1 for value in encoded)
    result = [value[0] for value in encoded]
    assert len(set(result)) == 6
    assert [tokenizer.decode([value]) for value in result] == list('012345')
    return result


def load_closed(config: ClosedConfig = ClosedConfig(), adapter: Any = None
                ) -> tuple[Any, Any, list[int], dict[str, Any]]:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    torch.set_num_threads(1)
    torch.manual_seed(config.seed)
    folder = ROOT / 'data/models/Qwen3.5-4B'
    download = read_json(folder / 'download_record.json')
    hashes = {}
    for record in download['files']:
        if record['filename'].endswith('.safetensors'):
            value = sha256(folder / record['filename'])
            assert value == record['sha256']
            hashes[record['filename']] = value
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        folder, dtype=torch.bfloat16, device_map={'': 'cuda:0'}, attn_implementation='sdpa',
        local_files_only=True, trust_remote_code=False)
    pattern = (r'model\.language_model\.layers\.\d+\.'
               r'(self_attn\.(q_proj|v_proj)|linear_attn\.in_proj_qkv)')
    targets = [name for name, module in base.named_modules()
               if re.fullmatch(pattern, name) and isinstance(module, torch.nn.Linear)]
    assert targets and all(name.startswith('model.language_model.') for name in targets)
    if adapter is None:
        model = get_peft_model(base, LoraConfig(task_type='CAUSAL_LM', r=config.rank,
                              lora_alpha=config.alpha, lora_dropout=config.dropout,
                              target_modules=targets, bias='none'), autocast_adapter_dtype=True)
    else:
        model = PeftModel.from_pretrained(base, adapter, is_trainable=False,
                                          autocast_adapter_dtype=True)
    base.config.use_cache = False
    base.config.text_config.use_cache = False
    if adapter is None:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': True})
        if not (getattr(base, '_require_grads_hooks', None) or
                getattr(base, '_require_grads_hook', None)):
            base.enable_input_require_grads()
        base.model.visual.gradient_checkpointing = False
    trainable = {name: value for name, value in model.named_parameters() if value.requires_grad}
    assert all('.lora_' in name and value.dtype == torch.float32
               for name, value in trainable.items())
    assert adapter is not None or trainable
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    ids = candidate_ids(processor.tokenizer)
    report = {'config': asdict(config), 'target_modules': targets, 'candidate_token_ids': ids,
              'trainable_parameters': sum(value.numel() for value in trainable.values()),
              'trainable_dtype': 'float32', 'base_dtype': 'bfloat16', 'weight_sha256': hashes,
              'gradient_checkpointing': 'reentrant, embedding-output gradient hook',
              'scoring': 'last prefix hidden state times frozen six output-embedding rows, FP32',
              'generation_used': False, 'vision_trainable': False}
    return model, processor, ids, report


def to_device(batch: Any) -> dict[str, Any]:
    import torch

    result = {name: value.to('cuda') for name, value in batch.items()}
    result['pixel_values'] = result['pixel_values'].to(torch.bfloat16)
    return result


def closed_logits(model: Any, inputs: dict[str, Any], ids: list[int]) -> Any:
    import torch
    from torch.nn import functional as functional

    base = model.get_base_model()
    result = base.model(**inputs, use_cache=False, return_dict=True)
    hidden = result.last_hidden_state[:, -1, :].float()
    indices = torch.tensor(ids, device=hidden.device)
    rows = base.get_output_embeddings().weight.index_select(0, indices).detach().float()
    return functional.linear(hidden, rows)


def balanced_closed_loss(logits: Any, labels: Any, weights: Any) -> Any:
    from torch.nn import functional as functional

    # reduction='mean' with class weights cancels the class weight at microbatch=1.
    individual = functional.cross_entropy(logits.float(), labels, reduction='none')
    return (individual * weights[labels]).mean()


def class_weights(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    counts = np.bincount(labels, minlength=6).astype('float32')
    assert np.all(counts > 0)
    prior = counts / counts.sum()
    return prior, 1 / (6 * prior)
