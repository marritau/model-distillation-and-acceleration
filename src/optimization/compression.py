from __future__ import annotations

import io

import torch
from torch import nn
from torch.nn.utils import prune


def quantize_for_cpu(model: nn.Module) -> nn.Module:
    """Quantize FFN linear layers dynamically and embeddings weight-only.

    SASRec stores most of its parameters in the item embedding. Applying only
    ``quantize_dynamic`` would therefore leave most weights in FP32. Embeddings
    use the float-qparams weight-only scheme supported by the CPU backend.
    """
    model = torch.ao.quantization.quantize_dynamic(
        model.eval(), {nn.Linear}, dtype=torch.qint8, inplace=False
    )
    model.item_embedding.qconfig = torch.ao.quantization.float_qparams_weight_only_qconfig
    model.position_embedding.qconfig = (
        torch.ao.quantization.float_qparams_weight_only_qconfig
    )
    torch.ao.quantization.prepare(model, inplace=True)
    torch.ao.quantization.convert(
        model,
        mapping={nn.Embedding: torch.ao.nn.quantized.Embedding},
        inplace=True,
    )
    return model


def prune_ffn_weights(model: nn.Module, amount: float) -> nn.Module:
    """Apply global magnitude pruning to FFN matrices and make it permanent."""
    if not 0.0 <= amount < 1.0:
        raise ValueError("Pruning amount must be in [0, 1)")
    targets = [
        (module, "weight")
        for module in model.modules()
        if type(module) is nn.Linear
    ]
    prune.global_unstructured(
        targets,
        pruning_method=prune.L1Unstructured,
        amount=amount,
    )
    for module, name in targets:
        prune.remove(module, name)
    return model


def serialized_state_size_mb(model: nn.Module) -> float:
    """Return the deployable state-dict size without creating an artifact."""
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.tell() / 1024**2


def weight_sparsity(model: nn.Module) -> float:
    weights = [parameter.detach() for parameter in model.parameters() if parameter.ndim > 1]
    zeros = sum(int(torch.count_nonzero(weight == 0)) for weight in weights)
    total = sum(weight.numel() for weight in weights)
    return zeros / total
