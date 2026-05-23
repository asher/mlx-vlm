import math
from typing import Union

import mlx.core as mx
import mlx.nn as nn


class LoRaLayer(nn.Module):
    def __init__(
        self,
        linear: Union[nn.Linear, nn.QuantizedLinear],
        rank: int,
        alpha: float = 0.1,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.original_layer = linear

        self.dropout = nn.Dropout(p=dropout)

        output_dims, input_dims = linear.weight.shape
        if isinstance(linear, nn.QuantizedLinear):
            if getattr(linear, "kquant_type", ""):
                from mlx_lm.kquant_layers import CODEC_GEOMETRY

                _, _, bpb, wpb = CODEC_GEOMETRY[linear.kquant_type]
                input_dims = input_dims * wpb // bpb
            else:
                input_dims *= 32 // linear.bits

        std_dev = 1 / math.sqrt(rank)

        self.A = mx.random.uniform(
            low=-std_dev,
            high=std_dev,
            shape=(input_dims, rank),
        )
        self.B = mx.zeros((rank, output_dims))
        self.scale = alpha / rank

    def __call__(self, x):
        y = self.original_layer(x)
        lora_update = (self.dropout(x) @ self.A) @ self.B
        return y + (self.scale * lora_update).astype(x.dtype)


def replace_lora_with_linear(model):
    for i, layer in enumerate(model.layers):
        if isinstance(layer, LoRaLayer):
            orig = layer.original_layer

            if isinstance(orig, nn.QuantizedLinear):
                weight = mx.dequantize(
                    orig.weight,
                    orig.scales,
                    getattr(orig, "biases", None),
                    group_size=orig.group_size,
                    bits=orig.bits,
                    mode=getattr(orig, "mode", "affine"),
                    kquant_type=getattr(orig, "kquant_type", ""),
                )
            else:
                weight = orig.weight

            lora_update = layer.scale * (layer.A @ layer.B)
            updated_weight = weight + lora_update

            use_bias = orig.bias is not None
            new_linear_layer = nn.Linear(
                updated_weight.shape[1], updated_weight.shape[0], bias=use_bias
            )
            new_linear_layer.weight = updated_weight
            if use_bias:
                new_linear_layer.bias = orig.bias

            if isinstance(orig, nn.QuantizedLinear):
                new_linear_layer = nn.QuantizedLinear.from_linear(
                    new_linear_layer,
                    orig.group_size,
                    orig.bits,
                    mode=getattr(orig, "mode", "affine"),
                    kquant_type=getattr(orig, "kquant_type", ""),
                )

            model.layers[i] = new_linear_layer
