<!--
SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
SPDX-License-Identifier: Apache-2.0
-->

# MobileNetV2 test data

The quantized fixtures preserve the exported graph and use synthetic
parameters for all 53 convolution and depthwise convolution layers.
Layer indices start at zero in graph order. For each tensor, use NumPy
2.4.6 `default_rng([42, layer_index, kind])` with the following settings.

| Tensor | Kind | Distribution |
| --- | --- | --- |
| Weight | 0 | Uniform integers from −32 to 32 inclusive, int8 |
| Bias | 1 | Uniform integers from −256 to 256 inclusive, int32 |
| Per-channel multiplier | 2 | Uniform integers from 2³⁰ to 2³¹ − 1 inclusive, int32 |

Shared SPIR-V multiplier constants use the first generated value for each
constant ID. The tensors are for graph inspection and have no accuracy
target.

The VGF, segmented VGF and Ethos-U fixtures share these parameters and
use a per-channel shift of 38. The VGF modules include one inline bias
vector as well as graph constants. Vela 5.0.0 compiled the synthetic TOSA
graphs for Ethos-U55-128 using the configuration in the PTE compile specs.
The split graph follows descending numeric TOSA tag order.

For XNNPACK, each named segment uses
`default_rng([42, segment_index // 2, segment_index % 2])`, with indices
starting at zero in named data order. Draw normal values with mean 0 and
standard deviation 0.02, cast to little-endian float32 and update both
references to the SHA-256 digest of the segment.

When changing these fixtures, refresh any tensor previews in the expected
JSON files, including the compressed VGF delegate snapshot.
