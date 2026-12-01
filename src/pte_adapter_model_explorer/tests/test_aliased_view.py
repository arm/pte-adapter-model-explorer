# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License v2.0
# See http://www.apache.org/licenses/LICENSE-2.0 for license information.

from pathlib import Path

from ..builder.builder import PteGraphBuilder

PTE = Path(__file__).parent / "fixtures_misc" / "quantized_view.pte"


def test_view_without_instruction_stays_connected():
    """
    quantize -> view -> dequantize, where the view is a memory-planned alias
    of the quantize output with no instruction of its own. The dequantize node
    must still be connected to the quantize node.
    """
    graph = PteGraphBuilder(PTE, {}).graph_collections[0].graphs[0]
    nodes = {n.id: n for n in graph.nodes}

    dequantize = nodes["forward_0_1"]
    assert [
        (e.sourceNodeId, e.sourceNodeOutputId, e.targetNodeInputId)
        for e in dequantize.incomingEdges
    ] == [("forward_0_0", "1", "7")]
    # The view is an input of the node, not one of its outputs.
    assert [m.id for m in dequantize.outputsMetadata] == ["8"]
    assert "7" in [m.id for m in dequantize.inputsMetadata]

    assert [e.sourceNodeId for e in nodes["GraphOutputs"].incomingEdges] == [
        "forward_0_1"
    ]
