# SPDX-FileCopyrightText: Copyright 2025 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License v2.0
# See http://www.apache.org/licenses/LICENSE-2.0 for license information.

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from model_explorer import graph_builder as gb

from ..executorch_flatbuffer import (
    EValueT,
    InstructionArguments,
    InstructionT,
    TensorT,
)
from .metadata import metadata_for_evalue
from .util import (
    dict_to_key_value_list,
    enum_name,
    get_from_optional_listT,
    is_tensor_output_candidate,
    safe_decode,
    to_int_list,
)


@dataclass
class MetadataContext:
    metadata_cache: Dict[int, List[gb.KeyValue]]
    tensor_producers: Dict[int, str]
    outputs_seen: Set[int]
    # Tensors that have no producing instruction of their own but share memory
    # with an already produced tensor (e.g. views): evalue index -> source index.
    aliases: Dict[int, int] = field(default_factory=dict)
    # Memory allocation key -> index of the latest tensor produced there.
    allocations: Dict[Tuple[int, int, int], int] = field(default_factory=dict)


def get_instruction_attributes(instruction: InstructionT) -> List[gb.KeyValue]:
    instr_type = instruction.instrArgsType
    instr_name = enum_name(InstructionArguments, instr_type)

    attrs = [gb.KeyValue(key="Instruction Type", value=instr_name)]

    attributes = instruction.instrArgs.__dict__
    attributes["instrArgsType"] = safe_decode(instr_type)
    parsed_attrs = dict_to_key_value_list(attributes)

    for parsed_attr in parsed_attrs:
        attrs.append(parsed_attr)

    return attrs


def get_allocation_key(
    evalue: Optional[EValueT],
) -> Optional[Tuple[int, int, int]]:
    """Returns the memory location of a tensor evalue, if it was memory planned."""
    tensor = getattr(evalue, "val", None)
    if not isinstance(tensor, TensorT) or tensor.allocationInfo is None:
        return None
    info = tensor.allocationInfo
    return (
        int(info.memoryId),
        int(info.memoryOffsetLow),
        int(info.memoryOffsetHigh),
    )


def register_tensor_producer(
    evalue: EValueT,
    evalue_idx: int,
    node_id: str,
    metadata_ctx: MetadataContext,
) -> None:
    metadata_ctx.tensor_producers[evalue_idx] = node_id
    key = get_allocation_key(evalue)
    if key is not None:
        metadata_ctx.allocations[key] = evalue_idx


def resolve_aliased_inputs(
    instruction: InstructionT,
    evalues: Optional[List[EValueT]],
    metadata_ctx: MetadataContext,
) -> None:
    """
    Memory-planned views (e.g. a view_copy rejected by a delegate partitioner)
    have no instruction producing them: they share memory with their source
    tensor. Link such inputs of a kernel call to the source tensor so the graph
    stays connected. Trailing tensor arguments of a kernel call are its outputs
    and are skipped.
    """
    if instruction.instrArgsType != InstructionArguments.KernelCall:
        return
    arg_indices = get_instruction_evalue_indices(instruction)
    end = len(arg_indices)
    while end > 0 and is_tensor_output_candidate(
        get_from_optional_listT(evalues, arg_indices[end - 1])
    ):
        end -= 1
    for idx in arg_indices[:end]:
        evalue = get_from_optional_listT(evalues, idx)
        if idx in metadata_ctx.tensor_producers or not (
            is_tensor_output_candidate(evalue)
        ):
            continue
        key = get_allocation_key(evalue)
        source = metadata_ctx.allocations.get(key) if key else None
        if source is not None and source != idx:
            metadata_ctx.aliases[idx] = source
            metadata_ctx.tensor_producers[idx] = metadata_ctx.tensor_producers[
                source
            ]


def get_output_metadata(
    node_id: str,
    evalues: List[EValueT],
    evalue_indices: List[int],
    metadata_ctx: MetadataContext,
) -> List[gb.MetadataItem]:
    output_metadata: List[gb.MetadataItem] = []

    for evalue, evalue_idx in zip(evalues, evalue_indices, strict=False):
        if (
            is_tensor_output_candidate(evalue)
            and evalue_idx not in metadata_ctx.tensor_producers
            and evalue_idx not in metadata_ctx.outputs_seen
        ):
            metadata_item = metadata_for_evalue(
                evalue, evalue_idx, metadata_ctx.metadata_cache
            )
            output_metadata.append(metadata_item)
            register_tensor_producer(evalue, evalue_idx, node_id, metadata_ctx)
            metadata_ctx.outputs_seen.add(evalue_idx)

    return output_metadata


def get_input_metadata(
    evalues: List[EValueT],
    evalue_indices: List[int],
    metadata_ctx: MetadataContext,
):
    inputs_metadata: List[gb.MetadataItem] = []

    for evalue, evalue_idx in zip(evalues, evalue_indices, strict=False):
        if evalue_idx in metadata_ctx.outputs_seen:
            continue
        if (
            not is_tensor_output_candidate(evalue)
            or evalue_idx in metadata_ctx.tensor_producers
        ):
            metadata_item = metadata_for_evalue(
                evalue, evalue_idx, metadata_ctx.metadata_cache
            )
            inputs_metadata.append(metadata_item)

    return inputs_metadata


def get_incoming_edges(
    evalues: List[EValueT],
    evalue_indices: List[int],
    metadata_ctx: MetadataContext,
):
    incoming_edges: List[gb.IncomingEdge] = []
    for evalue, evalue_idx in zip(evalues, evalue_indices, strict=False):
        if evalue_idx in metadata_ctx.outputs_seen:
            continue
        if (
            not is_tensor_output_candidate(evalue)
            or evalue_idx in metadata_ctx.tensor_producers
        ):
            producer = metadata_ctx.tensor_producers.get(evalue_idx)
            if producer:
                incoming_edges.append(
                    gb.IncomingEdge(
                        sourceNodeId=producer,
                        sourceNodeOutputId=str(
                            metadata_ctx.aliases.get(evalue_idx, evalue_idx)
                        ),
                        targetNodeInputId=str(evalue_idx),
                    )
                )

    return incoming_edges


def get_filtered_instruction_evalues_and_indices(
    evalues: Optional[List[EValueT]], evalue_indices: List[int]
) -> Tuple[List[EValueT], List[int]]:
    """
    Filters out:
    1. None indices from evalue_indices.
    2. Evalues that are None based on the filtered indices.
    Returns a tuple of the filtered evalues and their indices."""
    evalue_indices = [
        evalue_index
        for evalue_index in evalue_indices
        if evalue_index is not None
    ]
    evalue_indices = list(
        filter(
            lambda idx: get_from_optional_listT(evalues, idx) is not None,
            evalue_indices,
        )
    )
    # Type ignore is needed here because mypy cannot infer that the filter above ensures evalue is not None
    evalues_filtered: List[EValueT] = [
        get_from_optional_listT(evalues, evalue_idx)
        for evalue_idx in evalue_indices
    ]  # type: ignore

    return evalues_filtered, evalue_indices


def get_instruction_evalue_indices(instruction: InstructionT) -> List[int]:
    args = instruction.instrArgs
    instr_type = instruction.instrArgsType

    ret = []

    if args is None:
        return ret

    if (
        instr_type == InstructionArguments.KernelCall
        or instr_type == InstructionArguments.DelegateCall
    ):
        ret = to_int_list(getattr(args, "args", []))
    if instr_type == InstructionArguments.MoveCall:
        ret = [getattr(args, "moveFrom", 0), getattr(args, "moveTo", 0)]
    if instr_type == InstructionArguments.JumpFalseCall:
        ret = [getattr(args, "condValueIndex", 0)]
    if instr_type == InstructionArguments.FreeCall:
        ret = [getattr(args, "valueIndex", 0)]

    return ret
