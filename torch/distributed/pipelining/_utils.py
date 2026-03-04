# mypy: allow-untyped-defs
# Copyright (c) Meta Platforms, Inc. and affiliates

import logging
import warnings
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Union

import torch
from torch import fx
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.placement_types import Placement


logger = logging.getLogger(__name__)


class InferenceMode(Enum):
    """
    Enum representing the metadata inference mode for PipelineStage.

    Modes:
        STATIC_PLAIN_TENSOR: User provided input_args and output_args with no DTensors.
            Gradient metadata is inferred from tensor shapes. input_grads/output_grads
            are ignored if provided.

        STATIC_DTENSOR: User provided all 4 args (input_args, output_args, input_grads,
            output_grads) with DTensors present. Full static metadata extraction.

        DEFERRED: User provided input_args and output_args with DTensors, but missing
            input_grads or output_grads. Forward metadata is extracted statically,
            backward metadata is deferred to runtime based on has_backward flag.

        DYNAMIC: User did not provide input_args and output_args (or only one of them).
            Full runtime metadata inference required.
    """

    STATIC_PLAIN_TENSOR = "static_plain_tensor"
    STATIC_DTENSOR = "static_dtensor"
    DEFERRED = "deferred"
    DYNAMIC = "dynamic"


# ============================================================================
# Exception classes
# ============================================================================


class PipeliningShapeError(RuntimeError):
    """Shape mismatch between configured and runtime values."""


class PipeliningDTensorError(RuntimeError):
    """DTensor metadata mismatch between configured and runtime values."""


# ============================================================================
# Metadata dataclasses
# ============================================================================


@dataclass(frozen=True)
class _TensorMeta:
    """
    Metadata for plain tensors (non-DTensor).

    This dataclass captures the essential properties of a tensor needed for
    pipeline stage metadata inference and gradient shape inference.

    Attributes:
        shape: The shape of the tensor.
        stride: The stride of the tensor.
        dtype: The data type of the tensor.
        requires_grad: Whether the tensor requires gradient computation.
    """

    shape: torch.Size
    stride: tuple[int, ...]
    dtype: torch.dtype
    requires_grad: bool

    @staticmethod
    def from_tensor(tensor: torch.Tensor) -> "_TensorMeta":
        """Extract metadata from a plain tensor."""
        if isinstance(tensor, DTensor):
            raise TypeError(
                "Expected plain tensor, got DTensor. Use _DTensorMeta.from_dtensor instead."
            )
        return _TensorMeta(
            shape=tensor.shape,
            stride=tensor.stride(),
            dtype=tensor.dtype,
            requires_grad=tensor.requires_grad,
        )


@dataclass(frozen=True)
class _DTensorMeta:
    """
    Metadata needed to reconstruct a DTensor from a local tensor.

    This dataclass captures all information required to reconstruct a DTensor
    on a receiving pipeline stage, including mesh identification for multi-mesh
    scenarios where different DTensors may live on different submeshes within
    a mesh universe.

    This dataclass is frozen (immutable) and contains only serializable fields.
    The actual DeviceMesh object is NOT stored here because it cannot be
    serialized for P2P transmission. Instead, the mesh is cached separately
    in PipelineStage._mesh_cache and looked up using (mesh_dim_names, mesh_shape)
    as the cache key via _get_mesh_for_dtensor_meta().
    """

    # Global tensor properties
    global_shape: torch.Size
    global_stride: tuple[int, ...]
    dtype: torch.dtype
    requires_grad: bool

    # DTensor distribution properties
    placements: tuple[Placement, ...]  # e.g., (Shard(0), Replicate())

    # Mesh identification - used to look up the correct DeviceMesh from cache
    mesh_dim_names: tuple[str, ...]  # e.g., ("tp",) or ("dp", "tp")
    mesh_shape: tuple[int, ...]  # e.g., (4,) or (2, 4) - required for cache key

    @staticmethod
    def from_dtensor(dtensor: DTensor) -> "_DTensorMeta":
        """Extract metadata from a DTensor for P2P transmission."""
        spec = dtensor._spec
        device_mesh = dtensor.device_mesh

        return _DTensorMeta(
            global_shape=spec.shape,
            global_stride=spec.stride,
            dtype=dtensor.dtype,
            requires_grad=dtensor.requires_grad,
            placements=spec.placements,
            mesh_dim_names=tuple(device_mesh.mesh_dim_names)
            if device_mesh.mesh_dim_names
            else (),
            mesh_shape=tuple(device_mesh.mesh.shape),
        )


# Type alias for tensor metadata (either plain tensor or DTensor)
TensorMeta = Union[_TensorMeta, _DTensorMeta]


@dataclass(frozen=True)
class _StageGradMeta:
    """
    Metadata about stage gradients, transmitted during backward metadata inference.

    This is used in the two-phase metadata inference for V-schedules where:
    - Phase 1 (forward): Stages 0 → N transmit forward activation metadata
    - Phase 2 (backward): Stages N → 0 transmit gradient metadata

    The gradient metadata allows receiving stages to properly reconstruct
    DTensor gradients with the correct placements (which may differ from
    forward activation placements, e.g., Replicate → Partial).

    For same-rank stages in V-schedules, this metadata is passed directly
    between stages. For cross-rank stages, it is transmitted via P2P.
    """

    # Gradients of inputs (to be sent to previous stage)
    input_grad_metas: tuple[Optional[TensorMeta], ...]
    # Gradients of outputs (what this stage receives from next stage)
    output_grad_metas: tuple[Optional[TensorMeta], ...]


# ============================================================================
# Utility functions
# ============================================================================


def flatten_args_detach(args):
    """
    Flatten the args into a list form and detach the tensors from computational graph.
    """
    flat_detached_args = []

    def extract_tensor_args(a):
        nonlocal flat_detached_args
        if isinstance(a, torch.Tensor):
            val = a.detach().requires_grad_(a.requires_grad)
            flat_detached_args.append(val)
            return val
        else:
            flat_detached_args.append(a)
            return a

    new_args = fx.node.map_aggregate(
        args,
        extract_tensor_args,
    )

    return new_args, flat_detached_args


def flatten_args(args):
    """
    Flatten the args into a list form.
    """
    flat_args = []

    def extract_tensor_args(a):
        nonlocal flat_args
        flat_args.append(a)
        return a

    fx.node.map_aggregate(
        args,
        extract_tensor_args,
    )

    return flat_args


def generate_stage_to_rank_mapping(
    pp_size: int, num_stages: int, style: str = "loop"
) -> dict[int, int]:
    """
    Compute the stage id to rank mapping for either a looped or V-style schedule.

    Most commonly num_stages == pp_size * 2, but this function can be used to
    compute the mapping for any number of stages per rank.
    """
    mapping = {}
    if style == "loop":
        for stage_index in range(num_stages):
            mapping[stage_index] = stage_index % pp_size
    elif style == "v":
        if num_stages % pp_size != 0:
            raise ValueError(
                f"num_stages {num_stages} must be evenly divisible by pp_size {pp_size} for V schedules"
            )

        rank_index = 0
        for stage_index in range(num_stages):
            mapping[stage_index] = rank_index
            # dont change rank if we are on the border (to keep v shape)
            if (stage_index + 1) % pp_size == 0:
                continue
            if (stage_index // pp_size) % 2 == 0:
                rank_index += 1
            else:
                rank_index -= 1
    else:
        raise ValueError(f"Style {style} is not supported.")
    return mapping


def generate_rank_to_stage_mapping(
    pp_size: int, num_stages: int, style: str = "loop"
) -> dict[int, list[int]]:
    """
    Compute the rank to stage id mapping for either a looped or V-style schedule.

    This function inverts the stage_to_rank_mapping to get which stages are assigned to each rank.

    Returns a dictionary mapping rank -> list of stage indices assigned to that rank.
    """
    stage_to_rank = generate_stage_to_rank_mapping(pp_size, num_stages, style)

    # Invert the mapping: rank -> list of stages
    rank_to_stages: dict[int, list[int]] = {}
    for stage_id, rank in stage_to_rank.items():
        if rank not in rank_to_stages:
            rank_to_stages[rank] = []
        rank_to_stages[rank].append(stage_id)

    # Sort the stage lists for each rank to ensure consistent ordering
    for stages in rank_to_stages.values():
        stages.sort()

    return rank_to_stages


@dataclass
class PipeInfo:
    """
    Captures information for a pipeline (`Pipe` object).
    """

    graph: fx.Graph
    num_stages: int
    has_loss_and_backward: bool


# ============================================================================
# Metadata extraction helpers
# ============================================================================


def extract_tensor_meta(tensor: torch.Tensor) -> TensorMeta:
    """
    Extract metadata from a tensor (either plain tensor or DTensor).

    Args:
        tensor: The tensor to extract metadata from.

    Returns:
        _TensorMeta for plain tensors, _DTensorMeta for DTensors.
    """
    if isinstance(tensor, DTensor):
        return _DTensorMeta.from_dtensor(tensor)
    else:
        return _TensorMeta.from_tensor(tensor)


def has_any_dtensor(args: tuple[torch.Tensor | None, ...]) -> bool:
    """
    Check if any tensor in the tuple is a DTensor.

    Args:
        args: Tuple of tensors (can include None).

    Returns:
        True if any tensor is a DTensor.
    """
    return any(isinstance(arg, DTensor) for arg in args if arg is not None)


def extract_mesh_cache_entries(
    tensors: tuple[torch.Tensor | None, ...],
) -> dict[tuple[tuple[str, ...], tuple[int, ...]], DeviceMesh]:
    """
    Extract mesh cache entries from tensors containing DTensors.

    This function extracts DeviceMesh objects from DTensors and returns them
    as a dictionary keyed by (mesh_dim_names, mesh_shape). This enables mesh
    lookup without requiring a get_mesh callback when using static mode.

    Args:
        tensors: Tuple of tensors, which may include DTensors, plain tensors, or None.

    Returns:
        Dictionary mapping (mesh_dim_names, mesh_shape) to DeviceMesh.
    """
    cache_entries: dict[tuple[tuple[str, ...], tuple[int, ...]], DeviceMesh] = {}
    for tensor in tensors:
        if isinstance(tensor, DTensor):
            mesh = tensor.device_mesh
            dim_names = tuple(mesh.mesh_dim_names) if mesh.mesh_dim_names else ()
            mesh_shape = tuple(mesh.mesh.shape)
            cache_key = (dim_names, mesh_shape)
            if cache_key not in cache_entries:
                cache_entries[cache_key] = mesh
    return cache_entries


def normalize_to_tuple(
    args: torch.Tensor | tuple[torch.Tensor, ...] | None,
) -> tuple[torch.Tensor, ...] | None:
    """
    Normalize input args to a tuple.

    Args:
        args: A single tensor, tuple of tensors, or None.

    Returns:
        Tuple of tensors, or None if input is None.
    """
    if args is None:
        return None
    if isinstance(args, (torch.Tensor, DTensor)):
        return (args,)
    return args


# ============================================================================
# Validation functions
# ============================================================================


def validate_tensor_meta(
    desc: str,
    expected: torch.Tensor,
    actual: torch.Tensor,
) -> None:
    """
    Validate that actual tensor metadata matches expected tensor metadata.

    This is used for runtime validation of tensor shapes, dtypes, and strides.
    For DTensors, compares local tensor properties since that's what is communicated.

    Args:
        desc: Description for error messages.
        expected: Expected tensor (used as reference for shape/dtype/stride).
        actual: Actual tensor to validate.

    Raises:
        PipeliningShapeError: If shape, dtype, or stride doesn't match.
    """
    # For DTensors, compare local shapes since that's what's communicated
    if isinstance(actual, DTensor):
        actual_local = actual.to_local()
    else:
        actual_local = actual

    if expected.shape != actual_local.shape:
        raise PipeliningShapeError(
            f"{desc} has a shape mismatch: expected {expected.shape} actual {actual_local.shape}"
        )
    if expected.dtype != actual_local.dtype:
        raise PipeliningShapeError(
            f"{desc} has a dtype mismatch: expected {expected.dtype} actual {actual_local.dtype}"
        )
    if expected.stride() != actual_local.stride():
        raise PipeliningShapeError(
            f"{desc} has a stride mismatch: expected {expected.stride()} actual {actual_local.stride()}"
        )


def validate_tensors_metadata(
    desc: str,
    expected_tensors: list[torch.Tensor] | tuple[torch.Tensor, ...],
    actual_tensors: list[torch.Tensor] | tuple[torch.Tensor, ...],
) -> None:
    """
    Validate that a collection of actual tensors match expected tensor metadata.

    Args:
        desc: Description for error messages.
        expected_tensors: Expected tensors (used as reference).
        actual_tensors: Actual tensors to validate.

    Raises:
        PipeliningShapeError: If lengths don't match or any tensor metadata mismatches.
    """
    if len(expected_tensors) != len(actual_tensors):
        raise PipeliningShapeError(
            f"{desc}: Number of values ({len(actual_tensors)}) does not match expected number ({len(expected_tensors)})"
        )
    for i in range(len(expected_tensors)):
        validate_tensor_meta(
            f"{desc}: value {i}", expected_tensors[i], actual_tensors[i]
        )


def validate_dtensor_metadata(
    desc: str,
    expected: _DTensorMeta,
    actual: DTensor,
) -> None:
    """
    Validate that a DTensor matches expected DTensor metadata.

    This performs strict validation and raises an error on mismatch.
    Used for runtime validation of reconstructed DTensors.

    Args:
        desc: Description for error messages.
        expected: Expected DTensor metadata.
        actual: Actual DTensor to validate.

    Raises:
        PipeliningDTensorError: If the DTensor doesn't match expected metadata.
    """
    if not isinstance(actual, DTensor):
        raise PipeliningDTensorError(f"{desc}: expected DTensor, got {type(actual)}")

    actual_meta = _DTensorMeta.from_dtensor(actual)

    if expected.global_shape != actual_meta.global_shape:
        raise PipeliningDTensorError(
            f"{desc} has a global shape mismatch: "
            f"expected {expected.global_shape} actual {actual_meta.global_shape}"
        )

    if expected.placements != actual_meta.placements:
        raise PipeliningDTensorError(
            f"{desc} has a placements mismatch: "
            f"expected {expected.placements} actual {actual_meta.placements}"
        )


def compare_dtensor_metadata(
    desc: str,
    expected: _DTensorMeta,
    actual: _DTensorMeta,
    warn_on_mismatch: bool = True,
) -> bool:
    """
    Compare two DTensor metadata objects for exact equivalence.

    This is used to compare static metadata against dynamically inferred metadata.
    Unlike validate_dtensor_metadata, this compares metadata-to-metadata (not metadata-to-tensor),
    and can optionally warn instead of raising errors.

    Args:
        desc: Description for warning/error messages.
        expected: Expected DTensor metadata.
        actual: Actual DTensor metadata to compare.
        warn_on_mismatch: If True, issue a warning on mismatch. If False, silently return False.

    Returns:
        True if metadata matches exactly, False otherwise.
    """
    mismatches = []

    if expected.global_shape != actual.global_shape:
        mismatches.append(
            f"global_shape: expected {expected.global_shape}, got {actual.global_shape}"
        )

    if expected.global_stride != actual.global_stride:
        mismatches.append(
            f"global_stride: expected {expected.global_stride}, got {actual.global_stride}"
        )

    if expected.dtype != actual.dtype:
        mismatches.append(f"dtype: expected {expected.dtype}, got {actual.dtype}")

    if expected.placements != actual.placements:
        mismatches.append(
            f"placements: expected {expected.placements}, got {actual.placements}"
        )

    if expected.mesh_dim_names != actual.mesh_dim_names:
        mismatches.append(
            f"mesh_dim_names: expected {expected.mesh_dim_names}, got {actual.mesh_dim_names}"
        )

    if mismatches:
        if warn_on_mismatch:
            mismatch_str = "; ".join(mismatches)
            warnings.warn(
                f"{desc}: DTensor metadata mismatch. {mismatch_str}. "
                f"Using dynamically inferred metadata instead.",
                UserWarning,
            )
        return False

    return True


def compare_tensor_metadata(
    desc: str,
    expected: TensorMeta,
    actual: TensorMeta,
    warn_on_mismatch: bool = True,
) -> bool:
    """
    Compare two tensor metadata objects for exact equivalence.

    This is used to compare static metadata against dynamically inferred metadata.
    Handles both _TensorMeta (plain tensors) and _DTensorMeta.

    Args:
        desc: Description for warning/error messages.
        expected: Expected tensor metadata.
        actual: Actual tensor metadata to compare.
        warn_on_mismatch: If True, issue a warning on mismatch. If False, silently return False.

    Returns:
        True if metadata matches exactly, False otherwise.
    """
    # Check type consistency
    if type(expected) is not type(actual):
        if warn_on_mismatch:
            warnings.warn(
                f"{desc}: Metadata type mismatch. Expected {type(expected).__name__}, "
                f"got {type(actual).__name__}. Using dynamically inferred metadata instead.",
                UserWarning,
            )
        return False

    # Both are _DTensorMeta
    if isinstance(expected, _DTensorMeta) and isinstance(actual, _DTensorMeta):
        return compare_dtensor_metadata(desc, expected, actual, warn_on_mismatch)

    # Both are _TensorMeta
    if isinstance(expected, _TensorMeta) and isinstance(actual, _TensorMeta):
        mismatches = []

        if expected.shape != actual.shape:
            mismatches.append(f"shape: expected {expected.shape}, got {actual.shape}")

        if expected.stride != actual.stride:
            mismatches.append(
                f"stride: expected {expected.stride}, got {actual.stride}"
            )

        if expected.dtype != actual.dtype:
            mismatches.append(f"dtype: expected {expected.dtype}, got {actual.dtype}")

        if mismatches:
            if warn_on_mismatch:
                mismatch_str = "; ".join(mismatches)
                warnings.warn(
                    f"{desc}: Tensor metadata mismatch. {mismatch_str}. "
                    f"Using dynamically inferred metadata instead.",
                    UserWarning,
                )
            return False

        return True

    # Shouldn't reach here due to type check above
    return False


def validate_static_dtensor_grad_correspondence(
    stage_index: int,
    args_name: str,
    grads_name: str,
    args: tuple[torch.Tensor, ...],
    grads: tuple[torch.Tensor | None, ...],
) -> None:
    """
    Validate DTensor↔grad correspondence for static mode.

    For each DTensor in args with requires_grad=True, the corresponding grad
    must also be a DTensor. For non-DTensor args or args with requires_grad=False,
    the corresponding grad can be None or a plain tensor.

    Args:
        stage_index: The stage index for error messages.
        args_name: Name of the args tuple (e.g., "input_args", "output_args").
        grads_name: Name of the grads tuple (e.g., "input_grads", "output_grads").
        args: Tuple of forward tensors.
        grads: Tuple of gradient tensors (can include None).

    Raises:
        ValueError: If tuple lengths don't match or DTensor↔grad correspondence fails.
    """
    if len(args) != len(grads):
        raise ValueError(
            f"Stage {stage_index}: {grads_name} length ({len(grads)}) does not match "
            f"{args_name} length ({len(args)}). Each forward tensor must have a "
            f"corresponding gradient entry (use None for tensors that don't require grad)."
        )

    for i, (arg, grad) in enumerate(zip(args, grads, strict=True)):
        if isinstance(arg, DTensor) and arg.requires_grad:
            if grad is None:
                raise ValueError(
                    f"Stage {stage_index}: {args_name}[{i}] is a DTensor with requires_grad=True, "
                    f"but {grads_name}[{i}] is None. For DTensors requiring grad, "
                    f"provide a DTensor gradient with the expected placement."
                )
            if not isinstance(grad, DTensor):
                raise ValueError(
                    f"Stage {stage_index}: {args_name}[{i}] is a DTensor with requires_grad=True, "
                    f"but {grads_name}[{i}] is {type(grad).__name__}, expected DTensor. "
                    f"DTensor gradients may have different placements than forward tensors."
                )


# ============================================================================
# Mode determination
# ============================================================================


def determine_inference_mode(
    stage_index: int,
    input_args: tuple[torch.Tensor, ...] | None,
    output_args: tuple[torch.Tensor, ...] | None,
    input_grads: tuple[torch.Tensor | None, ...] | None,
    output_grads: tuple[torch.Tensor | None, ...] | None,
) -> InferenceMode:
    """
    Determine the metadata inference mode based on provided arguments.

    This implements the decision tree:
    1. Neither input_args nor output_args provided → DYNAMIC
    2. Only one of input_args/output_args provided → warn, DYNAMIC
    3. Both provided, no DTensors → STATIC_PLAIN_TENSOR
    4. Both provided, DTensors present, all 4 args provided → validate, STATIC_DTENSOR
    5. Both provided, DTensors present, grads missing → warn, DEFERRED

    Args:
        stage_index: The stage index for error/warning messages.
        input_args: Normalized input args tuple (or None).
        output_args: Normalized output args tuple (or None).
        input_grads: Normalized input grads tuple (or None).
        output_grads: Normalized output grads tuple (or None).

    Returns:
        The determined InferenceMode.
    """
    # Case 1: Neither provided
    if input_args is None and output_args is None:
        return InferenceMode.DYNAMIC

    # Case 2: Only one provided
    if input_args is None or output_args is None:
        warnings.warn(
            f"Stage {stage_index}: Only {'output_args' if input_args is None else 'input_args'} "
            f"provided, not both. Falling back to dynamic metadata inference. "
            f"For static mode, provide both input_args and output_args.",
            FutureWarning,
        )
        return InferenceMode.DYNAMIC

    # Both input_args and output_args provided
    # Check for DTensors
    has_dtensor_in_inputs = has_any_dtensor(input_args)
    has_dtensor_in_outputs = has_any_dtensor(output_args)
    has_dtensors = has_dtensor_in_inputs or has_dtensor_in_outputs

    # Case 3: No DTensors → STATIC_PLAIN_TENSOR
    if not has_dtensors:
        if input_grads is not None or output_grads is not None:
            warnings.warn(
                f"Stage {stage_index}: input_grads/output_grads provided but no DTensors "
                f"in input_args/output_args. Gradient metadata will be inferred from "
                f"tensor shapes; provided grads will be ignored.",
                UserWarning,
            )
        return InferenceMode.STATIC_PLAIN_TENSOR

    # DTensors present - check if all 4 args provided
    # Case 4: All 4 provided → STATIC_DTENSOR (validation happens separately)
    if input_grads is not None and output_grads is not None:
        return InferenceMode.STATIC_DTENSOR

    # Case 5: DTensors but missing grads → DEFERRED
    missing = []
    if input_grads is None:
        missing.append("input_grads")
    if output_grads is None:
        missing.append("output_grads")

    warnings.warn(
        f"Stage {stage_index}: DTensors detected in input_args/output_args but "
        f"{', '.join(missing)} not provided. Falling back to deferred metadata inference. "
        f"For full static DTensor mode, provide all four: input_args, output_args, "
        f"input_grads, output_grads (use tuple of Nones if no gradients required).",
        FutureWarning,
    )
    return InferenceMode.DEFERRED
