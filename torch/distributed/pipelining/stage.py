# mypy: allow-untyped-defs
# Copyright (c) Meta Platforms, Inc. and affiliates
import logging
import operator
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast, Optional, Union

import torch
import torch.distributed as dist
import torch.fx as fx
import torch.nn as nn
from torch._subclasses.fake_tensor import FakeTensor
from torch.distributed._composable.replicate_with_fsdp import replicate, ReplicateModule
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule, fully_shard
from torch.distributed.tensor import DTensor
from torch.fx.node import Argument, map_aggregate
from torch.nn.parallel import DistributedDataParallel

from ._backward import stage_backward, stage_backward_input, stage_backward_weight
from ._debug import map_debug_info
from ._utils import (
    _DTensorMeta,
    _StageGradMeta,
    _TensorMeta,
    compare_tensor_metadata,
    determine_inference_mode,
    extract_mesh_cache_entries,
    extract_tensor_meta,
    flatten_args,
    has_any_dtensor,
    InferenceMode,
    normalize_to_tuple,
    PipeInfo,
    PipeliningDTensorError,
    PipeliningShapeError,
    TensorMeta,
    validate_dtensor_metadata,
    validate_static_dtensor_grad_correspondence,
    validate_tensors_metadata,
)


__all__ = [
    "PipelineStage",
    "build_stage",
]

logger = logging.getLogger(__name__)


def _normalize_model_output_as_tuple(output: Any) -> tuple[Any]:
    """[Note: pipeline model output type]

    The output of the model passed to pipelining can be any type, controlled by the user.

    However, there are 2 API surfaces that complicate this.
    (1) the outputs of intermediate stages are passed via Send/Recv ops to subsequent stages. The implicit assumption
    is that each element of the outputs is a tensor.  Otherwise, Send/Recv would not be supported.  The exception
    is the last layer of the model, which can output anything any which won't be communicated via Send/Recv.
    (2) the outputs of the last layer of the model are returned to the user, or, passed to the loss function.
    The loss function can be written in any way, such that its inputs match the outputs of the model.

    It would be convenient if we could strictly type the output signature of the pipeline stage wrapping the model,
    but we do not want to impose an unnecessary constraint on user provided models.

    Currently, we let user provided models return either a Tensor or a tuple of Tensors from each stage. Due to
    torch.export tracing, compiled models may also return a list instead of a Tuple, which we will normalize back to a
    tuple for consistency.

    TODO: should we be stricter about asserting that stage modules (intermediate and output) all return only Tensor
    values?
    """
    if type(output) is list:
        # HACK: this is a hacky workaround for the fact that export creates
        # output in list format
        output = tuple(output)

    # Unify output form to tuple for easy correspondence with
    # `act_send_info`
    output_tuple = output if type(output) is tuple else (output,)
    return output_tuple


class _RootArgPlaceholder:
    """
    Placeholder for model-level inputs.
    """

    def __init__(self, value: torch.Tensor) -> None:
        """Initialize with a tensor value and extract its meta tensor."""
        self.meta = self._maybe_get_local_tensor(value)

    def _maybe_get_local_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        """Get local tensor from DTensor, or return tensor if already local."""
        if isinstance(tensor, DTensor):
            # For DTensors, store LOCAL shape since that's what's communicated
            return tensor.to_local().to("meta")
        else:
            return tensor.to("meta")


class _RecvInfo:
    """
    Represents a stage input.
    """

    def __init__(
        self,
        input_name: str,
        source: int,
        buffer: torch.Tensor,
        tensor_meta: Optional[TensorMeta] = None,
    ):
        # Name of this input
        self.input_name = input_name
        # Stage index of the source of this input
        self.source = source
        # Buffer to receive the input into.
        self.buffer = buffer
        # Tensor metadata for reconstruction (None for plain tensors without DTensor)
        self.tensor_meta = tensor_meta

    def __repr__(self):
        meta_info = (
            f", has_meta={self.tensor_meta is not None}" if self.tensor_meta else ""
        )
        return f"_RecvInfo(input={self.input_name}, source={self.source}, shape={self.buffer.size()}{meta_info})"


# An input can be either a received activation or a model input
InputInfo = Union[_RecvInfo, _RootArgPlaceholder]


@dataclass
class _StageOutputMeta:
    """
    Metadata about stage outputs, transmitted during metadata inference.
    """

    meta_tensors: tuple[torch.Tensor, ...]  # Example tensors for shape/dtype reference
    metadata: tuple[
        TensorMeta | None, ...
    ]  # Per-output tensor metadata (DTensor or plain)


def _make_tensor_from_meta(
    example: torch.Tensor | FakeTensor,
    device: torch.device,
) -> torch.Tensor:
    """
    Create a real tensor from a tensor.
    """
    return torch.empty(
        example.size(),
        dtype=example.dtype,
        layout=example.layout,
        device=device,
    )


class _PipelineStageBase(ABC):
    """
    Base class for pipeline stages.
    Defines or implements common methods used by the `_PipelineStage` used by
    the tracing frontend and `PipelineStage` used by manual frontend.
    """

    def __init__(
        self,
        submodule: torch.nn.Module,
        stage_index: int,
        num_stages: int,
        device: torch.device,
        group: dist.ProcessGroup | None = None,
        dw_builder: Callable[[], Callable[..., None]] | None = None,
    ):
        """
        Args:
            submodule (torch.nn.Module): The module to be executed in this stage.
            stage_index (int): The index of this stage.
            num_stages (int): The total number of stages in this pipeline.
            device (torch.device): The device to run this stage on.
            group (Optional[dist.ProcessGroup]): The process group to use for communication.
                If `None`, the default process group will be used.
                Default: `None`.
            dw_builder (Optional[Callable[[], Callable[..., None]]): If provided, dw_builder is a builder function
                that will build a new dw_runner function that will run parts of module backward that were intentionally
                skipped during the module's actual backward pass. The builder must be invoked by stage after stage runs
                model backwards, and stage should save the latest dw_runner to run during weight pas (W).
                If not provided, a dw_runner will be generated automatically by traversing the autograd graph.
                When used with schedules that only have F and B steps, the fresh dw_runner function will be called as
                part of I (input backwards). When used with F,I,W schedules, the dw_runner function implements 'W'.
        """
        super().__init__()
        if stage_index >= num_stages:
            raise ValueError(
                f"Stage index {stage_index} is out of range of {num_stages}"
            )

        self.submod = submodule
        self.stage_index = stage_index
        self.num_stages = num_stages
        self.device = device
        self.group = group

        self.dw_builder = dw_builder

        # backward state
        self.backward_state: dict[int, tuple[Any, ...]] = {}

        # store dw_runner per microbatch_id
        self.dw_runner: dict[int, Callable[..., None]] = {}

        # `group_rank` is rank in process group `group`.
        self.group_rank = dist.get_rank(self.group)
        self.group_size = dist.get_world_size(self.group)
        if self.group_size > self.num_stages:
            raise RuntimeError(
                f"Pipeline group size {self.group_size} cannot be larger than number of stages {self.num_stages}"
            )

        # Run time states
        self._outputs_meta: tuple[torch.Tensor, ...] | None = None
        # map microbatch ID to list of forward tensor args
        self.fwd_cache: dict[int, tuple[Any, list[torch.Tensor]]] = {}
        # map microbatch ID to list of backward grad tensor args
        self.bwd_cache: dict[int, tuple[torch.Tensor | None, ...]] = {}
        # Caching chunk outputs for final output merge or reduction
        self.output_chunks: list[Any] = []

        # Initialize has_backward to false; this will be set to true if loss
        # function is passed to pipeline schedule
        self.has_backward = False
        # Log prefix
        self.log_prefix = f"[Stage {self.stage_index}]"

        # Forward infra
        self.args_recv_info: dict[int, tuple[InputInfo, ...]] = {}
        self.act_send_info: dict[int, list] = {}

        # Backward infra will created lazily
        self.grad_recv_info: dict = {}
        self.grad_send_info: list | None = None

        # To be populated later by the Schedule
        self.chunks: int | None = None
        self.stage_index_to_group_rank: dict[int, int] = {
            i: i % self.group_size for i in range(self.num_stages)
        }

        # DTensor support: mesh provider function for looking up DeviceMesh
        # Will be set by subclass or during inference
        self.get_mesh: (
            Callable[[tuple[str, ...], tuple[int, ...]], DeviceMesh] | None
        ) = None

        # DTensor support: mesh cache for looking up DeviceMesh by (dim_names, shape)
        # Populated from user-provided DTensors in static mode, or from get_mesh lookups
        self._mesh_cache: dict[tuple[tuple[str, ...], tuple[int, ...]], DeviceMesh] = {}

    @property
    def has_backward(self) -> bool:
        """
        Returns true if this stage has a backward pass.
        """
        return self._has_backward

    @has_backward.setter
    def has_backward(self, has_backward: bool):
        self._has_backward = has_backward

    @property
    def is_first(self):
        """
        Returns true if this stage is the first stage in the pipeline.
        """
        return self.stage_index == 0

    @property
    def is_last(self):
        """
        Returns true if this stage is the last stage in the pipeline.
        """
        return self.stage_index == self.num_stages - 1

    def _check_chunk_id(self, chunk_id: int):
        if self.chunks is None:
            raise RuntimeError(
                "Attempted to access chunk_id before chunks have been configured."
            )
        if chunk_id >= self.chunks:
            raise RuntimeError(
                f"Chunk id {chunk_id} is out of range [0, {self.chunks})"
            )

    def _configure_outputs_meta(self, outputs_meta: tuple[torch.Tensor, ...]):
        """
        Track the output shapes/dtype of this stage since they determine the send operation(s) which must match
        recv operations of the next stage.  The next stage _will_ be freezing its recv buffers based on its initial
        configuration, so it's important to also freeze/validate the output side to avoid any send/recv mismatches
        which could show up as hangs, silent corruption, or other errors.
        """
        if self._outputs_meta is not None:
            raise AssertionError(
                "Attempting to reconfigure output_meta, which is not supported"
            )
        self._outputs_meta = tuple(outputs_meta)  # type: ignore[assignment]

    def get_outputs_meta(self) -> tuple[torch.Tensor, ...]:
        """Get the output metadata (meta tensors) reprensenting the outputs of this stage"""
        if self._outputs_meta is None:
            raise AssertionError(
                "Attempted to get_outputs_meta() without configuring output meta"
            )
        return self._outputs_meta

    def _create_grad_send_info(
        self,
        args_recv_info: tuple,
    ) -> list[int | None]:
        """
        Create a list of stage indices to send gradients to.
        """
        grad_send_info: list[int | None] = []

        def map_recv_to_send(a):
            # Note: we send gradients back to previous stage as long as in
            # forward it is a received input, regardless of whether it requires
            # grad. It is up to the previous stage to discard this gradient.
            if isinstance(a, _RecvInfo):
                grad_send_info.append(a.source)
                return a.source
            else:
                grad_send_info.append(None)
                return None

        map_aggregate(args_recv_info, map_recv_to_send)

        logger.debug("%s Grad send info: %s", self.log_prefix, grad_send_info)
        return grad_send_info

    @abstractmethod
    def _prepare_infra(
        self,
        num_microbatches: int,
        args: Optional[Union[tuple[Any, ...], _StageOutputMeta]],
        kwargs: Optional[dict[str, Any]] = None,
        has_backward: bool = False,
        loss_fn: Optional[Callable[..., torch.Tensor]] = None,
        target: Optional[torch.Tensor] = None,
        skip_backward_phase: bool = False,
    ) -> Optional[_StageOutputMeta]:
        raise NotImplementedError

    def _run_backward_phase(
        self,
        num_microbatches: int,
        loss_fn: Optional[Callable[..., torch.Tensor]] = None,
        target: Optional[torch.Tensor] = None,
        received_grad_meta: Optional[_StageGradMeta] = None,
    ) -> Optional[_StageGradMeta]:
        """
        Run backward metadata inference and prepare backward infrastructure.

        Default implementation for stages that don't support DTensor backward
        metadata inference (e.g., traced frontend). Subclasses like PipelineStage
        override this for full DTensor support.

        Args:
            num_microbatches: Number of microbatches
            loss_fn: Loss function for last stage
            target: Target tensor for last stage
            received_grad_meta: Gradient metadata received from next stage

        Returns:
            None (override in subclasses for DTensor support)
        """
        # Default: just prepare backward infra without DTensor metadata inference
        self._prepare_backward_infra(num_microbatches)
        return None

    def _prepare_backward_infra(self, num_microbatches: int):
        # TODO: this is needed for backward_maybe_with_nosync
        self.chunks = num_microbatches

        for mb_index in range(num_microbatches):
            # `grad_recv_info` is a mirror of `act_send_info`
            self.grad_recv_info[mb_index] = self._create_grad_recv_info(
                self.act_send_info
            )

        # Clear transient output grad DTensor metadata - now attached to _RecvInfo
        self._outputs_grad_tensor_meta = None

    @abstractmethod
    def _create_grad_recv_info(
        self,
        act_send_info: dict,
    ) -> tuple[_RecvInfo, ...]:
        raise NotImplementedError

    def _get_recv_ops(
        self,
        recv_infos: tuple[InputInfo, ...],
    ) -> list[dist.P2POp]:
        """
        Helper function shared by `get_fwd_recv_ops` and `get_bwd_recv_ops`.
        Returns a list of ops that correspond to the recv infos.
        """
        ops: list[dist.P2POp] = []
        for info in recv_infos:
            if not isinstance(info, _RecvInfo):
                continue

            peer_rank = self.stage_index_to_group_rank[info.source]
            peer_global_rank = (
                peer_rank
                if self.group is None
                else dist.get_global_rank(self.group, peer_rank)
            )
            ops.append(
                dist.P2POp(dist.irecv, info.buffer, peer_global_rank, self.group)
            )

        return ops

    """[Note: V-schedule special case]

    V-Schedules have a special case where 2 stages with adjacent stage_id are on the same rank.

    ex: 2 ranks, 4 stages forms a simple V:
    rank0:  stage 0                   stage 3
    rank1:          stage 1  stage 2

    stage 0,1 and 2,3 communicate activations using send/recv as usual, but stage 1,2 do not need to
    use communication ops.  Instead, they should pass tensor data directly via function call.

    set_local_fwd_input and (get_local_bwd_output + set_local_bwd_input) facilitate this optimization, and
    should be called at the appropriate time during the pipeline schedule (after forward or backward execution).
    """

    def set_local_fwd_input(self, prev_stage_outputs: Any, mb_index: int) -> None:
        """
        Moves 'prev_stage_outputs' from another stage on the same rank into place as inputs for this stage. Avoids
        copying tensor data or using send/recv op.  Detaches original tensor and sets requires_grad so the
        tensor can serve as a leaf for autograd and gradients can be collected from it during backward.
        Handles DTensor activations for V-schedule local passing.
        """
        recv_infos: tuple[InputInfo, ...] = self.args_recv_info[mb_index]

        # See [Note: pipeline model output type]
        prev_stage_outputs = _normalize_model_output_as_tuple(prev_stage_outputs)

        for info, tensor in zip(recv_infos, prev_stage_outputs, strict=True):
            if not isinstance(tensor, (torch.Tensor, DTensor)):
                raise AssertionError(
                    f"expected tensor values as outputs from prev stage, got {type(tensor)}"
                )
            if not isinstance(info, _RecvInfo):
                raise AssertionError(
                    "set_local_Fwd_input should only be called on non-first stage, which should always have RecvInfo"
                )

            if isinstance(tensor, DTensor):
                # For DTensors, we can pass directly (same rank)
                # Detach to create a new autograd leaf
                info.buffer = tensor.to_local().detach().requires_grad_(True)
                # Ensure DTensor metadata is set
                if info.tensor_meta is None:
                    info.tensor_meta = _DTensorMeta.from_dtensor(tensor)
            else:
                # We don't need to do a data copy here, since we can directly pass the activation tensor reference from
                # one stage to the next.  However, we do need to mark the activation as a leaf tensor since it will serve
                # as the input tensor for a fresh autograd graph, not part of the previous stage's autograd graph.
                info.buffer = tensor.detach().requires_grad_(True)

    def get_local_bwd_output(self, mb_index):
        """
        Returns the input grad tensors for this stage, which correspond to the stage inputs during forward.
        """
        if not self.has_backward:
            raise AssertionError(
                "can't steal_bwd_input if this stage doesn't have backward"
            )
        if self.is_first:
            raise AssertionError("can't get bwd output if this stage is first")

        self._check_chunk_id(mb_index)
        return self.bwd_cache.pop(mb_index)

    def set_local_bwd_input(
        self, next_stage_bwd_outputs: tuple[torch.Tensor | None, ...], mb_index: int
    ) -> None:
        """
        Moves 'grad input' tensors from the next stage to 'grad_output' on this stage, avoiding a copy or send/recv.
        Does not detach or set '_requires_grad'.
        Handles DTensor gradients for V-schedule local passing.
        """
        if not isinstance(next_stage_bwd_outputs, tuple):
            raise AssertionError(f"Expected tuple, got {type(next_stage_bwd_outputs)}")

        if not self.has_backward:
            raise AssertionError(
                "can't set bwd input if this stage doesn't have backward"
            )
        if self.is_last:
            raise AssertionError("can't set bwd input if this stage is last")
        recv_infos = self.grad_recv_info[mb_index]
        for info, tensor in zip(recv_infos, next_stage_bwd_outputs, strict=True):
            if tensor is None:
                continue
            if not isinstance(tensor, (torch.Tensor, DTensor)):
                raise AssertionError(
                    f"expected tensor values as outputs from prev stage, got {type(tensor)}"
                )
            if not isinstance(info, _RecvInfo):
                raise AssertionError(f"Expected a recv info, got {type(info)}")

            if isinstance(tensor, DTensor):
                # For DTensor gradients, extract local tensor for the buffer
                info.buffer = tensor._local_tensor
            else:
                info.buffer = tensor

    def get_fwd_recv_ops(self, fwd_chunk_id: int) -> list[dist.P2POp]:
        """
        Returns a list of ops that are needed to receive the input arguments
        for this stage.
        """
        recv_infos: tuple[InputInfo, ...] = self.args_recv_info[fwd_chunk_id]

        return self._get_recv_ops(recv_infos)

    def get_bwd_recv_ops(self, bwd_chunk_id: int) -> list[dist.P2POp]:
        """
        Returns a list of ops that are needed to receive the gradients
        for this stage.
        """
        if not self.has_backward or self.is_last:
            return []

        recv_infos = self.grad_recv_info[bwd_chunk_id]
        return self._get_recv_ops(recv_infos)

    def get_fwd_send_ops(self, fwd_chunk_id: int) -> list[dist.P2POp]:
        """
        Get the activation send ops for current stage's forward.
        Handles DTensor outputs by extracting local tensors.
        """
        output_tuple, _ = self.fwd_cache[fwd_chunk_id]

        ops: list[dist.P2POp] = []

        for idx, out in enumerate(output_tuple):
            dst_stages = self.act_send_info[idx]
            for dst in dst_stages:
                if dst is None:
                    continue
                # Extract local tensor if DTensor
                send_tensor = out.to_local() if isinstance(out, DTensor) else out
                logger.debug(
                    "%s Sending tensor to Stage %s: %s",
                    self.log_prefix,
                    dst,
                    send_tensor.size(),
                )
                peer_rank = self.stage_index_to_group_rank[dst]
                peer_global_rank = (
                    peer_rank
                    if self.group is None
                    else dist.get_global_rank(self.group, peer_rank)
                )
                ops.append(
                    dist.P2POp(dist.isend, send_tensor, peer_global_rank, self.group)
                )

        return ops

    def get_bwd_send_ops(self, bwd_chunk_id: int) -> list[dist.P2POp]:
        """
        Get the gradient send ops for current stage's backward.
        Handles DTensor gradients by extracting local tensors.
        """
        if not self.has_backward:
            return []

        self._check_chunk_id(bwd_chunk_id)
        # Create bwd send infra lazily
        if self.grad_send_info is None:
            # Send info for input grads during backward:
            # List of destinations corresponding to input grads
            # Can be None if an input has no grad
            # `grad_send_info` is a mirror of `args_recv_info`
            self.grad_send_info = self._create_grad_send_info(self.args_recv_info[0])

        ops: list[dist.P2POp] = []
        grads_input = self.bwd_cache.pop(bwd_chunk_id)
        # Validate backward output (input gradients) for DTensor metadata
        self._validate_bwd_output(grads_input)
        for grad, grad_recv_stage in zip(grads_input, self.grad_send_info, strict=True):
            if isinstance(grad, torch.Tensor) and grad_recv_stage is not None:
                # Extract local tensor if DTensor
                send_tensor = grad.to_local() if isinstance(grad, DTensor) else grad
                logger.debug(
                    "%s Sending gradient to Stage %s: %s",
                    self.log_prefix,
                    grad_recv_stage,
                    send_tensor.size(),
                )
                peer_rank = self.stage_index_to_group_rank[grad_recv_stage]
                peer_global_rank = (
                    peer_rank
                    if self.group is None
                    else dist.get_global_rank(self.group, peer_rank)
                )
                ops.append(
                    dist.P2POp(dist.isend, send_tensor, peer_global_rank, self.group)
                )
            else:
                if grad is not None or grad_recv_stage is not None:
                    raise RuntimeError(
                        f"[{self.stage_index}] for chunk {bwd_chunk_id} has gradients {grad} "
                        f"and is expecting to send gradients to stage {grad_recv_stage}"
                    )
        return ops

    def clear_runtime_states(self) -> None:
        """
        Clear runtime states of the stage.
        """
        # map microbatch ID to list of forward tensor args
        self.fwd_cache.clear()
        # Caching chunk outputs for final output merge or reduction
        self.output_chunks.clear()

        # Clear grad of input buffers in between schedule steps. This is because
        # `torch.autograd.backward()` will accumulate gradients into leaf
        # tensors by default. For gradients to pass back to previous stages, we
        # don't want such accumulation.
        for recv_tuple in self.args_recv_info.values():  # iterate over all chunks
            for a in recv_tuple:  # iterate over all input args
                if isinstance(a, _RecvInfo):
                    # Set to None is the newer and recommended way to clear grads, compared to `zero_()`.
                    # See https://github.com/pytorch/pytorch/pull/92731
                    a.buffer.grad = None

    def _map_tensor_from_recv_info(
        self,
        recv_infos: tuple[InputInfo, ...],
    ):
        """
        Map tensors from recv infos to a list.
        """

        def get_recv_tensor(info):
            if isinstance(info, _RecvInfo):
                return info.buffer
            else:
                raise AssertionError(f"Expected _RecvInfo but got {type(info)}")

        return map_aggregate(cast(Argument, recv_infos), get_recv_tensor)

    def _retrieve_recv_activations(
        self,
        fwd_chunk_id: int,
    ):
        """
        Retrieve the activations received for the current stage during forward.
        Reconstructs DTensors if the inputs were DTensors.
        Also validates DTensor metadata against expected values.
        """
        recv_infos = self.args_recv_info[fwd_chunk_id]

        activations = []
        for i, info in enumerate(recv_infos):
            if isinstance(info, _RecvInfo):
                local_tensor = info.buffer

                if info.tensor_meta is not None and isinstance(
                    info.tensor_meta, _DTensorMeta
                ):
                    # Reconstruct DTensor from local tensor + metadata
                    mesh = self._get_mesh_for_dtensor_meta(info.tensor_meta)
                    activation = DTensor.from_local(
                        local_tensor,
                        device_mesh=mesh,
                        placements=info.tensor_meta.placements,
                        shape=info.tensor_meta.global_shape,
                        stride=info.tensor_meta.global_stride,
                        run_check=False,
                    )
                    # DTensor.from_local creates a non-leaf tensor (via view_as),
                    # so we need retain_grad() for backward to populate .grad
                    if activation.requires_grad:
                        activation.retain_grad()

                    # Validate the reconstructed DTensor against expected metadata
                    validate_dtensor_metadata(
                        f"Stage {self.stage_index} forward input {i} (reconstructed)",
                        info.tensor_meta,
                        activation,
                    )
                else:
                    activation = local_tensor

                activations.append(activation)
            else:
                raise AssertionError(f"Expected _RecvInfo but got {type(info)}")

        return tuple(activations)

    def _retrieve_recv_grads(
        self,
        bwd_chunk_id: int,
    ):
        """
        Retrieve the gradients received for the current stage during backward.
        Reconstructs DTensors if the activations were DTensors.
        Also validates DTensor metadata against expected values.
        Handles None gradients gracefully (for inputs that don't require grad).
        """
        recv_infos = self.grad_recv_info[bwd_chunk_id]

        grads: list[torch.Tensor | DTensor | None] = []
        for i, info in enumerate(recv_infos):
            if isinstance(info, _RecvInfo):
                local_tensor = info.buffer

                # Check if buffer is None (shouldn't happen in normal flow, but handle gracefully)
                if local_tensor is None:
                    grads.append(None)
                    continue

                if info.tensor_meta is not None and isinstance(
                    info.tensor_meta, _DTensorMeta
                ):
                    # Reconstruct DTensor gradient from local tensor + metadata
                    mesh = self._get_mesh_for_dtensor_meta(info.tensor_meta)
                    grad = DTensor.from_local(
                        local_tensor,
                        device_mesh=mesh,
                        placements=info.tensor_meta.placements,
                        shape=info.tensor_meta.global_shape,
                        stride=info.tensor_meta.global_stride,
                        run_check=False,
                    )

                    # Validate the reconstructed DTensor against expected metadata
                    validate_dtensor_metadata(
                        f"Stage {self.stage_index} backward grad {i} (reconstructed)",
                        info.tensor_meta,
                        grad,
                    )
                else:
                    grad = local_tensor

                grads.append(grad)
            else:
                raise AssertionError(f"Expected _RecvInfo but got {type(info)}")

        return tuple(grads)

    def _get_mesh_for_dtensor_meta(self, dtensor_meta: _DTensorMeta) -> DeviceMesh:
        """
        Get the DeviceMesh for a DTensor metadata object.

        This method looks up the mesh using a cache keyed by (mesh_dim_names, mesh_shape).
        The cache is populated from:
        1. User-provided DTensors in static mode (during setup)
        2. get_mesh callback lookups (cached for future use)

        Args:
            dtensor_meta: The DTensor metadata object

        Returns:
            The DeviceMesh for the DTensor

        Raises:
            RuntimeError: If mesh not found in cache and get_mesh is not provided
        """
        # Create cache key from mesh identification
        cache_key = (dtensor_meta.mesh_dim_names, dtensor_meta.mesh_shape)

        # Check cache first (populated from static DTensors or previous lookups)
        if cache_key in self._mesh_cache:
            return self._mesh_cache[cache_key]

        # Not in cache - use get_mesh function to look up
        if self.get_mesh is None:
            raise RuntimeError(
                f"Stage {self.stage_index}: No mesh found in cache for "
                f"dim_names={dtensor_meta.mesh_dim_names}, shape={dtensor_meta.mesh_shape} "
                f"and no get_mesh function was provided. Either:\n"
                f"1. Provide get_mesh function to PipelineStage, or\n"
                f"2. Specify input_args/output_args as DTensors to populate the mesh cache"
            )

        try:
            mesh = self.get_mesh(dtensor_meta.mesh_dim_names, dtensor_meta.mesh_shape)
            # Cache for future lookups
            self._mesh_cache[cache_key] = mesh
            return mesh
        except Exception as e:
            raise RuntimeError(
                f"Stage {self.stage_index}: Failed to look up mesh for "
                f"dim_names={dtensor_meta.mesh_dim_names}, shape={dtensor_meta.mesh_shape}. "
                f"Check your mesh configuration. Original error: {e}"
            ) from e

    def forward_maybe_with_nosync(self, *args, **kwargs):
        # If submod is wrapped with DDP, we use the `no_sync` context manager to
        # avoid gradient all-reduce per microbatch
        if isinstance(self.submod, DistributedDataParallel):
            with self.submod.no_sync():  # type: ignore[operator]
                out_val = self.submod(*args, **kwargs)
        else:
            out_val = self.submod(*args, **kwargs)
        return out_val

    def scale_grads(self, grad_scale_factor: int) -> None:
        """Scale gradients model gradients by `grad_scale_factor`, which should be specified in coordination with the
        loss function used with pipelining.  For loss functions which perform 'mean' loss reduction, `grad_scale_factor`
        should be set to num_microbatches.  For loss functions that use `sum` reduction, `grad_scale_factor` should
        be set to 1.

        Should only be called once per pipeline schedule step, after all backwards passes have completed.
        """

        # PP scales only for its own contribution (microbatches), but relies on DP to scale further
        # for DP degree.
        if grad_scale_factor != 1:
            for p in self.submod.parameters():
                if p.grad is not None:
                    p.grad.div_(grad_scale_factor)

    def backward_maybe_with_nosync(
        self,
        backward_type,
        bwd_kwargs: dict,
        last_backward: bool = False,
    ) -> tuple[tuple[torch.Tensor | None, ...], list[dict[str, Any]] | None]:
        """
        Whether using PP with FSDP, DDP, or replicate there are some runtime differences between the last backward step and the
        other steps.  Namely, we need to accumulate gradients on previous steps and reduce them on the last step, but
        there are additional state-variables and performance considerations depending on the data parallelism used.
        This helper should adapt any pipeline parallel schedule to work with common/supported data parallel libraries.
        """

        def perform_backward(
            backward_type,
        ) -> Callable[
            [],
            tuple[tuple[torch.Tensor | None, ...], list[dict[str, Any]] | None],
        ]:
            if backward_type == "full":
                return lambda: (
                    stage_backward(
                        bwd_kwargs["stage_output"],
                        bwd_kwargs["output_grads"],
                        bwd_kwargs["input_values"],
                    ),
                    None,
                )
            elif backward_type == "input":
                return lambda: stage_backward_input(
                    bwd_kwargs["stage_output"],
                    bwd_kwargs["output_grads"],
                    bwd_kwargs["input_values"],
                    self.submod.parameters(),
                )
            elif backward_type == "weight":
                return lambda: (
                    stage_backward_weight(
                        self.submod.parameters(), bwd_kwargs["param_groups"]
                    ),
                    None,
                )
            else:
                raise RuntimeError(f"Unknown backward type: {backward_type}")

        # If submod is wrapped by DDP
        if isinstance(self.submod, DistributedDataParallel):
            if last_backward:
                # Last chunk, prepare for gradient reduction
                # HACK: reaching into DDP implementation details here. Is there a better way?
                self.submod.reducer.prepare_for_backward(  # type: ignore[union-attr, operator]
                    list(
                        torch.nn.parallel.distributed._find_tensors(  # type: ignore[attr-defined]
                            bwd_kwargs["stage_output"]
                        )
                    )
                )
                result = perform_backward(backward_type)()
            else:
                with self.submod.no_sync():  # type: ignore[operator]
                    result = perform_backward(backward_type)()

        # If submod is a FSDP or replicate module
        elif isinstance(self.submod, FSDPModule):
            self.submod.set_is_last_backward(False)
            self.submod.set_reshard_after_backward(False)
            self.submod.set_requires_gradient_sync(False)
            result = perform_backward(backward_type)()

        else:
            # Non-DP submodule, regular backward
            result = perform_backward(backward_type)()

        grads, param_groups = result
        return grads, param_groups

    def forward_one_chunk(
        self,
        fwd_chunk_id: int,
        args: tuple[Any, ...],
        kwargs: dict[str, Any] | None = None,
        save_forward_output: bool = True,
    ):
        """
        Perform forward pass on the stage with one microbatch.
        `args` and `kwargs` are the inputs from *external* to this stage.
        As of Sept 2024:
        - `args` applies to the first stage only, other stages receives args
          through activation transmission.
        - `kwargs` can be passed to all stages via respective `step` calls.
        """

        if self.is_first:
            # First stage doesn't need to receive anything
            composite_args = args
        else:
            # Receive activations for this chunk
            # Activations only come in args form
            composite_args = self._retrieve_recv_activations(fwd_chunk_id)

        composite_kwargs = kwargs or {}

        self._validate_fwd_input(args, kwargs)

        # Compute forward
        try:
            output = self.forward_maybe_with_nosync(*composite_args, **composite_kwargs)

        except Exception as e:
            exc_msg = f"""
            {self.log_prefix} failed to run forward:
            args: {map_debug_info(composite_args)}
            kwargs: {map_debug_info(composite_kwargs)}
            """
            raise RuntimeError(exc_msg) from e

        # See [Note: pipeline model output type]
        output_tuple = _normalize_model_output_as_tuple(output)

        # Prepare for final output merge or reduction
        # Output chunks is only used for the last stage since we only merge the output of the last stage
        if self.is_last and save_forward_output:
            self.output_chunks.append(output)
        # Save activations and inputs for backward
        flat_args = flatten_args(composite_args)
        flat_kwargs = flatten_args(composite_kwargs)
        flatten_input_tensors = flat_args + flat_kwargs
        self.fwd_cache[fwd_chunk_id] = (
            output_tuple,  # stage_output
            flatten_input_tensors,  # input_values
        )

        logger.debug(
            "%s Forwarded chunk %s, outputs: %s",
            self.log_prefix,
            fwd_chunk_id,
            map_debug_info(output),
        )
        self._validate_fwd_outputs(output_tuple)

        # We return the original user-provided output, not normalized to tuple.
        # See [Note: pipeline model output type]
        return output

    def backward_one_chunk(
        self,
        bwd_chunk_id: int,
        loss=None,
        full_backward: bool = True,
        last_backward=False,
    ):
        """
        Perform backward pass on the module.
        This should only be called once per microbatch.

        If full_backward is True (the default), the full backward pass including weight and input gradients will be run,
        and it is an error to call `backward_weight_one_chunk` for this bwd_chunk_id.

        If full_backward is False, it is optional that `dw_runner` was provided to the PipelineStage at __init__ time,
        and a subsequent call to `backward_weight_one_chunk` is required to invoke dw_runner and complete the backward.

        last_backward is controlled by the schedule and signals synchronization of gradients across DP groups
        after the last backward.
        """
        # skip backward computation if backward is not enabled
        if not self.has_backward:
            return

        self._check_chunk_id(bwd_chunk_id)

        (
            stage_output,
            input_values,
        ) = self.fwd_cache.pop(bwd_chunk_id)

        # Compute backward
        if self.is_last:
            # Last stage computes gradients from loss and has no gradients from
            # next stage
            bwd_kwargs = {
                "stage_output": loss,
                "output_grads": None,
                "input_values": input_values,
            }
        else:
            # Otherwise, receive gradients from next stage
            grads_output = self._retrieve_recv_grads(bwd_chunk_id)
            # Validate backward input (output gradients) for DTensor metadata
            self._validate_bwd_input(bwd_chunk_id, grads_output)
            # If an input to the pipeline requires gradient,
            # `torch.autograd.backward` will accumulate the gradient into the
            # `.grad` field of such input
            bwd_kwargs = {
                "stage_output": stage_output,
                "output_grads": grads_output,
                "input_values": input_values,
            }

        grads_input: tuple[torch.Tensor | None, ...] = ()

        # Custom backward function
        if self.dw_builder:
            # TODO: We may want to change our semantics so we are allowed to ignore
            # the 'dw_builder' and call full_backward directly when it is a full_backward op.
            grads_input, _ = self.backward_maybe_with_nosync(
                "full",
                bwd_kwargs,
                last_backward=last_backward,
            )
            if full_backward:
                self.dw_builder()()
            else:
                self.dw_runner[bwd_chunk_id] = self.dw_builder()
        else:
            if full_backward:
                grads_input, _ = self.backward_maybe_with_nosync(
                    "full", bwd_kwargs, last_backward=last_backward
                )
            else:
                param_groups: list[dict[str, Any]] | None = None
                # Skip the backward for the first stage since we will perform the weight update with
                # autograd.backward in backward_weight_one_chunk
                if not self.is_first:
                    if isinstance(bwd_kwargs["stage_output"], torch.Tensor):
                        bwd_kwargs["stage_output"] = (bwd_kwargs["stage_output"],)

                    # perform the partial backwards for the inputs with a custom backward function
                    # when the "stage_ouput" is a loss, then it is a tensor, otherwise it is a tuple of tensors
                    grads_input, param_groups = self.backward_maybe_with_nosync(
                        "input", bwd_kwargs, last_backward=last_backward
                    )

                # TODO: we dont need to save this, add to dw_runner?
                self.backward_state[bwd_chunk_id] = (
                    bwd_kwargs["input_values"],
                    param_groups,
                    bwd_kwargs["stage_output"],
                    bwd_kwargs["output_grads"],
                )
                # Save a placeholder for the dw_runner
                self.dw_runner[bwd_chunk_id] = lambda: None

        self.bwd_cache[bwd_chunk_id] = grads_input

        if self.is_last and not self.is_first:
            # Autograd dependencies:
            #    rest_of_autograd_graph -> stage_output -> loss
            # stage_output is no longer used in the last stage for backward and only needed
            # to return to the user in merge_output_chunks, therefore
            # this should be detached to release autograd graph context and free memory earlier
            for t in stage_output:
                if not t._is_view():  # views are not detachable in-place
                    t.detach_()

        logger.debug("%s Backwarded chunk %s", self.log_prefix, bwd_chunk_id)

    def backward_weight_one_chunk(self, bwd_chunk_id: int, last_backward=False):
        # skip backward computation if backward is not enabled
        if not self.has_backward:
            return

        if bwd_chunk_id not in self.dw_runner:
            raise AssertionError(
                f"{self.log_prefix} Attempted to run backward_weight_one_chunk for chunk {bwd_chunk_id}"
                " without first calling `backward_one_chunk(full_backward=False)`"
            )

        if self.dw_builder is not None:
            self.dw_runner.pop(bwd_chunk_id)()
        else:
            (
                input_values,
                param_groups,
                stage_output,
                output_grads,
            ) = self.backward_state.pop(bwd_chunk_id)

            if self.stage_index != 0:
                bwd_kwargs = {
                    "stage_output": stage_output,
                    "param_groups": param_groups,
                }
                self.backward_maybe_with_nosync(
                    "weight", bwd_kwargs, last_backward=last_backward
                )
            else:
                # TODO: figure out a better way to do this:
                # if inputs does not require gradient,
                # then the parameter group will not be fully captured during stage_backward_input
                # in this case, we need call grad directly on the parameters
                # To solve: make input fn do the intersect compute and then finish it off during W
                bwd_kwargs = {
                    "stage_output": stage_output,
                    "output_grads": output_grads,
                    "input_values": input_values,
                }
                self.backward_maybe_with_nosync(
                    "full", bwd_kwargs, last_backward=last_backward
                )

    def _validate_fwd_input(self, args, kwargs):
        """Raises a RuntimeError if shapes of input args/kwargs do not match the shapes configured for this stage."""

        if self.is_first:
            # TODO why is there a separate recv_info for each pipeline chunk?
            # kwen2501: to avoid passing a `fwd_chunk_id` to this function, we
            # check all chunks against args_recv_info[0]
            expected_args = self.args_recv_info[0]
        else:
            # We don't check inputs for non-0 stages assuming they don't accept
            # user inputs in canonical pipeline scenarios
            return

        if len(kwargs):
            # TODO- need a mapping of kwarg to position in self.args_recv_info
            # Without it, we are not 100% sure how to match the args and
            # expected_args.
            return

        # TODO- need a mapping of kwarg to position in self.args_recv_info
        # maybe it's impossible to tell whether the len mismatches because
        # (a) the user passed an extra arg or missed an arg
        # (b) the user did not pass a kwarg, which has a default value baked into expected_args
        expected_tensors_meta = [
            e.meta if isinstance(e, _RootArgPlaceholder) else e.buffer
            for e in expected_args
        ]
        validate_tensors_metadata(
            f"Stage {self.stage_index} forward inputs", expected_tensors_meta, args
        )

        # Validate DTensor-specific metadata from _RecvInfo objects
        # This is the authoritative source (stage attributes are cleared after _prepare_infra)
        for i, (recv_info, arg) in enumerate(zip(expected_args, args, strict=True)):
            if (
                isinstance(recv_info, _RecvInfo)
                and recv_info.tensor_meta is not None
                and isinstance(recv_info.tensor_meta, _DTensorMeta)
            ):
                if not isinstance(arg, DTensor):
                    raise PipeliningDTensorError(
                        f"Stage {self.stage_index} forward input {i}: "
                        f"expected DTensor, got {type(arg).__name__}"
                    )
                validate_dtensor_metadata(
                    f"Stage {self.stage_index} forward input {i}",
                    recv_info.tensor_meta,
                    arg,
                )

    def _validate_fwd_outputs(self, outputs: tuple[torch.Tensor, ...]):
        """Raises a RuntimeError if this stage produces an output of unexpected shape/dtype.
        Most likely, this could be cause either by incorrect user specification of output shapes, or because
        shape inference was done on the original model but then at runtime the model is wrapped with something like
        mixed precision which changes output dtype.
        """
        expected_tensors_meta = self.get_outputs_meta()
        validate_tensors_metadata(
            f"Stage {self.stage_index} forward outputs", expected_tensors_meta, outputs
        )

        # Validate DTensor-specific metadata if available
        outputs_dtensor_meta = getattr(self, "_outputs_tensor_meta", None)
        if outputs_dtensor_meta is not None:
            for i, (dtensor_meta, output) in enumerate(
                zip(outputs_dtensor_meta, outputs, strict=True)
            ):
                if dtensor_meta is not None:
                    if not isinstance(output, DTensor):
                        raise PipeliningDTensorError(
                            f"Stage {self.stage_index} forward output {i}: "
                            f"expected DTensor, got {type(output).__name__}"
                        )
                    validate_dtensor_metadata(
                        f"Stage {self.stage_index} forward output {i}",
                        dtensor_meta,
                        output,
                    )

    def _validate_bwd_input(
        self, bwd_chunk_id: int, output_grads: tuple[Optional[torch.Tensor], ...]
    ):
        """
        Validates DTensor metadata for output gradients received from the next stage.

        For plain tensors, backward validation is not needed because gradient shapes
        are symmetric to their corresponding forward tensors. However, for DTensors,
        the placements may differ (e.g., Replicate → Partial), so we need to validate
        the DTensor-specific metadata.

        Args:
            bwd_chunk_id: The microbatch chunk ID for backward pass.
            output_grads: Gradients of this stage's outputs, received from next stage.
        """
        # Access metadata from grad_recv_info (authoritative source)
        grad_recv_infos = self.grad_recv_info.get(bwd_chunk_id)
        if grad_recv_infos is None:
            return

        for i, (recv_info, grad) in enumerate(
            zip(grad_recv_infos, output_grads, strict=True)
        ):
            if (
                isinstance(recv_info, _RecvInfo)
                and recv_info.tensor_meta is not None
                and isinstance(recv_info.tensor_meta, _DTensorMeta)
                and grad is not None
            ):
                if not isinstance(grad, DTensor):
                    raise PipeliningDTensorError(
                        f"Stage {self.stage_index} backward input (output_grad) {i}: "
                        f"expected DTensor, got {type(grad).__name__}"
                    )
                validate_dtensor_metadata(
                    f"Stage {self.stage_index} backward input (output_grad) {i}",
                    recv_info.tensor_meta,
                    grad,
                )

    def _validate_bwd_output(self, input_grads: tuple[Optional[torch.Tensor], ...]):
        """
        Validates DTensor metadata for input gradients being sent to the previous stage.

        For plain tensors, backward validation is not needed because gradient shapes
        are symmetric to their corresponding forward tensors. However, for DTensors,
        the placements may differ (e.g., Replicate → Partial), so we need to validate
        the DTensor-specific metadata.

        Args:
            input_grads: Gradients of this stage's inputs, to be sent to previous stage.
        """
        inputs_grad_dtensor_meta = getattr(self, "_inputs_grad_tensor_meta", None)
        if inputs_grad_dtensor_meta is None:
            return

        for i, (dtensor_meta, grad) in enumerate(
            zip(inputs_grad_dtensor_meta, input_grads, strict=True)
        ):
            if dtensor_meta is not None and grad is not None:
                if not isinstance(grad, DTensor):
                    raise PipeliningDTensorError(
                        f"Stage {self.stage_index} backward output (input_grad) {i}: "
                        f"expected DTensor, got {type(grad).__name__}"
                    )
                validate_dtensor_metadata(
                    f"Stage {self.stage_index} backward output (input_grad) {i}",
                    dtensor_meta,
                    grad,
                )

    def _get_init_p2p_neighbors_ops(self) -> list[dist.P2POp]:
        """
        Get the operations to initialize the p2p communicators between previous and next stages.
        This is done so by creating a dummy tensor and sending it to the next stage and receiving
        from the previous stage.
        """
        ops: list[dist.P2POp] = []
        next_stage_peer_rank = self.stage_index_to_group_rank.get(self.stage_index + 1)
        prev_stage_peer_rank = self.stage_index_to_group_rank.get(self.stage_index - 1)

        recv_tensor = torch.zeros(1, device=self.device, dtype=torch.float32)
        send_tensor = torch.tensor(
            self.stage_index, device=self.device, dtype=torch.float32
        )
        # forward
        if not self.is_first:
            ops.append(
                dist.P2POp(
                    dist.irecv,
                    recv_tensor,
                    group_peer=prev_stage_peer_rank,
                    group=self.group,
                )
            )
        if not self.is_last:
            ops.append(
                dist.P2POp(
                    dist.isend,
                    send_tensor,
                    group_peer=next_stage_peer_rank,
                    group=self.group,
                )
            )

        # backward
        if not self.is_first:
            ops.append(
                dist.P2POp(
                    dist.isend,
                    send_tensor,
                    group_peer=prev_stage_peer_rank,
                    group=self.group,
                )
            )
        if not self.is_last:
            ops.append(
                dist.P2POp(
                    dist.irecv,
                    recv_tensor,
                    group_peer=next_stage_peer_rank,
                    group=self.group,
                )
            )

        return ops

    def perform_reduce_grad(self, grad_scale_factor: int):
        """
        Called as a part of schedule IR.
        REDUCE_GRAD action is scheduled after all microbatches W, B actions.

        Currently contains "post_backward" functionality for FSDP.
        We can try to extract post_backward in a separate IR action in future.
        """
        # Manually call post backward for FSDP
        if isinstance(self.submod, FSDPModule):
            fsdp_module = self.submod
            fsdp_module.set_is_last_backward(True)
            fsdp_module.set_reshard_after_backward(True)
            fsdp_module.set_requires_gradient_sync(True)

            if isinstance(fsdp_module, ReplicateModule):
                distributed_state = replicate.state(fsdp_module)  # type: ignore[arg-type]
            else:
                distributed_state = fully_shard.state(fsdp_module)  # type: ignore[attr-defined]

            for state in distributed_state._state_ctx.all_states:
                for fsdp_param_group in state._fsdp_param_groups:
                    fsdp_param_group.post_backward()

            # it would be much better if pipelining backward invoked .backward so autograd hooks
            # worked and modules like DDP/FSDP behaved as expected.  Working around this for the time being,
            # we need to call this too to ensure FSDP syncs its grad reduction ops back to the default stream.
            distributed_state._root_post_backward_final_callback()
        # Call gradient scaling at the end of the backward pass
        # NOTE: this must happen after FSDP post_backward is FSDP is enabled
        if grad_scale_factor != 1:
            self.scale_grads(grad_scale_factor)


class _PipelineStage(_PipelineStageBase):
    def __init__(
        self,
        stage_module: torch.nn.Module,
        stage_index: int,
        pipe_info: PipeInfo,
        device: torch.device,
        group: dist.ProcessGroup | None = None,
    ):
        """
        Create a pipeline stage given a stage_module to be wrapped by this stage
        and a `pipe_info` describing the stage relationship of the pipeline.

        Args:
            stage_module (torch.nn.Module): the module to be wrapped by this stage
            stage_index (int): the index of this stage in the pipeline
            pipe_info (PipeInfo): information about the pipeline, can be retrieved by `pipe.info()`
            device (torch.device): the device to be used by this stage
            group (Optional[dist.ProcessGroup]): the process group to be used by this stage
        """
        _PipelineStageBase.__init__(
            self,
            stage_module,
            stage_index,
            pipe_info.num_stages,
            device,
            group,
        )
        self.pipe_info = pipe_info

        # Find stage nodes in graph
        submod_nodes = [
            node for node in pipe_info.graph.nodes if node.op == "call_module"
        ]
        if len(submod_nodes) != self.num_stages:
            raise AssertionError(
                f"Number of submodules in pipe graph {len(submod_nodes)} does not match number of stages {self.num_stages}"
            )

        # Find my stage node in graph
        self.node = submod_nodes[self.stage_index]
        self.name = self.node.name
        logger.info(
            "[%s] Creating PipelineStage %s for %s",
            self.group_rank,
            stage_index,
            self.name,
        )

        # Create mapping from stage name to stage index
        self.submod_to_stage_index: dict[str, int] = {}
        for i, node in enumerate(submod_nodes):
            self.submod_to_stage_index.setdefault(node.name, i)

        # Cast submodule to device
        self._move_submod_to_device()

    def _move_submod_to_device(self):
        # Move submodule to indicated device if possible
        # Note: we cannot move meta module to real devices because meta tensors
        # do not support to() method. One needs to do an in-place tensor swap in
        # that case.
        has_meta_param = any(
            isinstance(p, FakeTensor) or p.is_meta for p in self.submod.parameters()
        )
        if has_meta_param:
            logger.debug("%s Found meta parameters!", self.log_prefix)
        else:
            self.submod.to(self.device)

    def _prepare_infra(
        self,
        num_microbatches: int,
        args: Optional[Union[tuple[Any, ...], _StageOutputMeta]],
        kwargs: Optional[dict[str, Any]] = None,
        has_backward: bool = False,
        loss_fn: Optional[Callable[..., torch.Tensor]] = None,
        target: Optional[torch.Tensor] = None,
        skip_backward_phase: bool = False,
    ) -> Optional[_StageOutputMeta]:
        # TODO(whc)
        # this method should be deleted once lazy buffer allocation is implemented
        # for now, it ignores args/kwargs because it should not need to do shape inference
        for chunk in range(num_microbatches):
            self.args_recv_info[chunk] = self._create_act_recv_info()

        # Send info during forward for each activation
        self.act_send_info = self._create_act_send_info()
        return None

    def get_stage_index_of_submod(
        self,
        submod_name: str,
    ):
        """
        Given a submodule name, return the stage index of the submodule.
        """
        if submod_name not in self.submod_to_stage_index:
            raise AssertionError(f"Stage id of {submod_name} not found")

        return self.submod_to_stage_index[submod_name]

    def _create_act_recv_info(
        self,
    ):
        """
        Create a tuple of `_RecvInfo` for inputs to the stage.
        """

        def create_recv_tensor(placeholder, arg_node):
            """
            Create a receive buffer for a placeholder.
            """
            example_value = placeholder.meta["val"]
            if arg_node.op == "placeholder":
                # This is a root level placeholder, thus an input argument to the entire model.
                # We are likely at stage 0, hence no need to create a receive buffer.
                return _RootArgPlaceholder(example_value)

            # Figure out the source stage of this input
            while arg_node.target is operator.getitem:
                # If the input is a getitem, we need to go deeper
                arg_node = arg_node.args[0]

            if arg_node.op != "call_module":
                raise AssertionError(f"Expecting call_module, got {arg_node.op}")
            src_stage = self.get_stage_index_of_submod(arg_node.name)

            # Create a receive buffer for this placeholder
            logger.debug(
                "%s Creating recv buffer for input '%s' : %s, %s",
                self.log_prefix,
                placeholder.name,
                example_value.shape,
                example_value.dtype,
            )
            buffer = _make_tensor_from_meta(example_value, self.device)
            # In case there is backward pass, set requires_grad for receive buffers
            # before first forward
            if self.has_backward:
                buffer.requires_grad_(True)

            return _RecvInfo(
                arg_node.name,
                src_stage,
                buffer,
            )

        args_recv_info: list[InputInfo] = []
        # Filter out placeholder nodes from `self.submod` (a GraphModule)
        placeholders = filter(  # type: ignore[var-annotated]
            lambda node: node.op == "placeholder",  # type: ignore[arg-type]
            self.submod.graph.nodes,  # type: ignore[arg-type,union-attr]
        )
        # `placeholders` are nodes internal to submod.
        # `self.node.args` are dependency nodes in the outer graph.
        # The two are 1:1.
        for placeholder, arg_node in zip(placeholders, self.node.args, strict=True):
            # Create a receive buffer for this placeholder
            recv_info = create_recv_tensor(placeholder, arg_node)
            args_recv_info.append(recv_info)

        logger.debug(
            "%s Activation recv / args info: %s", self.log_prefix, args_recv_info
        )
        # `args` is a Tuple, hence we will return a Tuple[InputInfo]
        return tuple(args_recv_info)

    def find_dst_rank(
        self,
        user: fx.Node,
    ) -> int | None:
        """
        Find the destination rank of a `user` node.
        If the `user` is not a submod, `None` may be returned.
        """
        if user.op == "call_module":
            # User is a stage (`call_module`)
            return self.get_stage_index_of_submod(user.name)
        else:
            # - If user.op == "output":
            #   No need to send back to rank 0
            # - If user.target is stage_backward:
            #   No need to send assuming submod output is stored locally or
            #   should be re-calculated in case of activation checkpointing
            return None

    def _create_act_send_info(self):
        """
        Create a dict of send info for activations.
        The dict is of the form:
        {
            output_index: [dst_rank_0, dst_rank_1, ...],
            ...
        }
        where the list of `dst_rank`s covers the case where an output value may
        be consumed by multiple stages.
        """
        # Output index: List of receiver ranks
        act_send_info: dict[int, list] = {}
        out_idx = 0

        for user in self.node.users:
            if user.target is operator.getitem:
                # Recursively find the real destination
                gi_dsts = act_send_info.setdefault(out_idx, [])
                for gi_user in user.users:
                    dst_rank = self.find_dst_rank(gi_user)
                    if dst_rank is not None:
                        gi_dsts.append(dst_rank)
                # Next `getitem` will point to the next output index
                out_idx += 1
            else:
                # In case of single output value, `out_idx` will not increase
                dsts = act_send_info.setdefault(out_idx, [])
                dst_rank = self.find_dst_rank(user)
                if dst_rank is not None:
                    dsts.append(dst_rank)

        output_node = self._get_output_node()
        output_vals: tuple[torch.Tensor] = tuple(
            v.meta["val"] for v in flatten_args(output_node.args)
        )
        self._configure_outputs_meta(output_vals)

        logger.debug("%s Send info: %s", self.log_prefix, act_send_info)
        return act_send_info

    def _get_output_node(self):
        output_nodes = [node for node in self.submod.graph.nodes if node.op == "output"]  # type: ignore[union-attr]
        if len(output_nodes) != 1:
            raise AssertionError(f"Expected 1 output node, got {len(output_nodes)}")
        output_node = output_nodes[0]
        return output_node

    def _create_grad_recv_info(
        self,
        act_send_info: dict,
    ) -> tuple[_RecvInfo, ...]:
        """
        Create a tuple of `_RecvInfo` for gradients.

        Note: DTensor support is NOT available for the traced pipeline frontend (_PipelineStage).
        DTensor metadata inference requires runtime information that is not available in the
        traced graph's example values. Use the manual PipelineStage frontend for DTensor support.
        """
        # Dict[output_index, _RecvInfo]
        grad_recv_info: dict[int, _RecvInfo] = {}
        output_node = self._get_output_node()

        # The output node may take multiple args, meaning the submod having multiple output values.
        output_vals = flatten_args(output_node.args)

        for out_idx, dst_list in act_send_info.items():
            if not dst_list:
                # No actual receiver for activation so no grad coming back
                continue

            output = output_vals[out_idx]
            example_value = output.meta["val"]

            # Check if example_value is a DTensor and warn
            if isinstance(example_value, DTensor):
                logger.warning(
                    "%s DTensor detected in traced pipeline output %s. "
                    "DTensor metadata propagation is NOT supported for the traced frontend (_PipelineStage). "
                    "Use the manual PipelineStage frontend for full DTensor support.",
                    self.log_prefix,
                    output.name,
                )

            logger.debug(
                f"{self.log_prefix} Creating grad recv buffer for output {output.name} "  # noqa: G004
                f": {example_value.shape}, {example_value.dtype}"
            )

            # TODO: otherwise needs grad accumulation
            if len(dst_list) != 1:
                raise AssertionError("Backward of skip connections not supported yet")
            grad_src = dst_list[0]
            grad_recv_info[out_idx] = _RecvInfo(
                f"{grad_src}",  # noqa: G004
                grad_src,
                _make_tensor_from_meta(example_value, self.device),
                # Note: tensor_meta is not populated for traced frontend.
                # DTensor support requires manual PipelineStage frontend.
            )

        # Convert to tuple for convenience in get_ops and retrieve tensor
        grad_recv_info_tuple = tuple(grad_recv_info.values())
        logger.debug("%s Grad recv info: %s", self.log_prefix, grad_recv_info_tuple)
        return grad_recv_info_tuple


# A helper function to create a pipeline stage based on traced pipeline information
def build_stage(
    stage_module: torch.nn.Module,
    stage_index: int,
    pipe_info: PipeInfo,
    device: torch.device,
    group: dist.ProcessGroup | None = None,
) -> _PipelineStage:
    """
    Create a pipeline stage given a stage_module to be wrapped by this stage
    and pipeline information.

    Args:
        stage_module (torch.nn.Module): the module to be wrapped by this stage
        stage_index (int): the index of this stage in the pipeline
        pipe_info (PipeInfo): information about the pipeline, can be retrieved by `pipe.info()`
        device (torch.device): the device to be used by this stage
        group (Optional[dist.ProcessGroup]): the process group to be used by this stage

    Returns:
        _PipelineStage: a pipeline stage that can run with `PipelineSchedules`.
    """
    return _PipelineStage(
        stage_module,
        stage_index,
        pipe_info,
        device,
        group,
    )


class PipelineStage(_PipelineStageBase):
    """
    A class representing a pipeline stage in a pipeline parallelism setup.

    PipelineStage assumes sequential partitioning of the model, i.e. the model is split into chunks where outputs from
    one chunk feed into inputs of the next chunk, with no skip connections.

    PipelineStage supports both static and dynamic metadata inference:

    **Static Metadata Inference:**

    1. **Plain Tensor Mode** (input_args and output_args provided, no DTensors):
       - Gradient shapes are inferred from tensor shapes
       - input_grads/output_grads are ignored if provided

    2. **DTensor Mode** (input_args and output_args provided with DTensors, plus input_grads and output_grads):
       - All four arguments must be provided as tuples (use tuple of Nones for grads if not required)
       - For each DTensor input/output with requires_grad=True, corresponding grad must be DTensor
       - Mesh is extracted directly from provided DTensors

    **Dynamic Metadata Inference:**

    - If neither input_args nor output_args provided: Full runtime inference
    - If DTensors present but grads not fully specified: Deferred mode (forward static, backward dynamic)

    Args:
        submodule (nn.Module): The PyTorch module wrapped by this stage.
        stage_index (int): The ID of this stage.
        num_stages (int): The total number of stages.
        device (torch.device): The device where this stage is located.
        input_args (Union[torch.Tensor, DTensor, Tuple], optional): The input arguments for the submodule.
            When DTensors are provided, their mesh is extracted and cached in metadata.
        output_args (Union[torch.Tensor, DTensor, Tuple], optional): The output arguments for the submodule.
            When DTensors are provided, their mesh is extracted and cached in metadata.
        output_grads (Union[torch.Tensor, DTensor, Tuple], optional): The gradient of outputs (received from next stage).
            Required for static backward metadata when using DTensors. Must be tuple (use Nones for non-grad tensors).
        input_grads (Union[torch.Tensor, DTensor, Tuple], optional): The gradient of inputs (sent to previous stage).
            Required for static backward metadata when using DTensors. Must be tuple (use Nones for non-grad tensors).
        group (dist.ProcessGroup, optional): The process group for distributed training. If None, default group.
        dw_builder (Optional[Callable[[], Callable[..., None]]): If provided, dw_builder will build a new dw_runner function
            that will the W action (input weights) for F, I, W (Fwd, Input, Weight) zero bubble schedules.
        get_mesh (Callable[[tuple[str, ...], tuple[int, ...] | None], DeviceMesh], optional): A function that returns
            a DeviceMesh given mesh dimension names and optional layout. Required for dynamic/deferred DTensor inference.
            The function signature is: (dim_names: tuple[str, ...], layout: tuple[int, ...] | None) -> DeviceMesh.
            Ignored if static DTensor metadata is fully specified (mesh extracted from provided DTensors).
    """

    # Type alias for mesh provider function
    MeshProvider = Callable[[tuple[str, ...], tuple[int, ...] | None], DeviceMesh]

    def __init__(
        self,
        submodule: nn.Module,
        stage_index: int,
        num_stages: int,
        device: torch.device,
        input_args: torch.Tensor | tuple[torch.Tensor, ...] | None = None,
        output_args: torch.Tensor | tuple[torch.Tensor, ...] | None = None,
        output_grads: torch.Tensor | tuple[torch.Tensor, ...] | None = None,
        input_grads: torch.Tensor | tuple[torch.Tensor, ...] | None = None,
        group: dist.ProcessGroup | None = None,
        dw_builder: Callable[[], Callable[..., None]] | None = None,
        get_mesh: MeshProvider | None = None,
    ):
        super().__init__(submodule, stage_index, num_stages, device, group, dw_builder)
        self.inputs: list[torch.Tensor] | None = None
        self.inputs_meta: tuple[torch.Tensor, ...] | None = None

        # Mesh provider function for looking up DeviceMesh by dim_names (used in dynamic/deferred mode)
        self.get_mesh = get_mesh

        # ====================================================================
        # Metadata storage (unified TensorMeta fields)
        # These store extracted metadata from static args or are populated
        # during runtime inference. After _prepare_infra completes, DTensor
        # metadata is attached to _RecvInfo objects for DTensor reconstruction.
        # Each entry can be either _TensorMeta (plain tensor) or _DTensorMeta.
        # ====================================================================
        self._inputs_tensor_meta: tuple[TensorMeta | None, ...] | None = None
        self._outputs_tensor_meta: tuple[TensorMeta | None, ...] | None = None
        self._inputs_grad_tensor_meta: tuple[TensorMeta | None, ...] | None = None
        self._outputs_grad_tensor_meta: tuple[TensorMeta | None, ...] | None = None

        # ====================================================================
        # Normalize all args to tuples
        # ====================================================================
        input_args_tuple = normalize_to_tuple(input_args)
        output_args_tuple = normalize_to_tuple(output_args)
        input_grads_tuple = normalize_to_tuple(input_grads)
        output_grads_tuple = normalize_to_tuple(output_grads)

        # ====================================================================
        # Determine inference mode
        # ====================================================================
        self._inference_mode = determine_inference_mode(
            stage_index,
            input_args_tuple,
            output_args_tuple,
            input_grads_tuple,
            output_grads_tuple,
        )

        logger.debug(
            "%s Inference mode: %s",
            self.log_prefix,
            self._inference_mode.value,
        )

        # ====================================================================
        # Extract metadata based on mode
        # ====================================================================
        if self._inference_mode == InferenceMode.STATIC_PLAIN_TENSOR:
            # Type checker: we know these are not None because of mode detection
            assert input_args_tuple is not None  # noqa: S101
            assert output_args_tuple is not None  # noqa: S101
            self._setup_static_plain_tensor_mode(input_args_tuple, output_args_tuple)

        elif self._inference_mode == InferenceMode.STATIC_DTENSOR:
            # Type checker: we know these are not None because of mode detection
            assert input_args_tuple is not None  # noqa: S101
            assert output_args_tuple is not None  # noqa: S101
            assert input_grads_tuple is not None  # noqa: S101
            assert output_grads_tuple is not None  # noqa: S101
            self._setup_static_dtensor_mode(
                input_args_tuple,
                output_args_tuple,
                input_grads_tuple,
                output_grads_tuple,
            )

        elif self._inference_mode == InferenceMode.DEFERRED:
            # Type checker: we know these are not None because of mode detection
            assert input_args_tuple is not None  # noqa: S101
            assert output_args_tuple is not None  # noqa: S101
            self._setup_deferred_mode(input_args_tuple, output_args_tuple)

        # DYNAMIC mode: no setup needed at construction, all done at runtime

        # Buffers used in backwards send/recv, allocated later
        self.outputs_grad: list[torch.Tensor] = []

        # Debug logging
        self._log_init_summary()

    def _setup_static_plain_tensor_mode(
        self,
        input_args: tuple[torch.Tensor, ...],
        output_args: tuple[torch.Tensor, ...],
    ) -> None:
        """
        Setup for Static Plain Tensor mode (no DTensors).

        Extracts tensor metadata for grad shape inference and configures
        inputs_meta and outputs_meta for buffer allocation.
        """

        # Extract tensor metadata for grad inference (shape, stride, dtype, requires_grad)
        self._inputs_tensor_meta = tuple(_TensorMeta.from_tensor(a) for a in input_args)
        self._outputs_tensor_meta = tuple(
            _TensorMeta.from_tensor(a) for a in output_args
        )

        # For buffer allocation, convert to meta tensors
        self.inputs_meta = tuple(a.to("meta") for a in input_args)
        outputs_meta = tuple(a.to("meta") for a in output_args)
        self._configure_outputs_meta(outputs_meta)

        logger.debug(
            "%s Static plain tensor mode: %d inputs, %d outputs",
            self.log_prefix,
            len(input_args),
            len(output_args),
        )

    def _setup_static_dtensor_mode(
        self,
        input_args: tuple[torch.Tensor, ...],
        output_args: tuple[torch.Tensor, ...],
        input_grads: tuple[torch.Tensor | None, ...],
        output_grads: tuple[torch.Tensor | None, ...],
    ) -> None:
        """
        Setup for Static DTensor mode (DTensors present, all 4 args provided).

        Validates DTensor↔grad correspondence and extracts all metadata statically.
        """

        # Validate DTensor↔grad correspondence
        validate_static_dtensor_grad_correspondence(
            self.stage_index, "input_args", "input_grads", input_args, input_grads
        )
        validate_static_dtensor_grad_correspondence(
            self.stage_index, "output_args", "output_grads", output_args, output_grads
        )

        # Populate mesh cache from user-provided DTensors
        self._mesh_cache.update(extract_mesh_cache_entries(input_args))
        self._mesh_cache.update(extract_mesh_cache_entries(output_args))
        self._mesh_cache.update(extract_mesh_cache_entries(input_grads))
        self._mesh_cache.update(extract_mesh_cache_entries(output_grads))

        # Extract forward metadata (both DTensor and plain tensor)
        self._inputs_tensor_meta = tuple(
            _DTensorMeta.from_dtensor(a)
            if isinstance(a, DTensor)
            else _TensorMeta.from_tensor(a)
            for a in input_args
        )
        self._outputs_tensor_meta = tuple(
            _DTensorMeta.from_dtensor(a)
            if isinstance(a, DTensor)
            else _TensorMeta.from_tensor(a)
            for a in output_args
        )

        # Extract backward metadata (None for tensors that don't require grad)
        self._inputs_grad_tensor_meta = tuple(
            _DTensorMeta.from_dtensor(g)
            if isinstance(g, DTensor)
            else (_TensorMeta.from_tensor(g) if g is not None else None)
            for g in input_grads
        )
        self._outputs_grad_tensor_meta = tuple(
            _DTensorMeta.from_dtensor(g)
            if isinstance(g, DTensor)
            else (_TensorMeta.from_tensor(g) if g is not None else None)
            for g in output_grads
        )

        # For buffer allocation, use local tensor shapes (extract local for DTensors)
        self.inputs_meta = tuple(
            a.to_local().to("meta") if isinstance(a, DTensor) else a.to("meta")
            for a in input_args
        )
        outputs_meta = tuple(
            a.to_local().to("meta") if isinstance(a, DTensor) else a.to("meta")
            for a in output_args
        )
        self._configure_outputs_meta(outputs_meta)

        # Log get_mesh warning if provided (not needed for static DTensor mode)
        if self.get_mesh is not None:
            logger.warning(
                "%s get_mesh function provided but full static DTensor metadata specified. "
                "Mesh will be obtained from provided DTensors; get_mesh will be ignored.",
                self.log_prefix,
            )

        logger.debug(
            "%s Static DTensor mode: %d inputs (%d DTensor), %d outputs (%d DTensor)",
            self.log_prefix,
            len(input_args),
            sum(1 for m in self._inputs_tensor_meta if m is not None),
            len(output_args),
            sum(1 for m in self._outputs_tensor_meta if m is not None),
        )

    def _setup_deferred_mode(
        self,
        input_args: tuple[torch.Tensor, ...],
        output_args: tuple[torch.Tensor, ...],
    ) -> None:
        """
        Setup for Deferred mode (DTensors present, but grads not fully provided).

        Extracts forward metadata statically, backward metadata deferred to runtime.
        """
        # Populate mesh cache from user-provided DTensors
        self._mesh_cache.update(extract_mesh_cache_entries(input_args))
        self._mesh_cache.update(extract_mesh_cache_entries(output_args))

        # Extract forward metadata (both DTensor and plain tensor)
        self._inputs_tensor_meta = tuple(
            _DTensorMeta.from_dtensor(a)
            if isinstance(a, DTensor)
            else _TensorMeta.from_tensor(a)
            for a in input_args
        )
        self._outputs_tensor_meta = tuple(
            _DTensorMeta.from_dtensor(a)
            if isinstance(a, DTensor)
            else _TensorMeta.from_tensor(a)
            for a in output_args
        )

        # For buffer allocation, use local tensor shapes
        self.inputs_meta = tuple(
            a.to_local().to("meta") if isinstance(a, DTensor) else a.to("meta")
            for a in input_args
        )
        outputs_meta = tuple(
            a.to_local().to("meta") if isinstance(a, DTensor) else a.to("meta")
            for a in output_args
        )
        self._configure_outputs_meta(outputs_meta)

        # Validate get_mesh is provided if needed for DTensor reconstruction
        if self.get_mesh is None:
            has_dtensors = has_any_dtensor(input_args) or has_any_dtensor(output_args)
            if has_dtensors:
                logger.warning(
                    "%s DTensors present in deferred mode without get_mesh function. "
                    "get_mesh is required to reconstruct DTensors received via P2P "
                    "(inputs from previous stage, output grads from next stage). "
                    "Provide get_mesh callback or use full static DTensor mode.",
                    self.log_prefix,
                )

        logger.debug(
            "%s Deferred mode: forward metadata extracted, backward deferred to runtime",
            self.log_prefix,
        )

    def _log_init_summary(self) -> None:
        """Log initialization summary."""
        dbg_str = (
            f"Finished pipeline stage init, {self.stage_index=}, {self.is_first=}, "
            f"{self.is_last=}, {self.num_stages=}, "
            f"inference_mode={self._inference_mode.value}, "
        )
        if self.inputs_meta is not None:
            dbg_str += (
                f"inputs: {[inp.shape for inp in self.inputs_meta]}, "
                f"output: {[output.shape for output in self.get_outputs_meta()]}"
            )
        else:
            dbg_str += "running shape-inference at runtime"

        logger.debug(dbg_str)

    def _prepare_metadata_infra(
        self,
        num_microbatches: int,
        args: Optional[Union[tuple[Any, ...], _StageOutputMeta]],
        kwargs: Optional[dict[str, Any]] = None,
        has_backward: bool = False,
        loss_fn: Optional[Callable[..., torch.Tensor]] = None,
        target: Optional[torch.Tensor] = None,
    ) -> Optional[_StageOutputMeta]:
        """
        Unified metadata preparation based on inference mode.

        This method handles all metadata inference modes:
        - STATIC_PLAIN_TENSOR: Use static metadata, infer grad shapes from tensors
        - STATIC_DTENSOR: Use pre-extracted static metadata (no inference)
        - DEFERRED: Use static forward metadata; if has_backward, run dynamic backward
        - DYNAMIC: Run full dynamic inference

        Args:
            num_microbatches: Number of microbatches
            args: Input arguments for the stage
            kwargs: Keyword arguments for the stage
            has_backward: Whether backward pass will be performed
            loss_fn: Loss function (required for last stage backward)
            target: Target tensor for loss computation

        Returns:
            _StageOutputMeta for same-rank stage passing, or None
        """
        fwd_meta_output: _StageOutputMeta | None = None

        if self._inference_mode == InferenceMode.STATIC_PLAIN_TENSOR:
            # Use static metadata directly; no dynamic inference needed
            # For plain tensor mode, grad shapes = output shapes (handled in recv buffer creation)
            logger.debug(
                "%s Using static plain tensor metadata (no dynamic inference)",
                self.log_prefix,
            )

        elif self._inference_mode == InferenceMode.STATIC_DTENSOR:
            # Full static DTensor mode: all metadata already extracted at construction
            # No dynamic inference needed
            logger.debug(
                "%s Using full static DTensor metadata (no dynamic inference)",
                self.log_prefix,
            )

        elif self._inference_mode == InferenceMode.DEFERRED:
            # Deferred mode: forward metadata is static, backward may need inference
            if has_backward:
                # Need dynamic fwd+bwd to build autograd graph and infer grad metadata
                logger.debug(
                    "%s Deferred mode with backward: running dynamic fwd+bwd inference",
                    self.log_prefix,
                )

                # Store static forward metadata for validation
                static_inputs_tensor_meta = self._inputs_tensor_meta
                static_outputs_tensor_meta = self._outputs_tensor_meta

                # Run dynamic forward inference
                fwd_meta_output = self._metadata_inference(args, kwargs, has_backward)

                # Validate dynamic forward against static metadata
                self._validate_forward_against_static(
                    static_inputs_tensor_meta,
                    static_outputs_tensor_meta,
                )
            else:
                # No backward needed: use static forward metadata
                logger.debug(
                    "%s Deferred mode without backward: using static forward metadata",
                    self.log_prefix,
                )

        else:
            # DYNAMIC mode: full runtime inference
            if has_backward:
                # Run dynamic forward with grad enabled
                with torch.enable_grad():
                    fwd_meta_output = self._metadata_inference(
                        args, kwargs, has_backward
                    )
            else:
                # Forward only - run without grad
                with torch.no_grad():
                    fwd_meta_output = self._metadata_inference(
                        args, kwargs, has_backward
                    )

        return fwd_meta_output

    def _validate_forward_against_static(
        self,
        static_inputs_meta: tuple[TensorMeta | None, ...] | None,
        static_outputs_meta: tuple[TensorMeta | None, ...] | None,
    ) -> None:
        """
        Validate dynamically inferred forward metadata against static metadata.

        For DEFERRED mode with has_backward=True, we run dynamic inference to build
        the autograd graph. This method validates that the dynamic results match
        the user's static forward metadata. If mismatch, warn and use dynamic results.

        Args:
            static_inputs_meta: Static input tensor metadata (or None)
            static_outputs_meta: Static output tensor metadata (or None)
        """
        # Validate inputs
        if static_inputs_meta is not None and self._inputs_tensor_meta is not None:
            if len(static_inputs_meta) != len(self._inputs_tensor_meta):
                warnings.warn(
                    f"Stage {self.stage_index}: Static input metadata length "
                    f"({len(static_inputs_meta)}) does not match dynamic length "
                    f"({len(self._inputs_tensor_meta)}). Using dynamic metadata.",
                    UserWarning,
                )
            else:
                for i, (static, dynamic) in enumerate(
                    zip(static_inputs_meta, self._inputs_tensor_meta, strict=True)
                ):
                    if static is not None and dynamic is not None:
                        if not compare_tensor_metadata(
                            f"Stage {self.stage_index} input[{i}]",
                            static,
                            dynamic,
                        ):
                            # Mismatch - dynamic metadata will be used (warning already issued)
                            pass

        # Validate outputs
        if static_outputs_meta is not None and self._outputs_tensor_meta is not None:
            if len(static_outputs_meta) != len(self._outputs_tensor_meta):
                warnings.warn(
                    f"Stage {self.stage_index}: Static output metadata length "
                    f"({len(static_outputs_meta)}) does not match dynamic length "
                    f"({len(self._outputs_tensor_meta)}). Using dynamic metadata.",
                    UserWarning,
                )
            else:
                for i, (static, dynamic) in enumerate(
                    zip(static_outputs_meta, self._outputs_tensor_meta, strict=True)
                ):
                    if static is not None and dynamic is not None:
                        if not compare_tensor_metadata(
                            f"Stage {self.stage_index} output[{i}]",
                            static,
                            dynamic,
                        ):
                            # Mismatch - dynamic metadata will be used (warning already issued)
                            pass

    def _metadata_inference(
        self,
        args: Optional[Union[tuple[Any, ...], _StageOutputMeta]],
        kwargs: Optional[dict[str, Any]] = None,
        has_backward: bool = False,
    ) -> Optional[_StageOutputMeta]:
        """
        Perform runtime inference of input/output metadata (Phase 1: Forward).

        This is Phase 1 of the two-phase metadata inference:
        - Phase 1 (forward): Stages 0 → N transmit forward activation metadata
        - Phase 2 (backward): Stages N → 0 transmit gradient metadata (in _backward_metadata_inference)

        Handles both plain tensors and DTensors.

        Args:
            args: Input arguments for the stage (can be tuple, _StageOutputMeta, or None)
            kwargs: Keyword arguments for the stage
            has_backward: Whether backward metadata inference will be needed.
                         If True, inputs are created with requires_grad=True.
            kwargs: Keyword arguments for the stage
        """
        if kwargs is None:
            kwargs = {}
        if args is None:
            raise AssertionError("Args may be an empty tuple but not None")

        # We skip recv communication if we're the first stage, but also if the previous stage is on the same rank
        # and can pass its output shapes in as args instead of using send/recv.
        if (
            self.is_first
            # if not first stage, then check if prev stage is on the same rank
            or self.stage_index_to_group_rank[self.stage_index - 1] == self.group_rank
        ):
            logger.debug(
                "Metadata inference: stage %s skipping recv, because shape info passed in via `args`",
                self.stage_index,
            )

            # Check if args is a _StageOutputMeta (from same-rank stage passing)
            if isinstance(args, _StageOutputMeta):
                # Extract tensor and DTensor metadata from _StageOutputMeta
                self._inputs_tensor_meta = args.metadata
                args = args.meta_tensors
            elif self.is_first:
                # First stage: args are real tensors/DTensors from user
                # Extract tensor metadata from inputs (DTensor or plain tensor)
                self._inputs_tensor_meta = tuple(
                    _DTensorMeta.from_dtensor(a)
                    if isinstance(a, DTensor)
                    else _TensorMeta.from_tensor(a)
                    for a in args
                    if isinstance(a, (torch.Tensor, DTensor))
                )

                # Convert to meta tensors (extract local for DTensors)
                args = tuple(
                    a.to_local().to("meta") if isinstance(a, DTensor) else a.to("meta")
                    for a in args
                    if isinstance(a, (torch.Tensor, DTensor))
                )
            else:
                # Same-rank non-first stage with plain tuple (legacy path):
                # Can't reliably extract DTensor metadata from passed tensors
                # since they may have been converted to local/meta tensors
                self._inputs_tensor_meta = None
        else:
            # At this point, args should be an empty tuple (not _StageOutputMeta)
            # because _StageOutputMeta is only passed between same-rank stages
            if isinstance(args, _StageOutputMeta):
                num_args = len(args.meta_tensors)
            else:
                num_args = len(args)
            if num_args != 0:
                raise AssertionError(
                    "Can't supply input args for metadata inference on non-first stage"
                )
            objects = [None]
            logger.debug(
                "Metadata inference: stage %s receiving from stage %s",
                self.stage_index,
                self.stage_index - 1,
            )
            dist.recv_object_list(
                objects,
                src=dist.get_global_rank(
                    self.group or dist.distributed_c10d._get_default_group(),
                    self.stage_index_to_group_rank[self.stage_index - 1],
                ),
                group=self.group,
                device=self.device,
                use_batch=True,
            )
            recv_obj = objects[0]
            if isinstance(recv_obj, tuple):
                # Legacy path: plain tuple of meta tensors
                # Can't reliably extract DTensor metadata from received tensors
                # since DTensors are converted to local tensors before P2P send
                args = recv_obj
                self._inputs_tensor_meta = None
            elif hasattr(recv_obj, "meta_tensors") and hasattr(recv_obj, "metadata"):
                # New path: _StageOutputMeta with both tensor and DTensor metadata
                # Use cast since hasattr checks confirmed the type

                recv_meta = cast(_StageOutputMeta, recv_obj)
                args = recv_meta.meta_tensors
                self._inputs_tensor_meta = recv_meta.metadata
            else:
                raise AssertionError(
                    f"Expected tuple or _StageOutputMeta, got {type(recv_obj)}"
                )

        # cache input shapes for use during recv buffer allocation
        self.inputs_meta = args

        # Create meta tensors for forward pass (needed for grad computation)
        # Use meta device to avoid allocating actual GPU memory during inference
        # The requires_grad status comes from:
        # - First stage: user-provided input tensor's requires_grad
        # - Non-first stage: _inputs_tensor_meta received from previous stage
        fwd_inputs = []
        for idx, x in enumerate(args):
            if isinstance(x, torch.Tensor):
                # Get requires_grad from tensor metadata if available, else from tensor itself
                input_meta = (
                    self._inputs_tensor_meta[idx]
                    if (
                        self._inputs_tensor_meta is not None
                        and idx < len(self._inputs_tensor_meta)
                    )
                    else None
                )
                if input_meta is not None:
                    needs_grad = input_meta.requires_grad
                else:
                    needs_grad = x.requires_grad
                inp = torch.empty_like(x, device="meta", requires_grad=needs_grad)
                fwd_inputs.append(inp)
            else:
                fwd_inputs.append(x)
        fwd_inputs = tuple(fwd_inputs)

        # Run forward WITH grad enabled for backward metadata inference
        # Note: Using meta tensors, so this is just for tracing computation graph
        with torch.enable_grad():
            outputs = self.submod(*fwd_inputs, **kwargs)

        # if single tensor, convert so it is always a list
        if isinstance(outputs, torch.Tensor):
            outputs = (outputs,)
        elif isinstance(outputs, list):
            outputs = tuple(outputs)

        # Extract per-output tensor metadata (DTensor or plain tensor)
        self._outputs_tensor_meta = tuple(
            _DTensorMeta.from_dtensor(o)
            if isinstance(o, DTensor)
            else _TensorMeta.from_tensor(o)
            for o in outputs
        )

        # Track if ANY output is a DTensor
        has_any_dtensor = any(
            isinstance(m, _DTensorMeta) for m in self._outputs_tensor_meta
        )

        # For communication, extract local tensors from DTensors
        outputs_meta = tuple(
            o.to_local().to("meta") if isinstance(o, DTensor) else o.to("meta")
            for o in outputs
        )

        logger.debug(
            "Metadata inference: stage %s inputs %s, outputs %s, has_dtensor=%s",
            self.stage_index,
            self.inputs_meta,
            outputs_meta,
            has_any_dtensor,
        )
        self._configure_outputs_meta(outputs_meta)

        # Passing outputs to the next stage:
        # two cases-
        # 1. Usually: use send/recv communication to pass the output
        # 2. Special case: for V-schedules, 2 'adjacent' stages (e.g. stage 3, 4 in an 8-stage 4-rank V)
        #    pass their shape info via return value and function args rather than send/recv.
        if (
            self.is_last
            # if not last stage, then check if next stage is on the same rank
            or self.stage_index_to_group_rank[self.stage_index + 1] == self.group_rank
        ):
            # Case (2) above: pass shape info via return value and caller passes it as args to next stage's
            # _metadata_inference call. Include DTensor metadata so next stage can reconstruct DTensors.
            logger.debug(
                "Metadata inference: stage %s skipping send to next stage",
                self.stage_index,
            )
            # Return _StageOutputMeta so next stage receives DTensor metadata
            fwd_meta_result = _StageOutputMeta(
                meta_tensors=outputs_meta,
                metadata=self._outputs_tensor_meta,
            )
        else:
            # Case (1): send shapes via send operation, and ensure not to return it to the caller
            logger.debug(
                "Metadata inference: stage %s sending to stage %s",
                self.stage_index,
                self.stage_index + 1,
            )
            # Send both tensor metadata and DTensor metadata
            send_obj = _StageOutputMeta(
                meta_tensors=outputs_meta,
                metadata=self._outputs_tensor_meta,
            )
            dist.send_object_list(
                [send_obj],
                dst=dist.get_global_rank(
                    self.group or dist.distributed_c10d._get_default_group(),
                    self.stage_index_to_group_rank[self.stage_index + 1],
                ),
                group=self.group,
                device=self.device,
                use_batch=True,
            )
            fwd_meta_result = _StageOutputMeta(
                meta_tensors=tuple(),
                metadata=tuple(),
            )

        # Store outputs and inputs for backward metadata inference
        self._fwd_outputs_for_bwd_meta = outputs
        self._fwd_inputs_for_bwd_meta = fwd_inputs

        # Clear transient output DTensor metadata - now sent/returned in _StageOutputMeta
        self._outputs_tensor_meta = None

        return fwd_meta_result

    def _backward_metadata_inference(
        self,
        loss_fn: Callable[..., torch.Tensor] | None = None,
        target: torch.Tensor | None = None,
        received_grad_meta: _StageGradMeta | None = None,
    ) -> "_StageGradMeta | None":
        """
        Perform backward metadata inference (Phase 2: Backward).

        This is Phase 2 of the two-phase metadata inference for DEFERRED mode:
        - Phase 1 (forward): Stages 0 → N transmit forward activation metadata
        - Phase 2 (backward): Stages N → 0 transmit gradient metadata

        This function is ONLY called in DEFERRED mode, meaning:
        - Forward metadata (input_args, output_args) was provided with DTensors
        - Gradient metadata (input_grads, output_grads) was NOT provided
        - We need to infer gradient metadata by running backward

        The last stage runs backward using loss_fn and target, then propagates
        gradient metadata to previous stages. Each stage uses torch.autograd.grad
        to compute gradient placements.

        Args:
            loss_fn: Loss function (required for last stage only)
            target: Target tensor for loss computation (required for last stage only)
            received_grad_meta: Gradient metadata received from next stage (for non-last stages)

        Returns:
            _StageGradMeta to be sent to previous stage, or None for first stage
        """
        outputs = getattr(self, "_fwd_outputs_for_bwd_meta", None)
        fwd_inputs = getattr(self, "_fwd_inputs_for_bwd_meta", None)

        if outputs is None or fwd_inputs is None:
            raise RuntimeError(
                "Backward metadata inference requires forward metadata inference to be run first"
            )

        # Get tensor inputs that require gradients
        tensor_inputs = [
            inp
            for inp in fwd_inputs
            if isinstance(inp, (torch.Tensor, DTensor)) and inp.requires_grad
        ]

        # For last stage: compute loss and infer input grad metadata directly
        # No need for output grad metadata since last stage doesn't receive from anyone
        if self.is_last:
            if loss_fn is None or target is None:
                raise RuntimeError(
                    f"Stage {self.stage_index}: Both loss_fn and target are required for "
                    "backward metadata inference on last stage. Provide a target tensor "
                    "(can be a meta tensor with correct shape/dtype) to enable "
                    "accurate gradient placement inference."
                )

            # Compute loss
            loss = loss_fn(outputs[0] if len(outputs) == 1 else outputs, target)

            # Last stage doesn't receive gradients from anyone, so output grad meta is not needed
            # for reconstruction. We set it to None.
            self._outputs_grad_tensor_meta = None

            # Compute input gradients directly (single autograd.grad call, no retain_graph needed)
            if tensor_inputs:
                input_grads = torch.autograd.grad(
                    outputs=loss,
                    inputs=tensor_inputs,
                    allow_unused=True,
                )
                self._inputs_grad_tensor_meta = tuple(
                    extract_tensor_meta(g) if isinstance(g, torch.Tensor) else None
                    for g in input_grads
                )
            else:
                self._inputs_grad_tensor_meta = tuple()

        else:
            # Non-last stage: receive grad metadata from next stage
            if self.stage_index_to_group_rank[self.stage_index + 1] == self.group_rank:
                # Same-rank: grad metadata passed via argument
                if received_grad_meta is not None:
                    self._outputs_grad_tensor_meta = received_grad_meta.input_grad_metas
                else:
                    self._outputs_grad_tensor_meta = None
            else:
                # Different rank: receive via P2P
                objects = [None]
                logger.debug(
                    "Backward metadata inference: stage %s receiving grad meta from stage %s",
                    self.stage_index,
                    self.stage_index + 1,
                )
                dist.recv_object_list(
                    objects,
                    src=dist.get_global_rank(
                        self.group or dist.distributed_c10d._get_default_group(),
                        self.stage_index_to_group_rank[self.stage_index + 1],
                    ),
                    group=self.group,
                    device=self.device,
                    use_batch=True,
                )
                recv_grad_meta = objects[0]
                if isinstance(recv_grad_meta, _StageGradMeta):
                    # The input grads of next stage = output grads of this stage
                    self._outputs_grad_tensor_meta = recv_grad_meta.input_grad_metas
                else:
                    self._outputs_grad_tensor_meta = None

            # Compute input gradients for non-last stages
            # Use dummy grad_outputs (ones_like) to trigger backward computation
            # This preserves DTensor placements accurately
            if tensor_inputs and outputs:
                output_tensors: list[torch.Tensor] = [
                    o for o in outputs if isinstance(o, (torch.Tensor, DTensor))
                ]
                if output_tensors:
                    grad_outputs = [torch.ones_like(o) for o in output_tensors]
                    input_grads = torch.autograd.grad(
                        outputs=output_tensors,
                        inputs=tensor_inputs,
                        grad_outputs=grad_outputs,
                        allow_unused=True,
                    )
                    self._inputs_grad_tensor_meta = tuple(
                        extract_tensor_meta(g) if isinstance(g, torch.Tensor) else None
                        for g in input_grads
                    )
                else:
                    self._inputs_grad_tensor_meta = tuple()
            else:
                self._inputs_grad_tensor_meta = tuple()

        # Create grad meta to send to previous stage
        grad_meta = _StageGradMeta(
            input_grad_metas=self._inputs_grad_tensor_meta,
            output_grad_metas=self._outputs_grad_tensor_meta or tuple(),
        )

        # Note: We do NOT clear _inputs_grad_tensor_meta here because it's needed
        # for _validate_bwd_output during runtime backward validation.
        # The metadata is also captured in grad_meta for sending to previous stage.

        # Clean up temporary storage
        if hasattr(self, "_fwd_outputs_for_bwd_meta"):
            del self._fwd_outputs_for_bwd_meta
        if hasattr(self, "_fwd_inputs_for_bwd_meta"):
            del self._fwd_inputs_for_bwd_meta

        # Send grad metadata to previous stage
        if self.is_first:
            # First stage: no previous stage to send to
            logger.debug(
                "Backward metadata inference: stage %s is first, not sending grad meta",
                self.stage_index,
            )
            return None
        elif self.stage_index_to_group_rank[self.stage_index - 1] == self.group_rank:
            # Same-rank: return grad metadata for caller to pass
            logger.debug(
                "Backward metadata inference: stage %s returning grad meta for same-rank prev stage",
                self.stage_index,
            )
            return grad_meta
        else:
            # Different rank: send via P2P
            logger.debug(
                "Backward metadata inference: stage %s sending grad meta to stage %s",
                self.stage_index,
                self.stage_index - 1,
            )
            dist.send_object_list(
                [grad_meta],
                dst=dist.get_global_rank(
                    self.group or dist.distributed_c10d._get_default_group(),
                    self.stage_index_to_group_rank[self.stage_index - 1],
                ),
                group=self.group,
                device=self.device,
                use_batch=True,
            )
            return None

    def _run_backward_phase(
        self,
        num_microbatches: int,
        loss_fn: Callable[..., torch.Tensor] | None = None,
        target: torch.Tensor | None = None,
        received_grad_meta: "_StageGradMeta | None" = None,
    ) -> "_StageGradMeta | None":
        """
        Run backward metadata inference and prepare backward infrastructure.

        This method is called separately from _prepare_infra for multi-stage
        schedules (V-schedules) where backward metadata needs to propagate
        in reverse order.

        For different inference modes:
        - STATIC_PLAIN_TENSOR: No DTensor grad metadata, use tensor shapes
        - STATIC_DTENSOR: Use pre-extracted static metadata, validate against received
        - DEFERRED/DYNAMIC: Run backward metadata inference

        Args:
            num_microbatches: Number of microbatches
            loss_fn: Loss function for last stage
            target: Target tensor for last stage
            received_grad_meta: Gradient metadata received from the next stage
                (for same-rank V-schedule stages)

        Returns:
            _StageGradMeta to be passed to the previous stage if same-rank,
            None otherwise (P2P send handles cross-rank communication)
        """
        grad_meta_result: _StageGradMeta | None = None

        # Determine if we have static backward metadata based on inference mode
        has_static_bwd_meta = self._inference_mode in (
            InferenceMode.STATIC_PLAIN_TENSOR,
            InferenceMode.STATIC_DTENSOR,
        )

        if not has_static_bwd_meta:
            # DEFERRED or DYNAMIC mode: run backward metadata inference
            grad_meta_result = self._backward_metadata_inference(
                loss_fn=loss_fn,
                target=target,
                received_grad_meta=received_grad_meta,
            )
        elif (
            received_grad_meta is not None
            and self._inference_mode == InferenceMode.STATIC_DTENSOR
        ):
            # STATIC_DTENSOR mode: validate received metadata against static
            # The received input_grad_metas from next stage should match our static output_grad_metas
            # (next stage's input grads = this stage's output grads)
            if received_grad_meta.input_grad_metas and self._outputs_grad_tensor_meta:
                if len(received_grad_meta.input_grad_metas) != len(
                    self._outputs_grad_tensor_meta
                ):
                    raise PipeliningDTensorError(
                        f"Stage {self.stage_index}: Received grad metadata length "
                        f"({len(received_grad_meta.input_grad_metas)}) does not match "
                        f"static output_grads metadata length ({len(self._outputs_grad_tensor_meta)})"
                    )
                for i, (received, static) in enumerate(
                    zip(
                        received_grad_meta.input_grad_metas,
                        self._outputs_grad_tensor_meta,
                        strict=True,
                    )
                ):
                    if received is not None and static is not None:
                        # Only compare DTensor-specific attributes if both are _DTensorMeta
                        if isinstance(received, _DTensorMeta) and isinstance(
                            static, _DTensorMeta
                        ):
                            if received.placements != static.placements:
                                raise PipeliningDTensorError(
                                    f"Stage {self.stage_index}: Received grad metadata at position {i} "
                                    f"has placement mismatch with static output_grads. "
                                    f"Received: {received.placements}, Static: {static.placements}. "
                                    "Ensure your static output_grads match the actual gradient placements "
                                    "from the next stage."
                                )
                            if received.global_shape != static.global_shape:
                                raise PipeliningDTensorError(
                                    f"Stage {self.stage_index}: Received grad metadata at position {i} "
                                    f"has shape mismatch with static output_grads. "
                                    f"Received: {received.global_shape}, Static: {static.global_shape}."
                                )
                        elif isinstance(received, _TensorMeta) and isinstance(
                            static, _TensorMeta
                        ):
                            # Compare plain tensor metadata
                            if received.shape != static.shape:
                                raise PipeliningShapeError(
                                    f"Stage {self.stage_index}: Received grad metadata at position {i} "
                                    f"has shape mismatch with static output_grads. "
                                    f"Received: {received.shape}, Static: {static.shape}."
                                )
                        elif type(received) is not type(static):
                            # Type mismatch - one is DTensor meta, other is plain
                            raise PipeliningDTensorError(
                                f"Stage {self.stage_index}: Received grad metadata at position {i} "
                                f"has type mismatch with static output_grads. "
                                f"Received: {type(received).__name__}, Static: {type(static).__name__}."
                            )

            # For same-rank V-schedules, propagate our input grad meta to prev stage
            grad_meta_result = _StageGradMeta(
                input_grad_metas=self._inputs_grad_tensor_meta or (),
                output_grad_metas=self._outputs_grad_tensor_meta or (),
            )
        elif self._inference_mode == InferenceMode.STATIC_PLAIN_TENSOR:
            # STATIC_PLAIN_TENSOR mode: no DTensor metadata, just pass empty grad meta
            grad_meta_result = _StageGradMeta(
                input_grad_metas=(),
                output_grad_metas=(),
            )

        # Create gradient receive info
        self._prepare_backward_infra(num_microbatches)

        return grad_meta_result

    def _prepare_infra(
        self,
        num_microbatches: int,
        args: Optional[Union[tuple[Any, ...], _StageOutputMeta]],
        kwargs: Optional[dict[str, Any]] = None,
        has_backward: bool = False,
        loss_fn: Optional[Callable[..., torch.Tensor]] = None,
        target: Optional[torch.Tensor] = None,
        skip_backward_phase: bool = False,
    ) -> Optional[_StageOutputMeta]:
        """
        Prepare the stage infrastructure for forward and backward passes.

        This method handles all metadata inference modes (STATIC_PLAIN_TENSOR,
        STATIC_DTENSOR, DEFERRED, DYNAMIC) through the unified _prepare_metadata_infra
        method.

        Args:
            num_microbatches: Number of microbatches to prepare for
            args: Input arguments for the stage
            kwargs: Keyword arguments for the stage
            has_backward: Whether backward pass will be performed
            loss_fn: Loss function (required for last stage backward)
            target: Target tensor for loss computation (required for last stage backward)
            skip_backward_phase: If True, skip backward metadata inference and backward
                infra preparation. This is used for multi-stage schedules where backward
                metadata needs to be propagated in reverse order separately.
        """
        if num_microbatches is None:
            raise AssertionError("num_microbatches must be provided")

        # Use unified metadata preparation based on inference mode
        fwd_meta_output: _StageOutputMeta | None = None

        # Only run metadata inference if not already set (for DYNAMIC/DEFERRED modes)
        if self.inputs_meta is None or self._inference_mode == InferenceMode.DYNAMIC:
            fwd_meta_output = self._prepare_metadata_infra(
                num_microbatches=num_microbatches,
                args=args,
                kwargs=kwargs,
                has_backward=has_backward,
                loss_fn=loss_fn,
                target=target,
            )
        elif self._inference_mode == InferenceMode.DEFERRED and has_backward:
            # For DEFERRED mode with backward, we need dynamic fwd+bwd inference
            fwd_meta_output = self._prepare_metadata_infra(
                num_microbatches=num_microbatches,
                args=args,
                kwargs=kwargs,
                has_backward=has_backward,
                loss_fn=loss_fn,
                target=target,
            )
        else:
            # For STATIC modes, metadata is already set - just log
            logger.debug(
                "%s Using static metadata (mode: %s)",
                self.log_prefix,
                self._inference_mode.value,
            )

        if self.inputs_meta is None:
            raise AssertionError(
                "Expected inputs_meta to be set after metadata preparation"
            )

        # Receive info during forward
        for chunk_id in range(num_microbatches):
            if not self.is_first:
                # We assume that we always receive from stage - 1
                recv_infos = tuple(
                    _RecvInfo(
                        f"recv_for_{self.stage_index}_from_{self.stage_index - 1}",
                        self.stage_index - 1,
                        _make_tensor_from_meta(inp, self.device),
                        tensor_meta=(
                            self._inputs_tensor_meta[idx]
                            if self._inputs_tensor_meta is not None
                            else None
                        ),
                    )
                    for idx, inp in enumerate(self.inputs_meta)
                )
                # Set requires_grad for receive buffers based on tensor metadata
                # Only set requires_grad=True if backward pass is needed AND the
                # tensor actually requires gradients (from metadata or meta tensor)
                if has_backward:
                    for idx, r in enumerate(recv_infos):
                        input_meta = (
                            self._inputs_tensor_meta[idx]
                            if (
                                self._inputs_tensor_meta is not None
                                and idx < len(self._inputs_tensor_meta)
                            )
                            else None
                        )
                        if input_meta is not None:
                            # Use requires_grad from tensor metadata
                            r.buffer.requires_grad_(input_meta.requires_grad)
                        elif self.inputs_meta is not None and idx < len(
                            self.inputs_meta
                        ):
                            # Fallback: use requires_grad from meta tensor
                            r.buffer.requires_grad_(self.inputs_meta[idx].requires_grad)
                        else:
                            # Last resort fallback: assume True for backward
                            r.buffer.requires_grad_(True)

                self.args_recv_info[chunk_id] = recv_infos
            else:
                self.args_recv_info[chunk_id] = tuple(
                    _RootArgPlaceholder(i) for i in self.inputs_meta
                )

        # Note: Do NOT clear _inputs_tensor_meta here for static modes
        # as it may still be needed. For dynamic mode, it was populated
        # during inference and is now attached to _RecvInfo objects.
        if self._inference_mode == InferenceMode.DYNAMIC:
            self._inputs_tensor_meta = None

        # Send info during forward for each activation
        # only need the rank that is being sent to
        self.act_send_info: dict[int, list] = {}

        for idx in range(len(self.get_outputs_meta())):
            # We assume we always send to stage + 1
            if not self.is_last:
                self.act_send_info[idx] = [self.stage_index + 1]
            else:
                self.act_send_info[idx] = []

        # Prepare backward infrastructure if needed
        if has_backward and not skip_backward_phase:
            # Determine if we need dynamic backward inference based on mode
            needs_dynamic_bwd = self._inference_mode in (
                InferenceMode.DYNAMIC,
                InferenceMode.DEFERRED,
            )

            # For STATIC modes, backward metadata is already set
            if needs_dynamic_bwd:
                # Backward metadata inference was already done in _prepare_metadata_infra
                # for DEFERRED mode, or will be done here for DYNAMIC mode
                if self._inference_mode == InferenceMode.DYNAMIC:
                    # Dynamic mode backward inference
                    self._backward_metadata_inference(
                        loss_fn=loss_fn,
                        target=target,
                    )

            # Create gradient receive info
            self._prepare_backward_infra(num_microbatches)

        return fwd_meta_output

    def _create_grad_recv_info(
        self,
        act_send_info: dict,
    ) -> tuple[_RecvInfo, ...]:
        grad_recv_info: tuple[_RecvInfo, ...] = ()
        if not self.is_last:
            # Receiving gradients from multiple sources is not supported
            # hence we only take the first destination
            grad_recv_info = tuple(
                _RecvInfo(
                    f"recv_grad_for_{self.stage_index}_from_{dst_list[0]}",
                    dst_list[0],
                    _make_tensor_from_meta(self.get_outputs_meta()[idx], self.device),
                    tensor_meta=(
                        self._outputs_grad_tensor_meta[idx]
                        if self._outputs_grad_tensor_meta is not None
                        else None
                    ),
                )
                for idx, dst_list in act_send_info.items()
            )
        return grad_recv_info
