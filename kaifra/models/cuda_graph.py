"""Bounded CUDA graph replay for a single model-owner thread."""

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

import torch


@dataclass
class _Capture:
    graph: torch.cuda.CUDAGraph
    inputs: torch.Tensor
    hidden: torch.Tensor


class DecodeGraphs:
    """Cache decoder graphs by physical slots and attention length."""

    def __init__(self, device: torch.device):
        self.device = device
        self._entries: OrderedDict[tuple[tuple[int, ...], int, bool], _Capture] = (
            OrderedDict()
        )
        self.captures = 0
        self.replays = 0
        self.evictions = 0

    def clear(self) -> None:
        self._entries.clear()

    def metrics(self) -> dict[str, int]:
        return {
            "cuda_graph_captures_total": self.captures,
            "cuda_graph_replays_total": self.replays,
            "cuda_graph_evictions_total": self.evictions,
            "cuda_graph_entries": len(self._entries),
        }

    def run(
        self,
        key: tuple[tuple[int, ...], int, bool],
        inputs: torch.Tensor,
        forward: Callable[[torch.Tensor], torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        entry = self._entries.get(key)
        if entry is None:
            # Bound graph-private allocator pools even when slot ranges churn.
            if len(self._entries) >= 8:
                self._entries.popitem(last=False)
                self.evictions += 1
            entry = self._capture(inputs, forward)
            self._entries[key] = entry
            self.captures += 1
        else:
            self._entries.move_to_end(key)
            entry.inputs.copy_(inputs)
        entry.graph.replay()
        self.replays += 1
        return entry.inputs, entry.hidden

    def _capture(
        self, inputs: torch.Tensor, forward: Callable[[torch.Tensor], torch.Tensor]
    ) -> _Capture:
        with torch.cuda.device(self.device):
            static = inputs.to(self.device)
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                # Warm and replay exactly the same one-token KV writes. Rewriting
                # the current position is idempotent, even in a sliding window.
                forward(static)
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                # Use explicit capture to avoid the global empty_cache() and
                # garbage collection in torch.cuda.graph on every new shape.
                graph.capture_begin()
                try:
                    hidden = forward(static)
                finally:
                    graph.capture_end()
        return _Capture(graph, static, hidden)
