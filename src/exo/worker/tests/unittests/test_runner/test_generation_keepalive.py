"""A runner whose output parser holds tokens back still tells its supervisor it is alive.

A tool call is buffered whole before it is parsed, so a long one (a model writing a file
through a tool) sends nothing for minutes. The supervisor took that silence for a stuck
runner after RUNNER_STALL_TIMEOUT and killed it, taking the whole instance down."""

from collections.abc import Callable, Generator, Iterable
from types import SimpleNamespace
from typing import BinaryIO, cast

import pytest

import exo.worker.runner.runner as runner_module
from exo.shared.models.model_cards import ModelId
from exo.shared.types.chunks import Chunk
from exo.shared.types.common import CommandId, NodeId
from exo.shared.types.events import Event, RunnerEvent, TaskStatusUpdated
from exo.shared.types.tasks import (
    GenerationTask,
    LoadModel,
    Shutdown,
    StartWarmup,
    Task,
    TaskId,
    TextGeneration,
)
from exo.shared.types.text_generation import (
    InputMessage,
    InputMessageContent,
    TextGenerationTaskParams,
)
from exo.shared.types.worker.instances import BoundInstance, InstanceId
from exo.shared.types.worker.runner_response import (
    CancelledResponse,
    FinishedResponse,
    ModelLoadingResponse,
)
from exo.shared.types.worker.runners import RunnerId
from exo.utils.channels import MpSender, mp_channel
from exo.worker.disaggregated.server import PrefillRequest
from exo.worker.engines.base import Builder, Engine
from exo.worker.runner.runner import Runner
from exo.worker.runner.supervisor import RUNNER_STALL_TIMEOUT
from exo.worker.tests.unittests.conftest import (
    get_mlx_ring_instance,
    get_pipeline_shard_metadata,
)

MODEL = ModelId("test-model")
NODE = NodeId("node")
RUNNER = RunnerId("runner")
INSTANCE = InstanceId("instance")
REQUEST = TaskId("request")
SILENT_STEPS = 20
SECONDS_PER_STEP = 10.0


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now


class BufferingEngine(Engine):
    """Steps for SILENT_STEPS * SECONDS_PER_STEP seconds without output, then finishes"""

    def __init__(self, clock: Clock, on_finish: Callable[[], None]) -> None:
        self._clock = clock
        self._on_finish = on_finish
        self._steps = 0

    def warmup(self) -> None:
        pass

    def submit(self, task: GenerationTask) -> None:
        pass

    def step(
        self,
    ) -> Iterable[tuple[TaskId, Chunk | CancelledResponse | FinishedResponse]]:
        self._clock.now += SECONDS_PER_STEP
        self._steps += 1
        if self._steps <= SILENT_STEPS:
            return []
        self._on_finish()
        return [(REQUEST, FinishedResponse())]

    def close(self) -> None:
        pass

    def serve_prefill(self, request: PrefillRequest, wfile: BinaryIO) -> None:
        raise NotImplementedError


class BufferingBuilder(Builder):
    def __init__(self, clock: Clock, on_finish: Callable[[], None]) -> None:
        self._clock = clock
        self._on_finish = on_finish

    def connect(self, bound_instance: BoundInstance) -> None:
        pass

    def load(self, bound_instance: BoundInstance) -> Generator[ModelLoadingResponse]:
        yield from ()

    def build(self) -> Engine:
        return BufferingEngine(self._clock, self._on_finish)

    def close(self) -> None:
        pass


class Collector:
    def __init__(self) -> None:
        self.events: list[tuple[float, Event]] = []
        self.clock: Clock | None = None

    def send(self, event: Event) -> None:
        assert self.clock is not None
        self.events.append((self.clock.now, event))

    def close(self) -> None:
        pass

    def join(self) -> None:
        pass


def test_a_runner_buffering_output_keeps_its_supervisor_informed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = Clock()
    monkeypatch.setattr(
        runner_module,
        "time",
        SimpleNamespace(
            monotonic=clock.monotonic,
            time=runner_module.time.time,
            sleep=runner_module.time.sleep,
        ),
    )
    events = Collector()
    events.clock = clock
    instance = get_mlx_ring_instance(
        instance_id=INSTANCE,
        model_id=MODEL,
        node_to_runner={NODE: RUNNER},
        runner_to_shard={RUNNER: get_pipeline_shard_metadata(MODEL, device_rank=0)},
    )
    task_sender, task_receiver = mp_channel[Task]()
    with task_sender:
        for task in (
            LoadModel(instance_id=INSTANCE),
            StartWarmup(instance_id=INSTANCE),
            TextGeneration(
                task_id=REQUEST,
                instance_id=INSTANCE,
                command_id=CommandId("command"),
                task_params=TextGenerationTaskParams(
                    model=MODEL,
                    input=[
                        InputMessage(role="user", content=InputMessageContent("hi"))
                    ],
                ),
            ),
        ):
            task_sender.send(task)
        # The runner closes its end as it stops; the test's end stays open meanwhile
        task_receiver.close = lambda: None
        task_receiver.join = lambda: None
        Runner(
            BoundInstance(
                instance=instance, bound_runner_id=RUNNER, bound_node_id=NODE
            ),
            # Sent only once the request is done: a queued Shutdown would end it mid-way
            BufferingBuilder(
                clock,
                lambda: task_sender.send(
                    Shutdown(instance_id=INSTANCE, runner_id=RUNNER)
                ),
            ),
            cast(MpSender[RunnerEvent], cast(object, events)),
            task_receiver,
        ).main()

    heard = [
        at
        for at, event in events.events
        if isinstance(event, TaskStatusUpdated) and event.task_id == REQUEST
    ]
    assert heard[-1] == SILENT_STEPS * SECONDS_PER_STEP + SECONDS_PER_STEP
    gaps = [later - earlier for earlier, later in zip(heard, heard[1:], strict=False)]
    assert max(gaps) < RUNNER_STALL_TIMEOUT
