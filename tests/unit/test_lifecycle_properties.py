"""Property-based lifecycle test: Hypothesis drives the *real* karton code.

Instead of a hand-written model, this test runs the actual KartonBackend
(against fakeredis), the actual SystemService routing/GC and the actual
consumer flow. The state machine contracts embedded in the production code
(LEGAL_STATUS_TRANSITIONS enforced by Task.status, produce_routed_task
postcondition) are what's verified here - under arbitrary interleavings
that scripted tests never reach. Rules are named after the operations
they invoke, so a failing case reads as a counterexample trace.
"""

import logging

import fakeredis
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, precondition, rule

from karton.core.backend import KartonBind
from karton.core.backend.base import KartonServiceInfo
from karton.core.backend.direct import (
    KARTON_TASKS_QUEUE,
    KartonBackend,
    KartonBackendBase,
)
from karton.core.task import Task, TaskPriority, TaskState

BIND_IDENTITIES = ["consumer-a", "consumer-b"]
QUEUE_PRIORITIES = [TaskPriority.HIGH, TaskPriority.NORMAL, TaskPriority.LOW]


def make_backend() -> KartonBackend:
    # Real backend logic against an in-memory Redis; S3 is never touched
    # because the rules below only exercise the task queue lifecycle.
    backend = object.__new__(KartonBackend)
    KartonBackendBase.__init__(
        backend, config=None, service_info=KartonServiceInfo.create(identity="test")
    )
    backend.redis = fakeredis.FakeStrictRedis(decode_responses=True)
    return backend


def make_system_service(backend: KartonBackend):
    from karton.system import SystemService

    service = object.__new__(SystemService)
    service.identity = "karton.system"
    service.backend = backend
    service.enable_task_tracking = False
    service.task_dispatched_timeout = 24 * 3600
    service.task_started_timeout = 24 * 3600
    service.task_crashed_timeout = 0  # crashed tasks are collected by next GC
    service.crash_started_tasks_on_timeout = False
    return service


class KartonLifecycleMachine(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.backend = make_backend()
        self.system = make_system_service(self.backend)
        self.online: set[str] = set()
        self.unrouted_queue_empty = True
        # Tasks currently being processed / crashed, keyed by task uid
        self.running: dict[str, Task] = {}
        self.crashed: dict[str, Task] = {}
        # get_online_identities consults the Redis client list, which
        # fakeredis does not implement; the test supplies online
        # identities itself.
        self.backend.get_online_identities = lambda: {
            identity: [object()] for identity in self.online
        }

    def _has_queued(self, identity: str) -> bool:
        return any(
            self.backend.redis.llen(KartonBackend.get_queue_name(identity, priority))
            for priority in QUEUE_PRIORITIES
        )

    @rule(identity=st.sampled_from(BIND_IDENTITIES), persistent=st.booleans())
    def register_bind(self, identity: str, persistent: bool) -> None:
        # bind_backend=False: the test simulates each consumer's registration
        # through a shared backend, without bind-expiry bookkeeping
        self.backend.register_bind(
            KartonBind(
                identity=identity,
                info=None,
                version="6.x.x",
                persistent=persistent,
                filters=[{"type": "sample"}],
                service_version=None,
                is_async=False,
            ),
            bind_backend=False,
        )

    @rule(identity=st.sampled_from(BIND_IDENTITIES), online=st.booleans())
    def set_online(self, identity: str, online: bool) -> None:
        if online:
            self.online.add(identity)
        else:
            self.online.discard(identity)

    @rule(headers=st.fixed_dictionaries({"type": st.sampled_from(["sample", "other"])}))
    def declare_task(self, headers: dict) -> None:
        task = Task(headers=headers)
        self.backend.register_task(task)
        self.backend.produce_unrouted_task(task)
        self.unrouted_queue_empty = False

    @precondition(lambda self: not self.unrouted_queue_empty)
    @rule()
    def route_tasks(self) -> None:
        """SystemService routing pass (process_routing + handle_tasks)."""
        self.system.process_routing()
        self.unrouted_queue_empty = self.backend.redis.llen(KARTON_TASKS_QUEUE) == 0

    @rule(data=st.data())
    @precondition(lambda self: bool(self.running))
    def finish_task(self, data) -> None:
        uid = data.draw(st.sampled_from(sorted(self.running)))
        self.backend.set_task_status(self.running.pop(uid), TaskState.FINISHED)

    @rule(data=st.data())
    @precondition(lambda self: bool(self.running))
    def crash_task(self, data) -> None:
        uid = data.draw(st.sampled_from(sorted(self.running)))
        task = self.running.pop(uid)
        self.backend.set_task_status(task, TaskState.CRASHED)
        self.crashed[uid] = task

    @rule(data=st.data())
    @precondition(lambda self: bool(self.crashed))
    def restart_task(self, data) -> None:
        uid = data.draw(st.sampled_from(sorted(self.crashed)))
        self.backend.restart_task(self.crashed.pop(uid))

    @rule(
        identity=st.sampled_from(BIND_IDENTITIES),
        status=st.sampled_from(["crashed", "pending"]),
    )
    def cancel_queue_tasks(self, identity: str, status: str) -> None:
        """Gateway "cancel queue" operation on the direct backend."""
        self.backend.cancel_queue_tasks(identity, status)

    @rule(identity=st.sampled_from(BIND_IDENTITIES))
    def consume_task(self, identity: str) -> None:
        """Consumer loop step: pop a queued task and process it (STARTED)."""
        if not self._has_queued(identity):
            return
        task = self.backend.consume_routed_task(identity, timeout=0)
        if task is None:  # dangling uid: task was GC'd before delivery
            return
        self.backend.set_task_status(task, TaskState.STARTED)
        self.running[task.uid] = task

    @rule()
    def gc_collect_tasks(self) -> None:
        self.system.gc_collect_tasks()


KartonLifecycleMachine.TestCase.settings = settings(
    max_examples=60, stateful_step_count=40, deadline=None
)
TestKartonLifecycleMachine = KartonLifecycleMachine.TestCase
