=== FILE: workflow/__init__.py ===
```python
"""Persistent DAG Workflow Engine — stdlib-only package."""
from workflow.dag import CycleDetectedError, TaskSpec, WorkflowDAG
from workflow.store import WorkflowStore
from workflow.runner import CancellationToken, WorkflowRunner

__all__ = [
    "CycleDetectedError",
    "TaskSpec",
    "WorkflowDAG",
    "WorkflowStore",
    "CancellationToken",
    "WorkflowRunner",
]
```

=== FILE: workflow/dag.py ===
```python
"""DAG definition, validation, and topological ordering."""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Set, Tuple


class CycleDetectedError(ValueError):
    """Raised when a cycle is detected in the DAG."""

    def __init__(self, cycle: List[str]) -> None:
        self.cycle = cycle
        super().__init__(f"Cycle detected: {' -> '.join(cycle)}")


@dataclass
class TaskSpec:
    """Specification for a single task node in the DAG."""

    task_id: str
    fn_name: str
    depends_on: Tuple[str, ...] = ()
    max_retries: int = 2
    base_backoff_s: float = 0.05
    priority: int = 0
    timeout_s: float = 30.0
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "fn_name": self.fn_name,
            "depends_on": list(self.depends_on),
            "max_retries": self.max_retries,
            "base_backoff_s": self.base_backoff_s,
            "priority": self.priority,
            "timeout_s": self.timeout_s,
            "payload": dict(self.payload),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TaskSpec":
        return cls(
            task_id=data["task_id"],
            fn_name=data["fn_name"],
            depends_on=tuple(data.get("depends_on", ())),
            max_retries=data.get("max_retries", 2),
            base_backoff_s=data.get("base_backoff_s", 0.05),
            priority=data.get("priority", 0),
            timeout_s=data.get("timeout_s", 30.0),
            payload=dict(data.get("payload", {})),
        )


class WorkflowDAG:
    """Directed acyclic graph of tasks with validation and ordering."""

    def __init__(self) -> None:
        self._tasks: Dict[str, TaskSpec] = {}

    @property
    def tasks(self) -> Dict[str, TaskSpec]:
        return dict(self._tasks)

    def add_task(self, spec: TaskSpec) -> None:
        """Register a task.  Raises ValueError on duplicate task_id."""
        if spec.task_id in self._tasks:
            raise ValueError(f"Duplicate task_id: {spec.task_id}")
        self._tasks[spec.task_id] = spec

    def validate(self) -> None:
        """Validate the DAG.

        Raises:
            ValueError: if any dependency references a missing task.
            CycleDetectedError: if a cycle is detected (includes cycle path).
        """
        # 1. Missing dependency check
        for task_id, spec in self._tasks.items():
            for dep in spec.depends_on:
                if dep not in self._tasks:
                    raise ValueError(
                        f"Task '{task_id}' depends on missing task '{dep}'"
                    )

        # 2. Kahn's algorithm for topological sort / cycle detection
        in_degree: Dict[str, int] = {tid: 0 for tid in self._tasks}
        children: Dict[str, List[str]] = {tid: [] for tid in self._tasks}

        for tid, spec in self._tasks.items():
            for dep in spec.depends_on:
                in_degree[tid] += 1
                children[dep].append(tid)

        queue: deque[str] = deque(
            tid for tid, deg in in_degree.items() if deg == 0
        )
        visited_count = 0

        while queue:
            node = queue.popleft()
            visited_count += 1
            for child in children[node]:
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    queue.append(child)

        if visited_count != len(self._tasks):
            # Find an explicit cycle via DFS on the remaining subgraph
            remaining = {
                tid for tid, deg in in_degree.items() if deg > 0
            }
            cycle = self._find_cycle_dfs(remaining)
            raise CycleDetectedError(cycle)

    def _find_cycle_dfs(self, nodes: Set[str]) -> List[str]:
        """Find one explicit cycle among *nodes* using iterative DFS."""
        WHITE, GRAY, BLACK = 0, 1, 2
        color: Dict[str, int] = {n: WHITE for n in nodes}
        parent: Dict[str, Optional[str]] = {n: None for n in nodes}

        for start in nodes:
            if color[start] != WHITE:
                continue
            stack: List[Tuple[str, bool]] = [(start, False)]
            while stack:
                node, processed = stack.pop()
                if processed:
                    color[node] = BLACK
                    continue
                if color[node] == GRAY:
                    # Should not happen with this logic, but guard
                    continue
                color[node] = GRAY
                spec = self._tasks[node]
                for dep in spec.depends_on:
                    if dep not in nodes:
                        continue
                    if color[dep] == GRAY:
                        # Found cycle: dep -> ... -> node -> dep
                        cycle = [dep]
                        cur = node
                        while cur != dep:
                            cycle.append(cur)
                            cur = parent[cur]  # type: ignore[arg-type]
                            if cur is None:
                                break
                        cycle.append(dep)
                        cycle.reverse()
                        return cycle
                    if color[dep] == WHITE:
                        parent[dep] = node
                        stack.append((node, True))
                        stack.append((dep, False))
                        break
                else:
                    # All children pushed or none; mark processed
                    color[node] = BLACK
                    continue
                # We pushed children; remove the (node, False) we already popped
                # Actually we need to re-push node as processed after children
                # Let's restructure
                pass

        # Fallback: return remaining nodes as a pseudo-cycle
        return list(nodes)

    def topological_order(self) -> List[str]:
        """Return task IDs in topological order (Kahn's).

        Raises CycleDetectedError if the graph contains a cycle.
        """
        self.validate()  # ensures no missing deps and no cycles

        in_degree: Dict[str, int] = {tid: 0 for tid in self._tasks}
        children: Dict[str, List[str]] = {tid: [] for tid in self._tasks}

        for tid, spec in self._tasks.items():
            for dep in spec.depends_on:
                in_degree[tid] += 1
                children[dep].append(tid)

        # Sort by priority descending (higher priority first), then by task_id
        queue: List[str] = sorted(
            (tid for tid, deg in in_degree.items() if deg == 0),
            key=lambda t: (-self._tasks[t].priority, t),
        )
        order: List[str] = []

        while queue:
            node = queue.pop(0)
            order.append(node)
            for child in children[node]:
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    queue.append(child)
            # Re-sort queue to maintain priority ordering
            queue.sort(key=lambda t: (-self._tasks[t].priority, t))

        return order

    def ready_tasks(
        self,
        completed: FrozenSet[str],
        running: FrozenSet[str],
        failed: FrozenSet[str],
    ) -> List[str]:
        """Return task IDs that are ready to execute.

        A task is ready when all its dependencies are in *completed*,
        and the task itself is not in *running* or *failed*.
        """
        ready: List[str] = []
        for tid, spec in self._tasks.items():
            if tid in completed or tid in running or tid in failed:
                continue
            if all(dep in completed for dep in spec.depends_on):
                ready.append(tid)
        ready.sort(key=lambda t: (-self._tasks[t].priority, t))
        return ready

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the DAG to a JSON-compatible dict."""
        return {
            "tasks": [spec.to_dict() for spec in self._tasks.values()]
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorkflowDAG":
        """Deserialize a DAG from a dict (as produced by to_dict)."""
        dag = cls()
        for task_data in data.get("tasks", []):
            dag.add_task(TaskSpec.from_dict(task_data))
        return dag

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, text: str) -> "WorkflowDAG":
        return cls.from_dict(json.loads(text))
```

=== FILE: workflow/store.py ===
```python
"""Thread-safe SQLite persistence layer for the workflow engine."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from workflow.dag import WorkflowDAG


class WorkflowStore:
    """Persistent, thread-safe store backed by SQLite in WAL mode."""

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._create_schema()

    # ------------------------------------------------------------------ schema

    def _create_schema(self) -> None:
        with self._lock:
            c = self._conn
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS workflows (
                    workflow_id   TEXT PRIMARY KEY,
                    dag_json      TEXT NOT NULL,
                    status        TEXT NOT NULL DEFAULT 'pending',
                    idempotency_key TEXT,
                    created_at    REAL NOT NULL,
                    updated_at    REAL NOT NULL
                );

                CREATE UNIQUE INDEX IF NOT EXISTS idx_idempotency
                    ON workflows(idempotency_key)
                    WHERE idempotency_key IS NOT NULL;

                CREATE TABLE IF NOT EXISTS tasks (
                    workflow_id   TEXT NOT NULL,
                    task_id       TEXT NOT NULL,
                    fn_name       TEXT NOT NULL,
                    status        TEXT NOT NULL DEFAULT 'pending',
                    priority      INTEGER NOT NULL DEFAULT 0,
                    depends_on    TEXT NOT NULL DEFAULT '[]',
                    max_retries   INTEGER NOT NULL DEFAULT 2,
                    base_backoff_s REAL NOT NULL DEFAULT 0.05,
                    timeout_s     REAL NOT NULL DEFAULT 30.0,
                    payload       TEXT NOT NULL DEFAULT '{}',
                    attempts      INTEGER NOT NULL DEFAULT 0,
                    worker_id     TEXT,
                    lease_expires REAL,
                    result        TEXT,
                    error         TEXT,
                    retry_at      REAL,
                    created_at    REAL NOT NULL,
                    updated_at    REAL NOT NULL,
                    PRIMARY KEY (workflow_id, task_id)
                );

                CREATE TABLE IF NOT EXISTS attempts (
                    attempt_id    TEXT PRIMARY KEY,
                    workflow_id   TEXT NOT NULL,
                    task_id       TEXT NOT NULL,
                    worker_id     TEXT NOT NULL,
                    started_at    REAL NOT NULL,
                    finished_at   REAL,
                    status        TEXT NOT NULL DEFAULT 'running',
                    result        TEXT,
                    error         TEXT
                );

                CREATE TABLE IF NOT EXISTS dlq (
                    dlq_id        TEXT PRIMARY KEY,
                    workflow_id   TEXT NOT NULL,
                    task_id       TEXT NOT NULL,
                    fn_name       TEXT NOT NULL,
                    error         TEXT,
                    payload       TEXT NOT NULL DEFAULT '{}',
                    depends_on    TEXT NOT NULL DEFAULT '[]',
                    max_retries   INTEGER NOT NULL DEFAULT 2,
                    base_backoff_s REAL NOT NULL DEFAULT 0.05,
                    priority      INTEGER NOT NULL DEFAULT 0,
                    timeout_s     REAL NOT NULL DEFAULT 30.0,
                    moved_at      REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS events (
                    event_id      TEXT PRIMARY KEY,
                    workflow_id   TEXT NOT NULL,
                    task_id       TEXT,
                    event_type    TEXT NOT NULL,
                    data          TEXT NOT NULL DEFAULT '{}',
                    created_at    REAL NOT NULL
                );
                """
            )
            c.commit()

    # --------------------------------------------------------------- submit

    def submit_workflow(
        self,
        workflow_id: str,
        dag: WorkflowDAG,
        idempotency_key: Optional[str] = None,
    ) -> str:
        """Persist a new workflow.  Returns existing workflow_id if the
        idempotency_key already exists (atomic)."""
        now = time.time()
        with self._lock:
            if idempotency_key is not None:
                row = self._conn.execute(
                    "SELECT workflow_id FROM workflows WHERE idempotency_key = ?",
                    (idempotency_key,),
                ).fetchone()
                if row:
                    return row["workflow_id"]

            dag_json = json.dumps(dag.to_dict())
            self._conn.execute(
                """INSERT INTO workflows
                   (workflow_id, dag_json, status, idempotency_key, created_at, updated_at)
                   VALUES (?, ?, 'pending', ?, ?, ?)""",
                (workflow_id, dag_json, idempotency_key, now, now),
            )

            for task_id, spec in dag.tasks.items():
                self._conn.execute(
                    """INSERT INTO tasks
                       (workflow_id, task_id, fn_name, status, priority,
                        depends_on, max_retries, base_backoff_s, timeout_s,
                        payload, attempts, created_at, updated_at)
                       VALUES (?, ?, ?, 'pending', ?, ?, ?, ?, ?, ?, 0, ?, ?)""",
                    (
                        workflow_id,
                        task_id,
                        spec.fn_name,
                        spec.priority,
                        json.dumps(list(spec.depends_on)),
                        spec.max_retries,
                        spec.base_backoff_s,
                        spec.timeout_s,
                        json.dumps(spec.payload),
                        now,
                        now,
                    ),
                )

            self._conn.execute(
                """INSERT INTO events (event_id, workflow_id, task_id, event_type, data, created_at)
                   VALUES (?, ?, NULL, 'workflow_submitted', ?, ?)""",
                (
                    str(uuid.uuid4()),
                    workflow_id,
                    json.dumps({"workflow_id": workflow_id}),
                    now,
                ),
            )
            self._conn.commit()
            return workflow_id

    # --------------------------------------------------------------- lease

    def acquire_lease(
        self,
        worker_id: str,
        lease_ttl_s: float = 5.0,
        now: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """Reclaim expired leases, then claim the highest-priority ready
        pending task whose dependencies are all succeeded.

        Returns a dict with task info, or None if nothing is available.
        """
        now = now or time.time()
        with self._lock:
            # 1. Reclaim expired leases
            expired = self._conn.execute(
                """SELECT workflow_id, task_id FROM tasks
                   WHERE status = 'running' AND lease_expires < ?""",
                (now,),
            ).fetchall()
            for row in expired:
                self._conn.execute(
                    """UPDATE tasks SET status = 'pending', worker_id = NULL,
                       lease_expires = NULL, updated_at = ?
                       WHERE workflow_id = ? AND task_id = ?""",
                    (now, row["workflow_id"], row["task_id"]),
                )
                # Mark the attempt as failed
                self._conn.execute(
                    """UPDATE attempts SET status = 'expired', finished_at = ?
                       WHERE workflow_id = ? AND task_id = ? AND status = 'running'""",
                    (now, row["workflow_id"], row["task_id"]),
                )
            self._conn.commit()

            # 2. Find ready pending tasks
            # Get all pending tasks ordered by priority desc, then created_at asc
            pending = self._conn.execute(
                """SELECT workflow_id, task_id, fn_name, priority, depends_on,
                          max_retries, base_backoff_s, timeout_s, payload, attempts
                   FROM tasks
                   WHERE status = 'pending'
                     AND (retry_at IS NULL OR retry_at <= ?)
                   ORDER BY priority DESC, created_at ASC""",
                (now,),
            ).fetchall()

            for prow in pending:
                wf_id = prow["workflow_id"]
                # Check workflow is not cancelled
                wf_row = self._conn.execute(
                    "SELECT status FROM workflows WHERE workflow_id = ?",
                    (wf_id,),
                ).fetchone()
                if wf_row is None or wf_row["status"] == "cancelled":
                    continue

                deps = json.loads(prow["depends_on"])
                if not deps:
                    # No dependencies — ready
                    pass
                else:
                    placeholders = ",".join("?" for _ in deps)
                    dep_rows = self._conn.execute(
                        f"""SELECT status FROM tasks
                            WHERE workflow_id = ? AND task_id IN ({placeholders})""",
                        [wf_id] + deps,
                    ).fetchall()
                    if not all(r["status"] == "succeeded" for r in dep_rows):
                        continue

                # Claim this task
                self._conn.execute(
                    """UPDATE tasks SET status = 'running', worker_id = ?,
                       lease_expires = ?, attempts = attempts + 1, updated_at = ?
                       WHERE workflow_id = ? AND task_id = ?""",
                    (worker_id, now + lease_ttl_s, now, wf_id, prow["task_id"]),
                )
                attempt_id = str(uuid.uuid4())
                self._conn.execute(
                    """INSERT INTO attempts
                       (attempt_id, workflow_id, task_id, worker_id, started_at, status)
                       VALUES (?, ?, ?, ?, ?, 'running')""",
                    (attempt_id, wf_id, prow["task_id"], worker_id, now),
                )
                self._conn.execute(
                    """INSERT INTO events (event_id, workflow_id, task_id, event_type, data, created_at)
                       VALUES (?, ?, ?, 'task_started', ?, ?)""",
                    (
                        str(uuid.uuid4()),
                        wf_id,
                        prow["task_id"],
                        json.dumps({"worker_id": worker_id, "attempt": prow["attempts"] + 1}),
                        now,
                    ),
                )
                self._conn.commit()

                return {
                    "workflow_id": wf_id,
                    "task_id": prow["task_id"],
                    "fn_name": prow["fn_name"],
                    "priority": prow["priority"],
                    "depends_on": json.loads(prow["depends_on"]),
                    "max_retries": prow["max_retries"],
                    "base_backoff_s": prow["base_backoff_s"],
                    "timeout_s": prow["timeout_s"],
                    "payload": json.loads(prow["payload"]),
                    "attempt": prow["attempts"] + 1,
                    "worker_id": worker_id,
                }

            return None

    def renew_lease(
        self,
        workflow_id: str,
        task_id: str,
        worker_id: str,
        lease_ttl_s: float = 5.0,
        now: Optional[float] = None,
    ) -> bool:
        """Extend the lease for a running task.  Returns True if renewed."""
        now = now or time.time()
        with self._lock:
            cur = self._conn.execute(
                """UPDATE tasks SET lease_expires = ?, updated_at = ?
                   WHERE workflow_id = ? AND task_id = ?
                     AND worker_id = ? AND status = 'running'""",
                (now + lease_ttl_s, now, workflow_id, task_id, worker_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    # --------------------------------------------------------------- complete / fail

    def complete_task(
        self,
        workflow_id: str,
        task_id: str,
        worker_id: str,
        result: Any,
    ) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """UPDATE tasks SET status = 'succeeded', result = ?,
                   worker_id = ?, updated_at = ?
                   WHERE workflow_id = ? AND task_id = ?""",
                (json.dumps(result), worker_id, now, workflow_id, task_id),
            )
            self._conn.execute(
                """UPDATE attempts SET status = 'succeeded', finished_at = ?,
                   result = ?
                   WHERE workflow_id = ? AND task_id = ? AND status = 'running'""",
                (now, json.dumps(result), workflow_id, task_id),
            )
            self._conn.execute(
                """INSERT INTO events (event_id, workflow_id, task_id, event_type, data, created_at)
                   VALUES (?, ?, ?, 'task_succeeded', ?, ?)""",
                (
                    str(uuid.uuid4()),
                    workflow_id,
                    task_id,
                    json.dumps({"result": result}),
                    now,
                ),
            )
            self._maybe_complete_workflow(workflow_id, now)
            self._conn.commit()

    def fail_task(
        self,
        workflow_id: str,
        task_id: str,
        worker_id: str,
        error: str,
        retry_at: Optional[float] = None,
        move_to_dlq: bool = False,
    ) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """UPDATE attempts SET status = 'failed', finished_at = ?, error = ?
                   WHERE workflow_id = ? AND task_id = ? AND status = 'running'""",
                (now, error, workflow_id, task_id),
            )

            if move_to_dlq:
                task_row = self._conn.execute(
                    """SELECT fn_name, payload, depends_on, max_retries,
                              base_backoff_s, priority, timeout_s
                       FROM tasks WHERE workflow_id = ? AND task_id = ?""",
                    (workflow_id, task_id),
                ).fetchone()
                if task_row:
                    dlq_id = str(uuid.uuid4())
                    self._conn.execute(
                        """INSERT INTO dlq
                           (dlq_id, workflow_id, task_id, fn_name, error, payload,
                            depends_on, max_retries, base_backoff_s, priority,
                            timeout_s, moved_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            dlq_id,
                            workflow_id,
                            task_id,
                            task_row["fn_name"],
                            error,
                            task_row["payload"],
                            task_row["depends_on"],
                            task_row["max_retries"],
                            task_row["base_backoff_s"],
                            task_row["priority"],
                            task_row["timeout_s"],
                            now,
                        ),
                    )
                self._conn.execute(
                    """UPDATE tasks SET status = 'dlq', error = ?,
                       worker_id = ?, updated_at = ?
                       WHERE workflow_id = ? AND task_id = ?""",
                    (error, worker_id, now, workflow_id, task_id),
                )
                self._conn.execute(
                    """INSERT INTO events (event_id, workflow_id, task_id, event_type, data, created_at)
                       VALUES (?, ?, ?, 'task_dlq', ?, ?)""",
                    (
                        str(uuid.uuid4()),
                        workflow_id,
                        task_id,
                        json.dumps({"error": error}),
                        now,
                    ),
                )
                self._maybe_complete_workflow(workflow_id, now)
            else:
                self._conn.execute(
                    """UPDATE tasks SET status = 'pending', error = ?,
                       worker_id = NULL, lease_expires = NULL,
                       retry_at = ?, updated_at = ?
                       WHERE workflow_id = ? AND task_id = ?""",
                    (error, retry_at, now, workflow_id, task_id),
                )
                self._conn.execute(
                    """INSERT INTO events (event_id, workflow_id, task_id, event_type, data, created_at)
                       VALUES (?, ?, ?, 'task_retry', ?, ?)""",
                    (
                        str(uuid.uuid4()),
                        workflow_id,
                        task_id,
                        json.dumps({"error": error, "retry_at": retry_at}),
                        now,
                    ),
                )
            self._conn.commit()

    def _maybe_complete_workflow(self, workflow_id: str, now: float) -> None:
        """Check if all tasks are terminal and update workflow status."""
        rows = self._conn.execute(
            "SELECT status FROM tasks WHERE workflow_id = ?",
            (workflow_id,),
        ).fetchall()
        statuses = [r["status"] for r in rows]
        if all(s in ("succeeded", "dlq") for s in statuses):
            if all(s == "succeeded" for s in statuses):
                new_status = "succeeded"
            else:
                new_status = "partial_failure"
            self._conn.execute(
                "UPDATE workflows SET status = ?, updated_at = ? WHERE workflow_id = ?",
                (new_status, now, workflow_id),
            )
            self._conn.execute(
                """INSERT INTO events (event_id, workflow_id, task_id, event_type, data, created_at)
                   VALUES (?, ?, NULL, ?, ?, ?)""",
                (
                    str(uuid.uuid4()),
                    workflow_id,
                    "workflow_completed",
                    json.dumps({"status": new_status}),
                    now,
                ),
            )

    # --------------------------------------------------------------- cancel

    def cancel_workflow(self, workflow_id: str) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                "UPDATE workflows SET status = 'cancelled', updated_at = ? WHERE workflow_id = ?",
                (now, workflow_id),
            )
            self._conn.execute(
                """UPDATE tasks SET status = 'cancelled', updated_at = ?
                   WHERE workflow_id = ? AND status IN ('pending', 'running')""",
                (now, workflow_id),
            )
            self._conn.execute(
                """INSERT INTO events (event_id, workflow_id, task_id, event_type, data, created_at)
                   VALUES (?, ?, NULL, 'workflow_cancelled', ?, ?)""",
                (
                    str(uuid.uuid4()),
                    workflow_id,
                    json.dumps({"workflow_id": workflow_id}),
                    now,
                ),
            )
            self._conn.commit()

    # --------------------------------------------------------------- dlq

    def list_dlq(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM dlq ORDER BY moved_at ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def replay_dlq(self, dlq_id: str) -> bool:
        """Move a DLQ entry back to pending.  Returns True if replayed."""
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM dlq WHERE dlq_id = ?", (dlq_id,)
            ).fetchone()
            if row is None:
                return False
            self._conn.execute(
                """UPDATE tasks SET status = 'pending', error = NULL,
                   worker_id = NULL, lease_expires = NULL, retry_at = NULL,
                   updated_at = ?
                   WHERE workflow_id = ? AND task_id = ?""",
                (now, row["workflow_id"], row["task_id"]),
            )
            self._conn.execute("DELETE FROM dlq WHERE dlq_id = ?", (dlq_id,))
            self._conn.execute(
                """INSERT INTO events (event_id, workflow_id, task_id, event_type, data, created_at)
                   VALUES (?, ?, ?, 'task_replayed', ?, ?)""",
                (
                    str(uuid.uuid4()),
                    row["workflow_id"],
                    row["task_id"],
                    json.dumps({"dlq_id": dlq_id}),
                    now,
                ),
            )
            # Reset workflow status back to pending if it was partial_failure
            self._conn.execute(
                """UPDATE workflows SET status = 'pending', updated_at = ?
                   WHERE workflow_id = ? AND status IN ('partial_failure', 'pending')""",
                (now, row["workflow_id"]),
            )
            self._conn.commit()
            return True

    # --------------------------------------------------------------- status / metrics

    def get_workflow_status(self, workflow_id: str) -> Dict[str, Any]:
        with self._lock:
            wf = self._conn.execute(
                "SELECT * FROM workflows WHERE workflow_id = ?",
                (workflow_id,),
            ).fetchone()
            if wf is None:
                return {"error": "not_found"}
            tasks = self._conn.execute(
                "SELECT task_id, status, attempts, error, result FROM tasks WHERE workflow_id = ?",
                (workflow_id,),
            ).fetchall()
            return {
                "workflow_id": wf["workflow_id"],
                "status": wf["status"],
                "created_at": wf["created_at"],
                "updated_at": wf["updated_at"],
                "tasks": [dict(t) for t in tasks],
            }

    def get_metrics(self) -> Dict[str, Any]:
        with self._lock:
            wf_counts = {}
            for row in self._conn.execute(
                "SELECT status, COUNT(*) as cnt FROM workflows GROUP BY status"
            ).fetchall():
                wf_counts[row["status"]] = row["cnt"]

            task_counts = {}
            for row in self._conn.execute(
                "SELECT status, COUNT(*) as cnt FROM tasks GROUP BY status"
            ).fetchall():
                task_counts[row["status"]] = row["cnt"]

            dlq_count = self._conn.execute(
                "SELECT COUNT(*) as cnt FROM dlq"
            ).fetchone()["cnt"]

            attempt_count = self._conn.execute(
                "SELECT COUNT(*) as cnt FROM attempts"
            ).fetchone()["cnt"]

            return {
                "workflows": wf_counts,
                "tasks": task_counts,
                "dlq_count": dlq_count,
                "total_attempts": attempt_count,
            }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
```

=== FILE: workflow/runner.py ===
```python
"""Workflow execution runner with thread pool, retries, and event hooks."""
from __future__ import annotations

import json
import random
import threading
import time
import traceback
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional


class CancellationToken:
    """Simple cooperative cancellation token."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    def is_cancelled(self) -> bool:
        return self._event.is_set()


class WorkflowRunner:
    """Executes DAG tasks from a WorkflowStore using a thread pool.

    Parameters
    ----------
    store : WorkflowStore
    registry : dict mapping fn_name -> callable(task_info) -> result
    max_workers : int
    lease_ttl_s : float
    poll_interval_s : float
    event_hook : callable(dict) -> None, receives structured JSON events
    """

    def __init__(
        self,
        store: Any,
        registry: Dict[str, Callable],
        max_workers: int = 4,
        lease_ttl_s: float = 2.0,
        poll_interval_s: float = 0.01,
        event_hook: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self._store = store
        self._registry = registry
        self._max_workers = max_workers
        self._lease_ttl_s = lease_ttl_s
        self._poll_interval_s = poll_interval_s
        self._event_hook = event_hook
        self._token = CancellationToken()
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._futures: List[Future] = []
        self._lock = threading.Lock()
        self._running = False

    def _emit(self, event_type: str, data: Dict[str, Any]) -> None:
        if self._event_hook is None:
            return
        event = {
            "event_type": event_type,
            "timestamp": time.time(),
            **data,
        }
        try:
            self._event_hook(event)
        except Exception:
            pass  # Never let hook failures crash the runner

    def _execute_task(self, task_info: Dict[str, Any]) -> None:
        """Execute a single task, handling retries and DLQ."""
        workflow_id = task_info["workflow_id"]
        task_id = task_info["task_id"]
        fn_name = task_info["fn_name"]
        worker_id = task_info["worker_id"]
        max_retries = task_info["max_retries"]
        base_backoff_s = task_info["base_backoff_s"]
        attempt = task_info["attempt"]
        payload = task_info.get("payload", {})

        self._emit("task_execute_start", {
            "workflow_id": workflow_id,
            "task_id": task_id,
            "fn_name": fn_name,
            "attempt": attempt,
        })

        if self._token.is_cancelled():
            self._store.fail_task(
                workflow_id, task_id, worker_id,
                error="cancelled_before_execution",
                move_to_dlq=True,
            )
            self._emit("task_cancelled", {
                "workflow_id": workflow_id,
                "task_id": task_id,
            })
            return

        fn = self._registry.get(fn_name)
        if fn is None:
            self._store.fail_task(
                workflow_id, task_id, worker_id,
                error=f"unknown_function:{fn_name}",
                move_to_dlq=True,
            )
            self._emit("task_failed", {
                "workflow_id": workflow_id,
                "task_id": task_id,
                "error": f"unknown_function:{fn_name}",
                "dlq": True,
            })
            return

        try:
            result = fn(task_info)
            self._store.complete_task(workflow_id, task_id, worker_id, result)
            self._emit("task_execute_success", {
                "workflow_id": workflow_id,
                "task_id": task_id,
                "result": result,
            })
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
            if attempt <= max_retries:
                # Jittered exponential backoff
                backoff = base_backoff_s * (2 ** (attempt - 1))
                jitter = random.uniform(0, backoff * 0.5)
                retry_at = time.time() + backoff + jitter
                self._store.fail_task(
                    workflow_id, task_id, worker_id,
                    error=error_msg,
                    retry_at=retry_at,
                    move_to_dlq=False,
                )
                self._emit("task_execute_retry", {
                    "workflow_id": workflow_id,
                    "task_id": task_id,
                    "error": error_msg,
                    "attempt": attempt,
                    "retry_at": retry_at,
                })
            else:
                # Exhausted retries -> DLQ
                self._store.fail_task(
                    workflow_id, task_id, worker_id,
                    error=error_msg,
                    move_to_dlq=True,
                )
                self._emit("task_execute_failed", {
                    "workflow_id": workflow_id,
                    "task_id": task_id,
                    "error": error_msg,
                    "attempt": attempt,
                    "dlq": True,
                })

    def _poll_loop(self) -> None:
        """Main polling loop: acquire leases and dispatch tasks."""
        while not self._token.is_cancelled():
            task_info = self._store.acquire_lease(
                worker_id=f"worker-{id(self)}",
                lease_ttl_s=self._lease_ttl_s,
            )
            if task_info is None:
                time.sleep(self._poll_interval_s)
                continue

            future = self._executor.submit(self._execute_task, task_info)
            with self._lock:
                self._futures.append(future)

    def run_until_idle(self, timeout_s: float = 15.0) -> None:
        """Run the workflow engine until all tasks are complete or timeout.

        This is a blocking call.
        """
        deadline = time.time() + timeout_s
        self._running = True

        while not self._token.is_cancelled() and time.time() < deadline:
            task_info = self._store.acquire_lease(
                worker_id=f"worker-{id(self)}",
                lease_ttl_s=self._lease_ttl_s,
            )
            if task_info is None:
                # Check if there are any pending tasks at all
                metrics = self._store.get_metrics()
                task_statuses = metrics.get("tasks", {})
                pending = task_statuses.get("pending", 0)
                running = task_statuses.get("running", 0)
                if pending == 0 and running == 0:
                    break
                time.sleep(self._poll_interval_s)
                continue

            future = self._executor.submit(self._execute_task, task_info)
            with self._lock:
                self._futures.append(future)

        # Wait for all submitted futures to complete
        with self._lock:
            futures = list(self._futures)
        for f in futures:
            remaining = max(0.0, deadline - time.time())
            try:
                f.result(timeout=remaining)
            except Exception:
                pass

        self._running = False

    def shutdown(self) -> None:
        """Cancel and shut down the runner."""
        self._token.cancel()
        self._executor.shutdown(wait=False)
        self._running = False
```

=== FILE: workflow/cli.py ===
```python
"""Command-line interface for the workflow engine."""
from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from workflow.dag import WorkflowDAG
from workflow.store import WorkflowStore


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="workflow",
        description="Persistent DAG Workflow Engine CLI",
    )
    parser.add_argument(
        "--db", default="workflow.db", help="Path to SQLite database"
    )
    sub = parser.add_subparsers(dest="command")

    # submit
    p_submit = sub.add_parser("submit", help="Submit a workflow from a JSON DAG file")
    p_submit.add_argument("dag_file", help="Path to JSON file containing DAG definition")
    p_submit.add_argument("--workflow-id", default=None, help="Workflow ID (auto-generated if omitted)")
    p_submit.add_argument("--idempotency-key", default=None, help="Idempotency key")

    # status
    p_status = sub.add_parser("status", help="Show workflow status")
    p_status.add_argument("workflow_id", help="Workflow ID")

    # dlq-list
    sub.add_parser("dlq-list", help="List dead-letter queue entries")

    # dlq-replay
    p_replay = sub.add_parser("dlq-replay", help="Replay a DLQ entry")
    p_replay.add_argument("dlq_id", help="DLQ entry ID")

    # cancel
    p_cancel = sub.add_parser("cancel", help="Cancel a workflow")
    p_cancel.add_argument("workflow_id", help="Workflow ID")

    # metrics
    sub.add_parser("metrics", help="Show engine metrics")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    store = WorkflowStore(args.db)

    try:
        if args.command == "submit":
            with open(args.dag_file, "r") as f:
                dag_data = json.load(f)
            dag = WorkflowDAG.from_dict(dag_data)
            dag.validate()
            wf_id = args.workflow_id or f"wf-{id(dag)}"
            result_id = store.submit_workflow(
                wf_id, dag, idempotency_key=args.idempotency_key
            )
            print(json.dumps({"workflow_id": result_id}))
            return 0

        elif args.command == "status":
            status = store.get_workflow_status(args.workflow_id)
            print(json.dumps(status, indent=2))
            return 0 if "error" not in status else 1

        elif args.command == "dlq-list":
            entries = store.list_dlq()
            print(json.dumps(entries, indent=2))
            return 0

        elif args.command == "dlq-replay":
            ok = store.replay_dlq(args.dlq_id)
            print(json.dumps({"replayed": ok}))
            return 0 if ok else 1

        elif args.command == "cancel":
            store.cancel_workflow(args.workflow_id)
            print(json.dumps({"cancelled": args.workflow_id}))
            return 0

        elif args.command == "metrics":
            metrics = store.get_metrics()
            print(json.dumps(metrics, indent=2))
            return 0

        else:
            parser.print_help()
            return 1

    finally:
        store.close()


if __name__ == "__main__":
    sys.exit(main())
```

=== FILE: tests/test_workflow_suite.py ===
```python
"""Comprehensive test suite for the Persistent DAG Workflow Engine.

All tests are deterministic, fast (<3s total), and runnable under both
pytest and direct ``python tests/test_workflow_suite.py``.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import uuid
from typing import Any, Dict, List

# Ensure the package is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from workflow.dag import CycleDetectedError, TaskSpec, WorkflowDAG
from workflow.store import WorkflowStore
from workflow.runner import CancellationToken, WorkflowRunner
from workflow.cli import main as cli_main


# ── helpers ──────────────────────────────────────────────────────────────


def _make_diamond_dag() -> WorkflowDAG:
    """A -> B, A -> C, B -> D, C -> D"""
    dag = WorkflowDAG()
    dag.add_task(TaskSpec(task_id="A", fn_name="noop", depends_on=(), priority=3))
    dag.add_task(TaskSpec(task_id="B", fn_name="noop", depends_on=("A",), priority=2))
    dag.add_task(TaskSpec(task_id="C", fn_name="noop", depends_on=("A",), priority=1))
    dag.add_task(TaskSpec(task_id="D", fn_name="noop", depends_on=("B", "C"), priority=0))
    return dag


def _noop_fn(task_info: Dict[str, Any]) -> str:
    return f"ok:{task_info['task_id']}"


def _make_store(tmp_dir: str) -> WorkflowStore:
    return WorkflowStore(os.path.join(tmp_dir, f"wf_{uuid.uuid4().hex}.db"))


# ── 1. Diamond DAG execution order ──────────────────────────────────────


def test_diamond_dag_execution_order():
    """Tasks execute respecting dependency order: A before B/C, B&C before D."""
    with tempfile.TemporaryDirectory() as tmp:
        store = _make_store(tmp)
        dag = _make_diamond_dag()
        dag.validate()
        order = dag.topological_order()
        assert order.index("A") < order.index("B")
        assert order.index("A") < order.index("C")
        assert order.index("B") < order.index("D")
        assert order.index("C") < order.index("D")

        wf_id = store.submit_workflow("diamond-1", dag)
        runner = WorkflowRunner(
            store, {"noop": _noop_fn}, max_workers=2,
            lease_ttl_s=5.0, poll_interval_s=0.005,
        )
        runner.run_until_idle(timeout_s=5.0)
        runner.shutdown()

        status = store.get_workflow_status(wf_id)
        assert status["status"] == "succeeded"
        task_statuses = {t["task_id"]: t["status"] for t in status["tasks"]}
        assert all(s == "succeeded" for s in task_statuses.values())
        store.close()


# ── 2. Cycle detection error with cycle path ────────────────────────────


def test_cycle_detection_error():
    """A cycle A->B->C->A raises CycleDetectedError with the cycle path."""
    dag = WorkflowDAG()
    dag.add_task(TaskSpec(task_id="A", fn_name="f", depends_on=("C",)))
    dag.add_task(TaskSpec(task_id="B", fn_name="f", depends_on=("A",)))
    dag.add_task(TaskSpec(task_id="C", fn_name="f", depends_on=("B",)))
    try:
        dag.validate()
        assert False, "Should have raised CycleDetectedError"
    except CycleDetectedError as e:
        assert len(e.cycle) >= 2
        # The cycle should contain all three nodes
        assert set(e.cycle) == {"A", "B", "C"}


# ── 3. Missing dependency validation ────────────────────────────────────


def test_missing_dependency_validation():
    """Referencing a non-existent dependency raises ValueError."""
    dag = WorkflowDAG()
    dag.add_task(TaskSpec(task_id="X", fn_name="f", depends_on=("MISSING",)))
    try:
        dag.validate()
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "MISSING" in str(e)


# ── 4. DAG JSON round-trip ──────────────────────────────────────────────


def test_dag_json_round_trip():
    """to_dict -> from_dict preserves all task specs."""
    dag = WorkflowDAG()
    dag.add_task(TaskSpec(
        task_id="T1", fn_name="process", depends_on=(),
        max_retries=5, base_backoff_s=0.1, priority=10,
        timeout_s=60.0, payload={"key": "value"},
    ))
    dag.add_task(TaskSpec(task_id="T2", fn_name="finalize", depends_on=("T1",)))

    data = dag.to_dict()
    dag2 = WorkflowDAG.from_dict(data)

    assert len(dag2.tasks) == 2
    t1 = dag2.tasks["T1"]
    assert t1.fn_name == "process"
    assert t1.max_retries == 5
    assert t1.base_backoff_s == 0.1
    assert t1.priority == 10
    assert t1.timeout_s == 60.0
    assert t1.payload == {"key": "value"}
    assert t1.depends_on == ()
    t2 = dag2.tasks["T2"]
    assert t2.depends_on == ("T1",)


# ── 5. Idempotent workflow submission ───────────────────────────────────


def test_idempotent_workflow_submission():
    """Submitting with the same idempotency_key returns the same workflow_id."""
    with tempfile.TemporaryDirectory() as tmp:
        store = _make_store(tmp)
        dag = _make_diamond_dag()
        id1 = store.submit_workflow("wf-1", dag, idempotency_key="idem-abc")
        id2 = store.submit_workflow("wf-2", dag, idempotency_key="idem-abc")
        assert id1 == id2 == "wf-1"
        store.close()


# ── 6. Priority ordering ────────────────────────────────────────────────


def test_priority_ordering():
    """Higher-priority tasks are ordered first in topological_order."""
    dag = WorkflowDAG()
    dag.add_task(TaskSpec(task_id="low", fn_name="f", priority=1))
    dag.add_task(TaskSpec(task_id="high", fn_name="f", priority=100))
    dag.add_task(TaskSpec(task_id="mid", fn_name="f", priority=50))
    order = dag.topological_order()
    assert order == ["high", "mid", "low"]


# ── 7. Lease expiration & worker takeover ───────────────────────────────


def test_lease_expiration_and_takeover():
    """An expired lease is reclaimed and the task can be re-acquired."""
    with tempfile.TemporaryDirectory() as tmp:
        store = _make_store(tmp)
        dag = WorkflowDAG()
        dag.add_task(TaskSpec(task_id="T1", fn_name="f"))
        store.submit_workflow("wf-lease", dag)

        now = 1000.0
        # Worker 1 acquires
        info1 = store.acquire_lease("w1", lease_ttl_s=2.0, now=now)
        assert info1 is not None
        assert info1["task_id"] == "T1"

        # Worker 2 tries immediately — task is still leased
        info2 = store.acquire_lease("w2", lease_ttl_s=2.0, now=now + 1.0)
        assert info2 is None

        # After lease expires, worker 2 can take over
        info3 = store.acquire_lease("w2", lease_ttl_s=2.0, now=now + 3.0)
        assert info3 is not None
        assert info3["task_id"] == "T1"
        assert info3["worker_id"] == "w2"
        store.close()


# ── 8. Lease heartbeat renewal ──────────────────────────────────────────


def test_lease_heartbeat_renewal():
    """Renewing a lease extends its expiry."""
    with tempfile.TemporaryDirectory() as tmp:
        store = _make_store(tmp)
        dag = WorkflowDAG()
        dag.add_task(TaskSpec(task_id="T1", fn_name="f"))
        store.submit_workflow("wf-renew", dag)

        now = 2000.0
        info = store.acquire_lease("w1", lease_ttl_s=2.0, now=now)
        assert info is not None

        # Renew at now+1
        renewed = store.renew_lease("wf-renew", "T1", "w1", lease_ttl_s=2.0, now=now + 1.0)
        assert renewed is True

        # At now+2.5 the original lease would have expired, but renewal extends to now+3
        info2 = store.acquire_lease("w2", lease_ttl_s=2.0, now=now + 2.5)
        assert info2 is None  # still leased by w1

        # At now+3.5 the renewed lease expires
        info3 = store.acquire_lease("w2", lease_ttl_s=2.0, now=now + 3.5)
        assert info3 is not None
        store.close()


# ── 9. Transient retry with backoff succeeding on retry 2 ──────────────


def test_transient_retry_succeeds():
    """A task that fails once then succeeds on retry."""
    with tempfile.TemporaryDirectory() as tmp:
        store = _make_store(tmp)
        dag = WorkflowDAG()
        dag.add_task(TaskSpec(
            task_id="flaky", fn_name="flaky_fn",
            max_retries=3, base_backoff_s=0.001,
        ))
        store.submit_workflow("wf-flaky", dag)

        call_count = {"n": 0}

        def flaky_fn(task_info: Dict[str, Any]) -> str:
            call_count["n"] += 1
            if call_count["n"] < 3:
                raise RuntimeError("transient")
            return "recovered"

        runner = WorkflowRunner(
            store, {"flaky_fn": flaky_fn}, max_workers=1,
            lease_ttl_s=5.0, poll_interval_s=0.005,
        )
        runner.run_until_idle(timeout_s=5.0)
        runner.shutdown()

        status = store.get_workflow_status("wf-flaky")
        assert status["status"] == "succeeded"
        assert call_count["n"] == 3
        store.close()


# ── 10. Permanent failure -> DLQ -> replay -> success ──────────────────


def test_permanent_failure_dlq_replay():
    """A task that always fails goes to DLQ; replaying