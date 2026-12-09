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

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple


class CycleDetectedError(ValueError):
    """Raised when a cycle is detected in the DAG.

    Attributes:
        cycle: Ordered list of task IDs forming the cycle.
    """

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
        """Register a task. Raises ValueError on duplicate task_id."""
        if spec.task_id in self._tasks:
            raise ValueError(f"Duplicate task_id: {spec.task_id}")
        self._tasks[spec.task_id] = spec

    def validate(self) -> None:
        """Validate the DAG.

        Raises:
            ValueError: If a dependency references a missing task.
            CycleDetectedError: If a cycle is detected (includes cycle path).
        """
        # 1. Missing dependency check
        for task_id, spec in self._tasks.items():
            for dep in spec.depends_on:
                if dep not in self._tasks:
                    raise ValueError(
                        f"Task '{task_id}' depends on missing task '{dep}'"
                    )

        # 2. Kahn's algorithm for topological sort + cycle detection
        in_degree: Dict[str, int] = {tid: 0 for tid in self._tasks}
        adjacency: Dict[str, List[str]] = defaultdict(list)

        for tid, spec in self._tasks.items():
            for dep in spec.depends_on:
                adjacency[dep].append(tid)
                in_degree[tid] += 1

        queue: deque[str] = deque()
        for tid in sorted(self._tasks.keys()):
            if in_degree[tid] == 0:
                queue.append(tid)

        visited_count = 0
        while queue:
            node = queue.popleft()
            visited_count += 1
            for neighbour in adjacency[node]:
                in_degree[neighbour] -= 1
                if in_degree[neighbour] == 0:
                    queue.append(neighbour)

        if visited_count != len(self._tasks):
            # Find an explicit cycle via DFS on remaining nodes
            remaining = {
                tid for tid, deg in in_degree.items() if deg > 0
            }
            cycle = self._find_cycle(remaining)
            raise CycleDetectedError(cycle)

    def _find_cycle(self, nodes: Set[str]) -> List[str]:
        """Find a cycle among the given nodes using iterative DFS."""
        WHITE, GRAY, BLACK = 0, 1, 2
        color: Dict[str, int] = {n: WHITE for n in nodes}
        parent: Dict[str, Optional[str]] = {n: None for n in nodes}

        for start in sorted(nodes):
            if color[start] != WHITE:
                continue
            stack: List[Tuple[str, bool]] = [(start, False)]
            while stack:
                node, processed = stack.pop()
                if processed:
                    color[node] = BLACK
                    continue
                if color[node] == GRAY:
                    # Already visited in current path — shouldn't happen
                    # with this logic, but handle gracefully
                    continue
                color[node] = GRAY
                spec = self._tasks[node]
                for dep in sorted(spec.depends_on):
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
                        cycle.reverse()
                        cycle.append(dep)
                        return cycle
                    if color[dep] == WHITE:
                        parent[dep] = node
                        stack.append((node, True))
                        stack.append((dep, False))
                        break
                else:
                    color[node] = BLACK
                    continue
                # If we broke out of the for-else, we need to mark processed
                # Actually let's restructure
                stack.append((node, True))

        # Fallback: return remaining nodes as a pseudo-cycle
        return sorted(nodes)

    def topological_order(self) -> List[str]:
        """Return task IDs in topological order.

        Raises:
            CycleDetectedError: If a cycle exists.
        """
        self.validate()
        in_degree: Dict[str, int] = {tid: 0 for tid in self._tasks}
        adjacency: Dict[str, List[str]] = defaultdict(list)

        for tid, spec in self._tasks.items():
            for dep in spec.depends_on:
                adjacency[dep].append(tid)
                in_degree[tid] += 1

        queue: deque[str] = deque()
        for tid in sorted(self._tasks.keys()):
            if in_degree[tid] == 0:
                queue.append(tid)

        order: List[str] = []
        while queue:
            node = queue.popleft()
            order.append(node)
            for neighbour in sorted(adjacency[node]):
                in_degree[neighbour] -= 1
                if in_degree[neighbour] == 0:
                    queue.append(neighbour)

        return order

    def ready_tasks(
        self,
        completed: Set[str],
        running: Set[str],
        failed: Set[str],
    ) -> List[str]:
        """Return task IDs whose dependencies are all in *completed* and
        which are not currently running or failed."""
        ready: List[str] = []
        for tid, spec in self._tasks.items():
            if tid in completed or tid in running or tid in failed:
                continue
            if all(dep in completed for dep in spec.depends_on):
                ready.append(tid)
        return ready

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tasks": [spec.to_dict() for spec in self._tasks.values()]
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorkflowDAG":
        dag = cls()
        for task_data in data.get("tasks", []):
            dag.add_task(TaskSpec.from_dict(task_data))
        return dag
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
    """Thread-safe SQLite-backed workflow persistence store.

    Uses WAL journal mode and an RLock for safe concurrent access.
    """

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.row_factory = sqlite3.Row
        self._create_schema()

    def _create_schema(self) -> None:
        with self._lock:
            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS workflows (
                    workflow_id   TEXT PRIMARY KEY,
                    idempotency_key TEXT UNIQUE,
                    status        TEXT NOT NULL DEFAULT 'pending',
                    dag_json      TEXT NOT NULL,
                    created_at    REAL NOT NULL,
                    updated_at    REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS tasks (
                    workflow_id   TEXT NOT NULL,
                    task_id       TEXT NOT NULL,
                    fn_name       TEXT NOT NULL,
                    depends_on    TEXT NOT NULL DEFAULT '[]',
                    max_retries   INTEGER NOT NULL DEFAULT 2,
                    base_backoff_s REAL NOT NULL DEFAULT 0.05,
                    priority      INTEGER NOT NULL DEFAULT 0,
                    timeout_s     REAL NOT NULL DEFAULT 30.0,
                    payload       TEXT NOT NULL DEFAULT '{}',
                    status        TEXT NOT NULL DEFAULT 'pending',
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
                    depends_on    TEXT NOT NULL DEFAULT '[]',
                    max_retries   INTEGER NOT NULL DEFAULT 2,
                    base_backoff_s REAL NOT NULL DEFAULT 0.05,
                    priority      INTEGER NOT NULL DEFAULT 0,
                    timeout_s     REAL NOT NULL DEFAULT 30.0,
                    payload       TEXT NOT NULL DEFAULT '{}',
                    error         TEXT,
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

                CREATE INDEX IF NOT EXISTS idx_tasks_status
                    ON tasks(status, priority DESC);
                CREATE INDEX IF NOT EXISTS idx_tasks_lease
                    ON tasks(status, lease_expires);
                CREATE INDEX IF NOT EXISTS idx_workflows_status
                    ON workflows(status);
            """)
            self._conn.commit()

    def submit_workflow(
        self,
        workflow_id: str,
        dag: WorkflowDAG,
        idempotency_key: Optional[str] = None,
    ) -> str:
        """Submit a new workflow. Returns the workflow_id.

        If *idempotency_key* is provided and already exists, returns the
        existing workflow_id without creating a duplicate.
        """
        now = time.time()
        with self._lock:
            # Check idempotency
            if idempotency_key is not None:
                row = self._conn.execute(
                    "SELECT workflow_id FROM workflows WHERE idempotency_key = ?",
                    (idempotency_key,),
                ).fetchone()
                if row:
                    return row["workflow_id"]

            # Check if workflow_id already exists
            row = self._conn.execute(
                "SELECT workflow_id FROM workflows WHERE workflow_id = ?",
                (workflow_id,),
            ).fetchone()
            if row:
                return row["workflow_id"]

            dag_json = json.dumps(dag.to_dict())
            self._conn.execute(
                """INSERT INTO workflows
                   (workflow_id, idempotency_key, status, dag_json, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (workflow_id, idempotency_key, "pending", dag_json, now, now),
            )

            # Insert tasks
            for task_id, spec in dag.tasks.items():
                self._conn.execute(
                    """INSERT INTO tasks
                       (workflow_id, task_id, fn_name, depends_on, max_retries,
                        base_backoff_s, priority, timeout_s, payload, status,
                        attempts, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        workflow_id,
                        task_id,
                        spec.fn_name,
                        json.dumps(list(spec.depends_on)),
                        spec.max_retries,
                        spec.base_backoff_s,
                        spec.priority,
                        spec.timeout_s,
                        json.dumps(spec.payload),
                        "pending",
                        0,
                        now,
                        now,
                    ),
                )

            self._conn.commit()
        return workflow_id

    def acquire_lease(
        self,
        worker_id: str,
        lease_ttl_s: float = 5.0,
        now: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """Atomically acquire a lease on the highest-priority ready task.

        First reclaims expired running leases, then claims a pending task
        whose dependencies are all succeeded.

        Returns a dict with task info, or None if no task is available.
        """
        if now is None:
            now = time.time()
        with self._lock:
            # Reclaim expired leases
            self._conn.execute(
                """UPDATE tasks
                   SET status = 'pending',
                       worker_id = NULL,
                       lease_expires = NULL,
                       updated_at = ?
                   WHERE status = 'running'
                     AND lease_expires IS NOT NULL
                     AND lease_expires < ?""",
                (now, now),
            )

            # Also update the attempts table for expired leases
            self._conn.execute(
                """UPDATE attempts
                   SET status = 'expired',
                       finished_at = ?
                   WHERE status = 'running'
                     AND finished_at IS NULL
                     AND started_at < ?""",
                (now, now - lease_ttl_s),
            )

            # Find a ready pending task
            # A task is ready if:
            # 1. It is pending
            # 2. Its retry_at is NULL or <= now
            # 3. All its dependencies are succeeded
            candidate = self._conn.execute(
                """SELECT t.workflow_id, t.task_id, t.fn_name, t.depends_on,
                          t.max_retries, t.base_backoff_s, t.priority,
                          t.timeout_s, t.payload, t.attempts
                   FROM tasks t
                   WHERE t.status = 'pending'
                     AND (t.retry_at IS NULL OR t.retry_at <= ?)
                     AND t.workflow_id NOT IN (
                         SELECT workflow_id FROM workflows WHERE status = 'cancelled'
                     )
                   ORDER BY t.priority DESC, t.created_at ASC
                   LIMIT 50""",
                (now,),
            ).fetchall()

            for row in candidate:
                deps = json.loads(row["depends_on"])
                if not deps:
                    # No dependencies — ready
                    wf_id = row["workflow_id"]
                    task_id = row["task_id"]
                    self._conn.execute(
                        """UPDATE tasks
                           SET status = 'running',
                               worker_id = ?,
                               lease_expires = ?,
                               attempts = attempts + 1,
                               updated_at = ?
                           WHERE workflow_id = ? AND task_id = ?
                             AND status = 'pending'""",
                        (worker_id, now + lease_ttl_s, now, wf_id, task_id),
                    )
                    if self._conn.execute("SELECT changes").fetchone()[0] == 0:
                        continue

                    # Update workflow status
                    self._conn.execute(
                        """UPDATE workflows SET status = 'running', updated_at = ?
                           WHERE workflow_id = ? AND status = 'pending'""",
                        (now, wf_id),
                    )

                    # Record attempt
                    attempt_id = str(uuid.uuid4())
                    self._conn.execute(
                        """INSERT INTO attempts
                           (attempt_id, workflow_id, task_id, worker_id, started_at, status)
                           VALUES (?, ?, ?, ?, ?, 'running')""",
                        (attempt_id, wf_id, task_id, worker_id, now),
                    )

                    self._conn.commit()
                    return {
                        "workflow_id": wf_id,
                        "task_id": task_id,
                        "fn_name": row["fn_name"],
                        "depends_on": json.loads(row["depends_on"]),
                        "max_retries": row["max_retries"],
                        "base_backoff_s": row["base_backoff_s"],
                        "priority": row["priority"],
                        "timeout_s": row["timeout_s"],
                        "payload": json.loads(row["payload"]),
                        "attempts": row["attempts"] + 1,
                        "worker_id": worker_id,
                    }
                else:
                    # Check all deps succeeded
                    placeholders = ",".join("?" for _ in deps)
                    dep_row = self._conn.execute(
                        f"""SELECT COUNT(*) as cnt FROM tasks
                            WHERE workflow_id = ?
                              AND task_id IN ({placeholders})
                              AND status = 'succeeded'""",
                        [row["workflow_id"]] + deps,
                    ).fetchone()
                    if dep_row["cnt"] == len(deps):
                        wf_id = row["workflow_id"]
                        task_id = row["task_id"]
                        self._conn.execute(
                            """UPDATE tasks
                               SET status = 'running',
                                   worker_id = ?,
                                   lease_expires = ?,
                                   attempts = attempts + 1,
                                   updated_at = ?
                               WHERE workflow_id = ? AND task_id = ?
                                 AND status = 'pending'""",
                            (worker_id, now + lease_ttl_s, now, wf_id, task_id),
                        )
                        if self._conn.execute("SELECT changes").fetchone()[0] == 0:
                            continue

                        self._conn.execute(
                            """UPDATE workflows SET status = 'running', updated_at = ?
                               WHERE workflow_id = ? AND status = 'pending'""",
                            (now, wf_id),
                        )

                        attempt_id = str(uuid.uuid4())
                        self._conn.execute(
                            """INSERT INTO attempts
                               (attempt_id, workflow_id, task_id, worker_id, started_at, status)
                               VALUES (?, ?, ?, ?, ?, 'running')""",
                            (attempt_id, wf_id, task_id, worker_id, now),
                        )

                        self._conn.commit()
                        return {
                            "workflow_id": wf_id,
                            "task_id": task_id,
                            "fn_name": row["fn_name"],
                            "depends_on": deps,
                            "max_retries": row["max_retries"],
                            "base_backoff_s": row["base_backoff_s"],
                            "priority": row["priority"],
                            "timeout_s": row["timeout_s"],
                            "payload": json.loads(row["payload"]),
                            "attempts": row["attempts"] + 1,
                            "worker_id": worker_id,
                        }

            self._conn.commit()
            return None

    def renew_lease(
        self,
        workflow_id: str,
        task_id: str,
        worker_id: str,
        lease_ttl_s: float = 5.0,
        now: Optional[float] = None,
    ) -> bool:
        """Renew the lease for a running task. Returns True if renewed."""
        if now is None:
            now = time.time()
        with self._lock:
            cur = self._conn.execute(
                """UPDATE tasks
                   SET lease_expires = ?, updated_at = ?
                   WHERE workflow_id = ? AND task_id = ?
                     AND worker_id = ? AND status = 'running'""",
                (now + lease_ttl_s, now, workflow_id, task_id, worker_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def complete_task(
        self,
        workflow_id: str,
        task_id: str,
        worker_id: str,
        result: Any,
    ) -> None:
        """Mark a task as succeeded and update workflow status if all done."""
        now = time.time()
        with self._lock:
            self._conn.execute(
                """UPDATE tasks
                   SET status = 'succeeded',
                       result = ?,
                       worker_id = ?,
                       lease_expires = NULL,
                       updated_at = ?
                   WHERE workflow_id = ? AND task_id = ?""",
                (json.dumps(result), worker_id, now, workflow_id, task_id),
            )

            # Update the latest running attempt
            self._conn.execute(
                """UPDATE attempts
                   SET status = 'succeeded',
                       finished_at = ?,
                       result = ?
                   WHERE workflow_id = ? AND task_id = ?
                     AND status = 'running'""",
                (now, json.dumps(result), workflow_id, task_id),
            )

            # Check if workflow is complete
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
        """Mark a task as failed. Optionally retry or move to DLQ."""
        now = time.time()
        with self._lock:
            # Update the latest running attempt
            self._conn.execute(
                """UPDATE attempts
                   SET status = 'failed',
                       finished_at = ?,
                       error = ?
                   WHERE workflow_id = ? AND task_id = ?
                     AND status = 'running'""",
                (now, error, workflow_id, task_id),
            )

            if move_to_dlq:
                # Move to DLQ
                row = self._conn.execute(
                    """SELECT * FROM tasks WHERE workflow_id = ? AND task_id = ?""",
                    (workflow_id, task_id),
                ).fetchone()
                if row:
                    dlq_id = str(uuid.uuid4())
                    self._conn.execute(
                        """INSERT INTO dlq
                           (dlq_id, workflow_id, task_id, fn_name, depends_on,
                            max_retries, base_backoff_s, priority, timeout_s,
                            payload, error, moved_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            dlq_id,
                            workflow_id,
                            task_id,
                            row["fn_name"],
                            row["depends_on"],
                            row["max_retries"],
                            row["base_backoff_s"],
                            row["priority"],
                            row["timeout_s"],
                            row["payload"],
                            error,
                            now,
                        ),
                    )
                self._conn.execute(
                    """UPDATE tasks
                       SET status = 'dead',
                           error = ?,
                           worker_id = ?,
                           lease_expires = NULL,
                           updated_at = ?
                       WHERE workflow_id = ? AND task_id = ?""",
                    (error, worker_id, now, workflow_id, task_id),
                )
                self._maybe_complete_workflow(workflow_id, now)
            elif retry_at is not None:
                self._conn.execute(
                    """UPDATE tasks
                       SET status = 'pending',
                           error = ?,
                           worker_id = NULL,
                           lease_expires = NULL,
                           retry_at = ?,
                           updated_at = ?
                       WHERE workflow_id = ? AND task_id = ?""",
                    (error, retry_at, now, workflow_id, task_id),
                )
            else:
                self._conn.execute(
                    """UPDATE tasks
                       SET status = 'failed',
                           error = ?,
                           worker_id = ?,
                           lease_expires = NULL,
                           updated_at = ?
                       WHERE workflow_id = ? AND task_id = ?""",
                    (error, worker_id, now, workflow_id, task_id),
                )
                self._maybe_complete_workflow(workflow_id, now)

            self._conn.commit()

    def _maybe_complete_workflow(self, workflow_id: str, now: float) -> None:
        """Check if all tasks in a workflow are terminal and update status."""
        row = self._conn.execute(
            """SELECT
                COUNT(*) as total,
                SUM(CASE WHEN status IN ('succeeded', 'dead') THEN 1 ELSE 0 END) as done
               FROM tasks WHERE workflow_id = ?""",
            (workflow_id,),
        ).fetchone()
        if row and row["total"] > 0 and row["total"] == row["done"]:
            # Check if any are dead
            dead_row = self._conn.execute(
                """SELECT COUNT(*) as cnt FROM tasks
                   WHERE workflow_id = ? AND status = 'dead'""",
                (workflow_id,),
            ).fetchone()
            if dead_row and dead_row["cnt"] > 0:
                status = "failed"
            else:
                status = "succeeded"
            self._conn.execute(
                """UPDATE workflows SET status = ?, updated_at = ?
                   WHERE workflow_id = ?""",
                (status, now, workflow_id),
            )

    def cancel_workflow(self, workflow_id: str) -> None:
        """Cancel a workflow and all its pending/running tasks."""
        now = time.time()
        with self._lock:
            self._conn.execute(
                """UPDATE workflows SET status = 'cancelled', updated_at = ?
                   WHERE workflow_id = ?""",
                (now, workflow_id),
            )
            self._conn.execute(
                """UPDATE tasks SET status = 'cancelled', updated_at = ?,
                   worker_id = NULL, lease_expires = NULL
                   WHERE workflow_id = ? AND status IN ('pending', 'running')""",
                (now, workflow_id),
            )
            self._conn.commit()

    def list_dlq(self) -> List[Dict[str, Any]]:
        """Return all DLQ entries."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM dlq ORDER BY moved_at ASC"
            ).fetchall()
            return [dict(row) for row in rows]

    def replay_dlq(self, dlq_id: str) -> bool:
        """Replay a DLQ entry by re-inserting it as a pending task.

        Returns True if the entry was found and replayed.
        """
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM dlq WHERE dlq_id = ?", (dlq_id,)
            ).fetchone()
            if not row:
                return False

            # Remove from DLQ
            self._conn.execute("DELETE FROM dlq WHERE dlq_id = ?", (dlq_id,))

            # Reset the task to pending
            self._conn.execute(
                """UPDATE tasks
                   SET status = 'pending',
                       attempts = 0,
                       error = NULL,
                       worker_id = NULL,
                       lease_expires = NULL,
                       retry_at = NULL,
                       updated_at = ?
                   WHERE workflow_id = ? AND task_id = ?""",
                (now, row["workflow_id"], row["task_id"]),
            )

            # Reset workflow to running
            self._conn.execute(
                """UPDATE workflows SET status = 'running', updated_at = ?
                   WHERE workflow_id = ?""",
                (now, row["workflow_id"]),
            )

            self._conn.commit()
            return True

    def get_workflow_status(self, workflow_id: str) -> Optional[Dict[str, Any]]:
        """Get the current status of a workflow with task details."""
        with self._lock:
            wf_row = self._conn.execute(
                "SELECT * FROM workflows WHERE workflow_id = ?",
                (workflow_id,),
            ).fetchone()
            if not wf_row:
                return None

            task_rows = self._conn.execute(
                """SELECT task_id, fn_name, status, attempts, worker_id,
                          result, error, priority
                   FROM tasks WHERE workflow_id = ?
                   ORDER BY priority DESC, task_id ASC""",
                (workflow_id,),
            ).fetchall()

            return {
                "workflow_id": wf_row["workflow_id"],
                "status": wf_row["status"],
                "idempotency_key": wf_row["idempotency_key"],
                "created_at": wf_row["created_at"],
                "updated_at": wf_row["updated_at"],
                "tasks": [dict(row) for row in task_rows],
            }

    def get_metrics(self) -> Dict[str, Any]:
        """Return aggregate metrics across all workflows."""
        with self._lock:
            wf_counts = self._conn.execute(
                """SELECT status, COUNT(*) as cnt
                   FROM workflows GROUP BY status"""
            ).fetchall()
            task_counts = self._conn.execute(
                """SELECT status, COUNT(*) as cnt
                   FROM tasks GROUP BY status"""
            ).fetchall()
            dlq_count = self._conn.execute(
                "SELECT COUNT(*) as cnt FROM dlq"
            ).fetchone()
            attempt_count = self._conn.execute(
                "SELECT COUNT(*) as cnt FROM attempts"
            ).fetchone()

            return {
                "workflows": {row["status"]: row["cnt"] for row in wf_counts},
                "tasks": {row["status"]: row["cnt"] for row in task_counts},
                "dlq_count": dlq_count["cnt"],
                "total_attempts": attempt_count["cnt"],
            }

    def close(self) -> None:
        """Close the database connection."""
        with self._lock:
            self._conn.close()
```

=== FILE: workflow/runner.py ===
```python
"""Workflow runner with thread pool execution, retries, and event hooks."""
from __future__ import annotations

import json
import random
import threading
import time
import traceback
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Set

from workflow.store import WorkflowStore


class CancellationToken:
    """Simple thread-safe cancellation token."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    def is_cancelled(self) -> bool:
        return self._event.is_set()


class WorkflowRunner:
    """Executes workflow tasks from the store using a thread pool.

    Args:
        store: The WorkflowStore instance.
        registry: Dict mapping fn_name -> callable(task_info) -> result.
        max_workers: Maximum number of concurrent worker threads.
        lease_ttl_s: Lease time-to-live in seconds.
        poll_interval_s: Interval between lease acquisition polls.
        event_hook: Optional callable invoked with structured event dicts.
    """

    def __init__(
        self,
        store: WorkflowStore,
        registry: Dict[str, Callable[..., Any]],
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

    def _emit_event(
        self,
        event_type: str,
        workflow_id: str,
        task_id: Optional[str] = None,
        data: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Emit a structured event to the hook."""
        if self._event_hook is None:
            return
        event = {
            "event_id": str(uuid.uuid4()),
            "event_type": event_type,
            "workflow_id": workflow_id,
            "task_id": task_id,
            "data": data or {},
            "timestamp": time.time(),
        }
        try:
            self._event_hook(event)
        except Exception:
            pass  # Never let event hook failures crash the runner

    def _execute_task(self, lease: Dict[str, Any]) -> None:
        """Execute a single leased task with retry logic."""
        workflow_id = lease["workflow_id"]
        task_id = lease["task_id"]
        fn_name = lease["fn_name"]
        worker_id = lease["worker_id"]
        attempts = lease["attempts"]
        max_retries = lease["max_retries"]
        base_backoff_s = lease["base_backoff_s"]
        payload = lease["payload"]

        self._emit_event("task_started", workflow_id, task_id, {
            "fn_name": fn_name,
            "attempt": attempts,
            "worker_id": worker_id,
        })

        fn = self._registry.get(fn_name)
        if fn is None:
            error_msg = f"Unknown function: {fn_name}"
            if attempts > max_retries:
                self._store.fail_task(
                    workflow_id, task_id, worker_id, error_msg, move_to_dlq=True
                )
                self._emit_event("task_dead", workflow_id, task_id, {
                    "error": error_msg,
                    "attempts": attempts,
                })
            else:
                backoff = base_backoff_s * (2 ** (attempts - 1))
                jitter = random.uniform(0, backoff * 0.1)
                retry_at = time.time() + backoff + jitter
                self._store.fail_task(
                    workflow_id, task_id, worker_id, error_msg, retry_at=retry_at
                )
                self._emit_event("task_retry_scheduled", workflow_id, task_id, {
                    "error": error_msg,
                    "retry_at": retry_at,
                    "attempt": attempts,
                })
            return

        try:
            result = fn(
                workflow_id=workflow_id,
                task_id=task_id,
                payload=payload,
            )
            self._store.complete_task(workflow_id, task_id, worker_id, result)
            self._emit_event("task_succeeded", workflow_id, task_id, {
                "result": result,
                "attempts": attempts,
            })
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
            if attempts > max_retries:
                self._store.fail_task(
                    workflow_id, task_id, worker_id, error_msg, move_to_dlq=True
                )
                self._emit_event("task_dead", workflow_id, task_id, {
                    "error": error_msg,
                    "attempts": attempts,
                })
            else:
                backoff = base_backoff_s * (2 ** (attempts - 1))
                jitter = random.uniform(0, backoff * 0.1)
                retry_at = time.time() + backoff + jitter
                self._store.fail_task(
                    workflow_id, task_id, worker_id, error_msg, retry_at=retry_at
                )
                self._emit_event("task_retry_scheduled", workflow_id, task_id, {
                    "error": error_msg,
                    "retry_at": retry_at,
                    "attempt": attempts,
                })

    def _poll_loop(self) -> None:
        """Main polling loop that acquires and dispatches tasks."""
        while not self._token.is_cancelled():
            lease = self._store.acquire_lease(
                worker_id=f"worker-{id(threading.current_thread())}",
                lease_ttl_s=self._lease_ttl_s,
            )
            if lease is None:
                time.sleep(self._poll_interval_s)
                continue

            future = self._executor.submit(self._execute_task, lease)
            with self._lock:
                self._futures.append(future)

    def run_until_idle(self, timeout_s: float = 15.0) -> None:
        """Run the workflow engine until all tasks are complete or timeout.

        This is a blocking call that polls for available tasks and executes them.
        """
        deadline = time.time() + timeout_s
        self._running = True

        while not self._token.is_cancelled() and time.time() < deadline:
            lease = self._store.acquire_lease(
                worker_id=f"worker-{id(threading.current_thread())}",
                lease_ttl_s=self._lease_ttl_s,
            )
            if lease is None:
                # Check if there are any pending tasks at all
                metrics = self._store.get_metrics()
                pending = metrics["tasks"].get("pending", 0)
                running = metrics["tasks"].get("running", 0)
                if pending == 0 and running == 0:
                    break
                time.sleep(self._poll_interval_s)
                continue

            future = self._executor.submit(self._execute_task, lease)
            with self._lock:
                self._futures.append(future)

        # Wait for all submitted futures to complete
        with self._lock:
            futures = list(self._futures)
        for f in futures:
            try:
                f.result(timeout=max(0, deadline - time.time()))
            except Exception:
                pass

        self._running = False

    def shutdown(self) -> None:
        """Cancel the token and shut down the executor."""
        self._token.cancel()
        self._executor.shutdown(wait=False)
```

=== FILE: workflow/cli.py ===
```python
"""Command-line interface for the workflow engine."""
from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from workflow.dag import TaskSpec, WorkflowDAG
from workflow.store import WorkflowStore


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="workflow",
        description="Persistent DAG Workflow Engine CLI",
    )
    parser.add_argument(
        "--db", default="workflow.db", help="Path to SQLite database file"
    )
    subparsers = parser.add_subparsers(dest="command")

    # submit
    submit_parser = subparsers.add_parser("submit", help="Submit a workflow")
    submit_parser.add_argument("--workflow-id", required=True)
    submit_parser.add_argument("--dag-file", required=True, help="JSON DAG file")
    submit_parser.add_argument("--idempotency-key", default=None)

    # status
    status_parser = subparsers.add_parser("status", help="Get workflow status")
    status_parser.add_argument("--workflow-id", required=True)

    # dlq-list
    subparsers.add_parser("dlq-list", help="List dead-letter queue entries")

    # dlq-replay
    replay_parser = subparsers.add_parser("dlq-replay", help="Replay a DLQ entry")
    replay_parser.add_argument("--dlq-id", required=True)

    # cancel
    cancel_parser = subparsers.add_parser("cancel", help="Cancel a workflow")
    cancel_parser.add_argument("--workflow-id", required=True)

    # metrics
    subparsers.add_parser("metrics", help="Show engine metrics")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point. Returns integer exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    store = WorkflowStore(args.db)

    try:
        if args.command == "submit":
            return _cmd_submit(store, args)
        elif args.command == "status":
            return _cmd_status(store, args)
        elif args.command == "dlq-list":
            return _cmd_dlq_list(store)
        elif args.command == "dlq-replay":
            return _cmd_dlq_replay(store, args)
        elif args.command == "cancel":
            return _cmd_cancel(store, args)
        elif args.command == "metrics":
            return _cmd_metrics(store)
        else:
            parser.print_help()
            return 1
    finally:
        store.close()


def _cmd_submit(store: WorkflowStore, args: argparse.Namespace) -> int:
    try:
        with open(args.dag_file, "r") as f:
            dag_data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Error reading DAG file: {exc}", file=sys.stderr)
        return 1

    try:
        dag = WorkflowDAG.from_dict(dag_data)
        dag.validate()
    except (ValueError, Exception) as exc:
        print(f"Invalid DAG: {exc}", file=sys.stderr)
        return 1

    wf_id = store.submit_workflow(
        args.workflow_id, dag, idempotency_key=args.idempotency_key
    )
    print(json.dumps({"workflow_id": wf_id, "status": "submitted"}))
    return 0


def _cmd_status(store: WorkflowStore, args: argparse.Namespace) -> int:
    status = store.get_workflow_status(args.workflow_id)
    if status is None:
        print(f"Workflow not found: {args.workflow_id}", file=sys.stderr)
        return 1
    print(json.dumps(status, indent=2))
    return 0


def _cmd_dlq_list(store: WorkflowStore) -> int:
    entries = store.list_dlq()
    print(json.dumps(entries, indent=2))
    return 0


def _cmd_dlq_replay(store: WorkflowStore, args: argparse.Namespace) -> int:
    ok = store.replay_dlq(args.dlq_id)
    if not ok:
        print(f"DLQ entry not found: {args.dlq_id}", file=sys.stderr)
        return 1
    print(json.dumps({"dlq_id": args.dlq_id, "status": "replayed"}))
    return 0


def _cmd_cancel(store: WorkflowStore, args: argparse.Namespace) -> int:
    status = store.get_workflow_status(args.workflow_id)
    if status is None:
        print(f"Workflow not found: {args.workflow_id}", file=sys.stderr)
        return 1
    store.cancel_workflow(args.workflow_id)
    print(json.dumps({"workflow_id": args.workflow_id, "status": "cancelled"}))
    return 0


def _cmd_metrics(store: WorkflowStore) -> int:
    metrics = store.get_metrics()
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

=== FILE: tests/test_workflow_suite.py ===
```python
"""Comprehensive test suite for the Persistent DAG Workflow Engine.

All tests are deterministic, fast (<3s total), and runnable under both
pytest and direct Python execution.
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
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from workflow.dag import CycleDetectedError, TaskSpec, WorkflowDAG
from workflow.store import WorkflowStore
from workflow.runner import CancellationToken, WorkflowRunner
from workflow.cli import main as cli_main


# ---------------------------------------------------------------------------
# Helper: build a simple diamond DAG (A -> B, A -> C, B -> D, C -> D)
# ---------------------------------------------------------------------------

def _diamond_dag() -> WorkflowDAG:
    dag = WorkflowDAG()
    dag.add_task(TaskSpec(task_id="A", fn_name="noop", priority=0))
    dag.add_task(TaskSpec(task_id="B", fn_name="noop", depends_on=("A",), priority=1))
    dag.add_task(TaskSpec(task_id="C", fn_name="noop", depends_on=("A",), priority=1))
    dag.add_task(TaskSpec(task_id="D", fn_name="noop", depends_on=("B", "C"), priority=2))
    return dag


def _noop_fn(**kwargs: Any) -> str:
    return "ok"


def _make_store() -> tuple:
    """Create a temporary store and return (store, tmp_dir_context)."""
    tmp = tempfile.TemporaryDirectory()
    db_path = os.path.join(tmp.name, "test.db")
    store = WorkflowStore(db_path)
    return store, tmp


# ---------------------------------------------------------------------------
# Test 1: Diamond DAG execution order
# ---------------------------------------------------------------------------

def test_diamond_dag_execution_order():
    """Tasks execute in correct topological order for a diamond DAG."""
    store, tmp = _make_store()
    try:
        dag = _diamond_dag()
        dag.validate()
        order = dag.topological_order()
        # A must come before B and C; B and C before D
        assert order.index("A") < order.index("B")
        assert order.index("A") < order.index("C")
        assert order.index("B") < order.index("D")
        assert order.index("C") < order.index("D")

        # Execute via runner
        execution_order: List[str] = []
        lock = threading.Lock()

        def tracking_fn(**kwargs: Any) -> str:
            with lock:
                execution_order.append(kwargs["task_id"])
            time.sleep(0.005)
            return "done"

        registry = {"noop": tracking_fn}
        store.submit_workflow("wf-diamond", dag)
        runner = WorkflowRunner(
            store, registry, max_workers=2, lease_ttl_s=2.0, poll_interval_s=0.005
        )
        runner.run_until_idle(timeout_s=5.0)
        runner.shutdown()

        assert len(execution_order) == 4
        assert execution_order.index("A") < execution_order.index("B")
        assert execution_order.index("A") < execution_order.index("C")
        assert execution_order.index("B") < execution_order.index("D")
        assert execution_order.index("C") < execution_order.index("D")
    finally:
        store.close()
        tmp.cleanup()


# ---------------------------------------------------------------------------
# Test 2: Cycle detection error with cycle path
# ---------------------------------------------------------------------------

def test_cycle_detection_error_with_cycle_path():
    """CycleDetectedError includes the cycle path."""
    dag = WorkflowDAG()
    dag.add_task(TaskSpec(task_id="X", fn_name="f", depends_on=("Z",)))
    dag.add_task(TaskSpec(task_id="Y", fn_name="f", depends_on=("X",)))
    dag.add_task(TaskSpec(task_id="Z", fn_name="f", depends_on=("Y",)))

    try:
        dag.validate()
        assert False, "Should have raised CycleDetectedError"
    except CycleDetectedError as e:
        assert len(e.cycle) >= 3
        # The cycle should contain X, Y, Z in some order
        cycle_set = set(e.cycle)
        assert "X" in cycle_set
        assert "Y" in cycle_set
        assert "Z" in cycle_set
        # First and last elements should be the same (cycle)
        assert e.cycle[0] == e.cycle[-1]


# ---------------------------------------------------------------------------
# Test 3: Missing dependency validation
# ---------------------------------------------------------------------------

def test_missing_dependency_validation():
    """validate() raises ValueError for missing dependency."""
    dag = WorkflowDAG()
    dag.add_task(TaskSpec(task_id="A", fn_name="f", depends_on=("MISSING",)))

    try:
        dag.validate()
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "MISSING" in str(e)


# ---------------------------------------------------------------------------
# Test 4: DAG JSON round-trip
# ---------------------------------------------------------------------------

def test_dag_json_round_trip():
    """DAG survives to_dict/from_dict serialization."""
    dag = _diamond_dag()
    data = dag.to_dict()
    dag2 = WorkflowDAG.from_dict(data)

    assert len(dag2.tasks) == 4
    assert dag2.tasks["A"].fn_name == "noop"
    assert dag2.tasks["B"].depends_on == ("A",)
    assert dag2.tasks["D"].priority == 2
    assert dag2.topological_order() == dag.topological_order()


# ---------------------------------------------------------------------------
# Test 5: Idempotent workflow submission
# ---------------------------------------------------------------------------

def test_idempotent_workflow_submission():
    """Submitting with same idempotency_key returns same workflow_id."""
    store, tmp = _make_store()
    try:
        dag = _diamond_dag()
        wf1 = store.submit_workflow("wf-1", dag, idempotency_key="key-abc")
        wf2 = store.submit_workflow("wf-2", dag, idempotency_key="key-abc")
        assert wf1 == wf2 == "wf-1"

        # Verify only one workflow exists
        metrics = store.get_metrics()
        assert metrics["workflows"].get("pending", 0) == 1
    finally:
        store.close()
        tmp.cleanup()


# ---------------------------------------------------------------------------
# Test 6: Priority ordering
# ---------------------------------------------------------------------------

def test_priority_ordering():
    """Higher priority tasks are acquired first."""
    store, tmp = _make_store()
    try:
        dag = WorkflowDAG()
        dag.add_task(TaskSpec(task_id="low", fn_name="noop", priority=1))
        dag.add_task(TaskSpec(task_id="high", fn_name="noop", priority=10))
        dag.add_task(TaskSpec(task_id="mid", fn_name="noop", priority=5))
        store.submit_workflow("wf-pri", dag)

        lease = store.acquire_lease("w1", lease_ttl_s=5.0)
        assert lease is not None
        assert lease["task_id"] == "high"

        store.complete_task("wf-pri", "high", "w1", "done")
        lease2 = store.acquire_lease("w1", lease_ttl_s=5.0)
        assert lease2 is not None
        assert lease2["task_id"] == "mid"
    finally:
        store.close()
        tmp.cleanup()


# ---------------------------------------------------------------------------
# Test 7: Lease expiration & worker takeover
# ---------------------------------------------------------------------------

def test_lease_expiration_and_takeover():
    """Expired leases are reclaimed by other workers."""
    store, tmp = _make_store()
    try:
        dag = WorkflowDAG()
        dag.add_task(TaskSpec(task_id="T1", fn_name="noop"))
        store.submit_workflow("wf-lease", dag)

        # Worker 1 acquires
        lease = store.acquire_lease("worker-1", lease_ttl_s=0.01)
        assert lease is not None
        assert lease["task_id"] == "T1"

        # Wait for lease to expire
        time.sleep(0.02)

        # Worker 2 should be able to acquire (lease reclaimed)
        lease2 = store.acquire_lease("worker-2", lease_ttl_s=5.0)
        assert lease2 is not None
        assert lease2["task_id"] == "T1"
        assert lease2["worker_id"] == "worker-2"
    finally:
        store.close()
        tmp.cleanup()


# ---------------------------------------------------------------------------
# Test 8: Lease heartbeat renewal
# ---------------------------------------------------------------------------

def test_lease_heartbeat_renewal():
    """renew_lease extends the lease expiry."""
    store, tmp = _make_store()
    try:
        dag = WorkflowDAG()
        dag.add_task(TaskSpec(task_id="T1", fn_name="noop"))
        store.submit_workflow("wf-renew", dag)

        lease = store.acquire_lease("worker-1", lease_ttl_s=0.05)
        assert lease is not None

       