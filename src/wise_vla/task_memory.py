"""Revisioned work-order facts that can outlive individual tracker observations."""

from threading import Lock


def _identifier(value):
    return isinstance(value, str) and bool(value.strip())


class TaskMemory:
    """One work order with one active target per (source, configured relation)."""

    def __init__(self, scope: str, *, relations=("part_of",)):
        if not _identifier(scope):
            raise ValueError("A work order needs a nonempty scope")
        if isinstance(relations, str):
            raise ValueError("Pass a collection of relation names")
        relations = tuple(relations)
        if not relations or not all(_identifier(r) for r in relations):
            raise ValueError("Expected nonempty relation names")
        self._scope = scope
        self._relations = frozenset(relations)
        self._facts: dict[tuple[str, str], tuple[int, str | None]] = {}
        self._lock = Lock()

    @property
    def scope(self) -> str:
        return self._scope

    def update(
        self, *, scope: str, source: str, relation: str, target: str | None, revision: int
    ) -> bool:
        """Accept a newer revision. A null target retracts the fact and retains its revision."""
        if scope != self.scope:
            raise ValueError("Work-order scope mismatch")
        if not _identifier(source) or not _identifier(relation) or relation not in self._relations:
            raise ValueError("Expected a source identifier and a configured task relation")
        if target is not None and (not _identifier(target) or target == source):
            raise ValueError("Expected a distinct target identifier or None")
        if type(revision) is not int or revision < 0:
            raise ValueError("Expected a nonnegative integer revision")
        key = (source, relation)
        with self._lock:
            previous = self._facts.get(key)
            if previous is not None and revision <= previous[0]:
                if revision == previous[0] and target != previous[1]:
                    raise ValueError("Conflicting targets at the same revision")
                return False
            self._facts[key] = (revision, target)
        return True

    def overlay(self, snapshot: dict) -> dict:
        """Resolve the current work order against the nodes in this tracker snapshot."""
        with self._lock:
            facts = self._facts.copy()
        visible = {str(n["id"]) for n in snapshot.get("nodes", [])}
        edges = [
            {"source": source, "relation": relation, "target": target, "confidence": 1.0}
            for (source, relation), (_, target) in sorted(facts.items())
            if source in visible and target in visible
        ]
        edges.extend(
            edge
            for edge in snapshot.get("edges", [])
            if (str(edge["source"]), edge["relation"]) not in facts
        )
        return {**snapshot, "edges": edges}

    def state_dict(self) -> dict:
        """Return a JSON-compatible snapshot, including retractions and revision counters."""
        with self._lock:
            facts = [
                {"source": source, "relation": relation, "target": target, "revision": revision}
                for (source, relation), (revision, target) in sorted(self._facts.items())
            ]
        return {
            "version": 1,
            "scope": self.scope,
            "relations": sorted(self._relations),
            "facts": facts,
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "TaskMemory":
        if (
            not isinstance(state, dict)
            or type(state.get("version")) is not int
            or state["version"] != 1
            or not isinstance(state.get("relations"), list)
            or not isinstance(state.get("facts"), list)
        ):
            raise ValueError("Invalid task memory snapshot or unsupported version")
        memory = cls(state.get("scope"), relations=state["relations"])
        for fact in state["facts"]:
            if not isinstance(fact, dict) or fact.keys() != {
                "source",
                "relation",
                "target",
                "revision",
            }:
                raise ValueError("Invalid task memory fact")
            memory.update(scope=memory.scope, **fact)
        if len(memory._facts) != len(state["facts"]):
            raise ValueError("Duplicate fact in task memory snapshot")
        return memory
