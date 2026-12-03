"""验证结果和策略观察量。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Decision:
    tokens: tuple[int, ...]
    accepted: int
    rejected_at: int | None = None

    @property
    def correction(self):
        return None if self.rejected_at is None else self.tokens[self.accepted]


@dataclass(frozen=True)
class Observation:
    selected_k: int
    proposed: int
    accepted: int
    committed: int
    draft_ms: float
    verify_ms: float
