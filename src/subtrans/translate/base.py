"""Translation provider contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from subtrans.core.cancel import CancelToken
    from subtrans.core.models import Cue

ProgressFn = Callable[[int, int], None]  # (cues_done, cues_total)


class TranslationError(Exception):
    """Actionable translation failure (message is shown to the user)."""


class TranslationProvider(ABC):
    name: ClassVar[str]

    @abstractmethod
    def prepare(self, log: Callable[[str], None]) -> None:
        """Load model / health-check endpoint; raise TranslationError with actionable text."""

    @abstractmethod
    def translate(
        self,
        cues: Sequence[Cue],
        source_lang: str | None,
        progress: ProgressFn,
        cancel: CancelToken,
    ) -> list[str]:
        """Return exactly len(cues) strings in the same order."""

    def close(self) -> None:
        return None
