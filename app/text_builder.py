from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TextBuilder:
    min_repeats: int = 6
    committed_text: list[str] = field(default_factory=list)
    _current_label: str | None = None
    _repeat_count: int = 0
    _locked_label: str | None = None

    def update(self, label: str | None, confidence: float, threshold: float) -> str:
        if label is None or confidence < threshold:
            self._current_label = None
            self._repeat_count = 0
            self._locked_label = None
            return self.text

        if label == "nothing":
            self._current_label = None
            self._repeat_count = 0
            self._locked_label = None
            return self.text

        if label == self._current_label:
            self._repeat_count += 1
        else:
            if label != self._locked_label:
                self._locked_label = None
            self._current_label = label
            self._repeat_count = 1

        if self._repeat_count >= self.min_repeats and self._locked_label != label:
            self._commit_label(label)
            self._locked_label = label

        return self.text

    def _commit_label(self, label: str) -> None:
        if label == "space":
            if self.committed_text and self.committed_text[-1] != " ":
                self.committed_text.append(" ")
            return

        if label == "del":
            if self.committed_text:
                self.committed_text.pop()
            return

        if len(label) == 1:
            self.committed_text.append(label)
            return

        self.committed_text.append(f"[{label}]")

    @property
    def text(self) -> str:
        return "".join(self.committed_text).strip()

    def clear(self) -> None:
        self.committed_text.clear()
        self._current_label = None
        self._repeat_count = 0
        self._locked_label = None
