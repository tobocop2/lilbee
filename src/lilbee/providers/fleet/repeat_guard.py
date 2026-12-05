"""A stream guard that spots a run of identical lines."""

from __future__ import annotations


class RepeatedLineGuard:
    """Tracks streamed text and reports when *run_length* identical lines come in a row.

    Only lines of at least *min_chars* characters (after stripping) count. A shorter line,
    an empty line or a different line ends the run.
    """

    def __init__(self, *, run_length: int, min_chars: int) -> None:
        self._run_length = run_length
        self._min_chars = min_chars
        self._text_len = 0
        self._line_start = 0
        self._partial = ""
        self._previous: str | None = None
        self._run = 0
        self.cut_at: int | None = None

    def feed(self, text: str) -> bool:
        """Add *text* to the stream; True once the run is complete, with ``cut_at`` set."""
        for char in text:
            self._text_len += 1
            if char != "\n":
                self._partial += char
            elif self._end_line():
                return True
        return False

    def _end_line(self) -> bool:
        line = self._partial.strip()
        start = self._line_start
        self._partial = ""
        self._line_start = self._text_len
        if len(line) < self._min_chars:
            self._previous, self._run = None, 0
            return False
        if line == self._previous:
            self._run += 1
        else:
            self._previous, self._run = line, 1
        if self._run < self._run_length:
            return False
        self.cut_at = start
        return True
