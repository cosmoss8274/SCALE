"""Candidate generator interfaces and CSV/FASTA input."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional

from ..pools import read_csv, read_fasta


class Generator(ABC):
    """Base interface for candidate sequence generators."""

    name: str = "generator"

    @abstractmethod
    def generate(self, n: int) -> List[str]:
        """Return up to ``n`` unique candidate sequences."""
        raise NotImplementedError

    def describe(self) -> str:
        return self.name


class FileGenerator(Generator):
    """Load candidate sequences from a CSV or FASTA file."""

    name = "file"

    def __init__(
        self,
        path: str | Path,
        sequence_column: str = "sequence",
        expect_length: Optional[int] = None,
        metric_columns: Optional[List[str]] = None,
    ):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError("no pool at %s" % self.path)
        self.sequence_column = sequence_column
        self.expect_length = expect_length
        self.metric_columns = metric_columns
        self.metrics: Dict[str, List[float]] = {}
        self._sequences: Optional[List[str]] = None

    def _load(self) -> List[str]:
        if self._sequences is None:
            if self.path.suffix.lower() in (".fasta", ".fa", ".faa"):
                self._sequences = read_fasta(
                    self.path, expect_length=self.expect_length
                )
            else:
                self._sequences, self.metrics = read_csv(
                    self.path,
                    sequence_column=self.sequence_column,
                    metric_columns=self.metric_columns,
                    expect_length=self.expect_length,
                )
        return self._sequences

    def generate(self, n: int) -> List[str]:
        if n < 0:
            raise ValueError("Requested candidate count must be nonnegative")
        if n == 0:
            return []
        return self._load()[:n]

    def __len__(self) -> int:
        return len(self._load())

    def describe(self) -> str:
        return "%s (%s)" % (self.name, self.path.name)
