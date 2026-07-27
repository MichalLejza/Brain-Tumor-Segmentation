from dataclasses import dataclass
from typing import Iterable, List, Optional


class ConfigError(Exception):
    """Base class for configuration errors."""


class ConfigParseError(ConfigError):
    """Raised when the YAML file cannot be read or parsed."""


@dataclass(frozen=True)
class ConfigIssue:
    """Immutable record of a single configuration validation problem.

    :param path: Dot-separated key path in the config (e.g. ``"loader.train.batch_size"``).
    :param message: Human-readable description of the problem.
    """
    path: str
    message: str


class ConfigValidationError(ConfigError):
    """Raised when the configuration content is invalid."""

    def __init__(self, issues: Iterable[ConfigIssue], *, header: Optional[str] = None):
        """
        :param issues: Iterable of :class:`ConfigIssue` objects describing each problem.
        :param header: Optional override for the first line of the error message.
        """
        self.issues: List[ConfigIssue] = list(issues)
        self.header = header or "Configuration validation failed"
        super().__init__(self.__str__())

    def __str__(self) -> str:
        """Return a numbered list of all validation issues preceded by the header."""
        lines = [self.header + ":"]
        for i, issue in enumerate(self.issues, start=1):
            lines.append(f"  {i}. {issue.path}: {issue.message}")
        return "\n".join(lines)
