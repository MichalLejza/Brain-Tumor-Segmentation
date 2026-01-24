from dataclasses import dataclass
from typing import Iterable, List, Optional


class ConfigError(Exception):
    """Base class for configuration errors."""


class ConfigParseError(ConfigError):
    """Raised when the YAML file cannot be read or parsed."""


@dataclass(frozen=True)
class ConfigIssue:
    path: str
    message: str


class ConfigValidationError(ConfigError):
    """Raised when the configuration content is invalid."""

    def __init__(self, issues: Iterable[ConfigIssue], *, header: Optional[str] = None):
        self.issues: List[ConfigIssue] = list(issues)
        self.header = header or "Configuration validation failed"
        super().__init__(self.__str__())

    def __str__(self) -> str:
        lines = [self.header + ":"]
        for i, issue in enumerate(self.issues, start=1):
            lines.append(f"  {i}. {issue.path}: {issue.message}")
        return "\n".join(lines)
