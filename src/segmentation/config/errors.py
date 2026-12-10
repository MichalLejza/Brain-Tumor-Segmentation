from collections.abc import Iterable
from dataclasses import dataclass


class ConfigError(Exception):
    """Base class for configuration errors."""


class ConfigParseError(ConfigError):
    """Raised when the YAML file cannot be read or parsed."""


@dataclass(frozen=True)
class ConfigIssue:
    """
    One validation problem.

    :param path: Dot-separated key path in the config, e.g. ``"loader.train.batch_size"``.
    :param message: What is wrong with the value.
    """
    path: str
    message: str


class ConfigValidationError(ConfigError):
    """Raised when the configuration content is invalid; lists every problem found."""

    def __init__(self, issues: Iterable[ConfigIssue], *, header: str | None = None) -> None:
        self.issues: list[ConfigIssue] = list(issues)
        self.header: str = header or "Configuration validation failed"
        super().__init__(self.__str__())

    def __str__(self) -> str:
        issue_lines: list[str] = [
            f"  {number}. {issue.path}: {issue.message}" for number, issue in enumerate(self.issues, start=1)
        ]
        return "\n".join([self.header + ":", *issue_lines])
