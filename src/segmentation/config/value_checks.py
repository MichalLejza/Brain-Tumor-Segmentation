from typing import Any

from segmentation.config.errors import ConfigIssue


def require_dict(value: Any, path: str, issues: list[ConfigIssue]) -> dict:
    if isinstance(value, dict):
        return value
    issues.append(ConfigIssue(path, f"must be a mapping/dict, got {type(value).__name__}"))
    return {}


def require_list(value: Any, path: str, issues: list[ConfigIssue]) -> list:
    if isinstance(value, list):
        return value
    issues.append(ConfigIssue(path, f"must be a list, got {type(value).__name__}"))
    return []


def require_typed_section(value: Any, path: str, issues: list[ConfigIssue]) -> dict:
    """A section with a selected ``type`` string and a ``types`` mapping of variant parameters."""
    section: dict = require_dict(value, path, issues)
    if section or isinstance(value, dict):
        require_nonempty_str(section.get("type"), f"{path}.type", issues)
        require_dict(section.get("types"), f"{path}.types", issues)
    return section


def require_nonempty_str(value: Any, path: str, issues: list[ConfigIssue]) -> str | None:
    if isinstance(value, str) and value.strip():
        return value
    issues.append(ConfigIssue(path, f"must be a non-empty string, got {type(value).__name__}"))
    return None


def require_bool(value: Any, path: str, issues: list[ConfigIssue]) -> bool | None:
    if isinstance(value, bool):
        return value
    issues.append(ConfigIssue(path, f"must be a boolean, got {type(value).__name__}"))
    return None


def require_int(value: Any, path: str, issues: list[ConfigIssue], minimum: int | None = None) -> int | None:
    """Accept an int or an integer string; bools are rejected even though bool subclasses int."""
    number: int | None = None
    if isinstance(value, int) and not isinstance(value, bool):
        number = value
    elif isinstance(value, str) and value.strip().lstrip("-").isdigit():
        number = int(value.strip())

    if number is None:
        found: str = "bool" if isinstance(value, bool) else type(value).__name__
        issues.append(ConfigIssue(path, f"must be an int, got {found}"))
    elif minimum is not None and number < minimum:
        issues.append(ConfigIssue(path, f"must be >= {minimum}, got {number}"))
    return number


def require_float(value: Any, path: str, issues: list[ConfigIssue]) -> float | None:
    """Accept a number or a numeric string (YAML reads ``1e-6`` without a dot as a string)."""
    if isinstance(value, bool):
        issues.append(ConfigIssue(path, "must be a number, got bool"))
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            issues.append(ConfigIssue(path, f"must be a number, got {value!r}"))
            return None
    issues.append(ConfigIssue(path, f"must be a number (int/float), got {type(value).__name__}"))
    return None


def require_fraction(value: Any, path: str, issues: list[ConfigIssue]) -> float | None:
    """A number in [0, 1], e.g. a probability or a dataset fraction."""
    number: float | None = require_float(value, path, issues)
    if number is not None and not 0.0 <= number <= 1.0:
        issues.append(ConfigIssue(path, f"must be in [0, 1], got {number}"))
    return number


def require_channel_list(value: Any, path: str, issues: list[ConfigIssue]) -> list[int]:
    """A list of positive channel widths."""
    widths: list[int] = []
    for index, item in enumerate(require_list(value, path, issues)):
        width: int | None = require_int(item, f"{path}[{index}]", issues, minimum=1)
        if width is not None:
            widths.append(width)
    return widths
