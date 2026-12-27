import matplotlib.pyplot as plt
import pytest


@pytest.fixture(autouse=True)
def no_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    """plt.show() would warn under Agg; the tests only check that drawing works."""
    monkeypatch.setattr(plt, "show", lambda: None)
