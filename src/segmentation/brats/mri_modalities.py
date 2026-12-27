def modality_names() -> list[str]:
    """Channel names of a slice, in the sorted order used by the preprocessing."""
    return ["t1c", "t1n", "t2f", "t2w"]


def flair_channel() -> int:
    """Channel index of FLAIR (t2f), the modality used for display."""
    return modality_names().index("t2f")
