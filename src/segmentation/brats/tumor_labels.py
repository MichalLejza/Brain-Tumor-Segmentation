def brats_regions() -> dict[str, tuple[int, ...]]:
    """
    BraTS evaluation regions built from the label classes
    (1 = non-enhancing tumor core, 2 = edema, 3 = enhancing tumor).
    """
    return {
        "WT": (1, 2, 3),  # whole tumor
        "TC": (1, 3),     # tumor core
        "ET": (3,),       # enhancing tumor
    }


def tumor_class_colors() -> dict[int, tuple[int, int, int]]:
    """RGB color (0-255) of each tumor class in overlays; the background has none."""
    return {
        1: (0, 255, 0),
        2: (255, 255, 0),
        3: (255, 0, 0),
    }
