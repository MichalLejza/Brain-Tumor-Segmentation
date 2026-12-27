from pathlib import Path

import matplotlib.pyplot as plt

from segmentation.brats import modality_names
from segmentation.data import load_slice_pair
from segmentation.visualization import show_modalities


def test_show_modalities_draws_every_channel_and_the_mask(processed_split: Path) -> None:
    image, mask = load_slice_pair(processed_split / "0", 2)
    show_modalities(image, mask)
    assert [axis.get_title() for axis in plt.gcf().axes] == [*modality_names(), "Mask"]
    plt.close("all")
