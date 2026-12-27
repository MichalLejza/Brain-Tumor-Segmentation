from segmentation.brats import flair_channel, modality_names


def test_channel_order_matches_trained_weights() -> None:
    """The trained models expect exactly this channel order, with FLAIR (t2f) in channel 2."""
    assert modality_names() == ["t1c", "t1n", "t2f", "t2w"]
    assert flair_channel() == 2
