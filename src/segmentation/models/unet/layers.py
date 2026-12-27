from torch import nn


def build_normalization(normalization: dict | None, feature_count: int) -> nn.Module:
    """
    Create the normalization layer described by a config section.

    :param normalization: {"type": "batch" | "instance", "types": {type: params}}; None means no normalization.
    :param feature_count: Number of channels to normalize.
    :return: BatchNorm2d, InstanceNorm2d or Identity.
    :raises ValueError: If the type is unknown.
    """
    if normalization is None:
        return nn.Identity()
    normalization_type: str = normalization.get("type", "batch").lower()
    params: dict = normalization.get("types", {}).get(normalization_type, {})
    if normalization_type == "batch":
        return nn.BatchNorm2d(feature_count, eps=float(params.get("eps", 1e-5)),
                              momentum=float(params.get("momentum", 0.1)))
    if normalization_type == "instance":
        return nn.InstanceNorm2d(feature_count, eps=float(params.get("eps", 1e-5)))
    raise ValueError(f"Unknown normalization type: {normalization_type}")


def build_activation(activation: dict | None) -> nn.Module:
    """
    Create the activation layer described by a config section.

    :param activation: {"type": "relu" | "silu" | "elu", "types": {type: params}}; None means ReLU.
    :return: The activation module.
    :raises ValueError: If the type is unknown.
    """
    if activation is None:
        return nn.ReLU(inplace=True)
    activation_type: str = activation.get("type", "relu").lower()
    params: dict = activation.get("types", {}).get(activation_type, {})
    inplace: bool = params.get("inplace", True)
    if activation_type == "relu":
        return nn.ReLU(inplace=inplace)
    if activation_type == "silu":
        return nn.SiLU(inplace=inplace)
    if activation_type == "elu":
        return nn.ELU(alpha=float(params.get("alpha", 0.01)), inplace=inplace)
    raise ValueError(f"Unknown activation type: {activation_type}")
