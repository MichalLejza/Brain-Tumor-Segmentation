from torch import nn


def initialize_layer(layer: nn.Module, init_type: str, params: dict) -> None:
    """
    Initialize one layer in place.

    Convolutions get the chosen scheme ("he"/"kaiming", "xavier", "orthogonal", "normal";
    unknown names fall back to He) and a zero bias. Normalization layers get weight 1, bias 0.

    :param layer: Any module; layers other than convolutions and norms are left untouched.
    :param init_type: Name of the convolution initialization scheme.
    :param params: Scheme parameters (``gain`` for xavier/orthogonal, ``mean``/``std`` for normal).
    """
    if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
        if init_type == "xavier":
            nn.init.xavier_normal_(layer.weight, gain=float(params.get("gain", 1.0)))
        elif init_type == "orthogonal":
            nn.init.orthogonal_(layer.weight, gain=float(params.get("gain", 1.0)))
        elif init_type == "normal":
            nn.init.normal_(layer.weight, mean=float(params.get("mean", 0.0)), std=float(params.get("std", 0.02)))
        else:
            nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)
    elif isinstance(layer, (nn.BatchNorm2d, nn.InstanceNorm2d)):
        if layer.weight is not None:
            nn.init.ones_(layer.weight)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)


def initialize_weights(model: nn.Module, initializer: dict | str | None) -> None:
    """
    Initialize all layers of a model from the ``model.initializer`` config section.

    :param model: Model to initialize in place.
    :param initializer: {"type": name, "types": {name: params}}, a bare scheme name, or None.
                        None, "none" and "no_init" keep PyTorch's default initialization.
    """
    if initializer is None:
        return
    if isinstance(initializer, str):
        initializer = {"type": initializer}
    init_type: str = str(initializer.get("type", "he")).lower()
    params: dict = (initializer.get("types") or {}).get(init_type) or {}
    if init_type in ("none", "no_init"):
        return
    model.apply(lambda layer: initialize_layer(layer, init_type, params))
