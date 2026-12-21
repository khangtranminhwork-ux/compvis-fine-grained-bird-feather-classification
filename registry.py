_REGISTRY = {}


def register(name):
    def deco(fn):
        if name in _REGISTRY:
            raise ValueError(f"Model '{name}' registered twice")
        _REGISTRY[name] = fn
        return fn
    return deco


def available_models():
    return sorted(_REGISTRY)


def build_model(name, num_classes, **kwargs):
    if name not in _REGISTRY:
        raise KeyError(f"Unknown model '{name}'. Available: {available_models()}")
    return _REGISTRY[name](num_classes=num_classes, **kwargs)


def resolve_names(names):
    """['all'] -> every registered model; otherwise validate and return as-is."""
    if len(names) == 1 and names[0] == "all":
        return available_models()
    for n in names:
        if n not in _REGISTRY:
            raise KeyError(f"Unknown model '{n}'. Available: {available_models()}")
    return list(names)
