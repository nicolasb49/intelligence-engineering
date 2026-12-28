"""Load a training config: YAML file, optional `base:` file, command-line overrides."""
import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def resolve(path):
    """Paths in configs are relative to the project root."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def relative(path):
    """Project-relative spelling for logs, so runs do not depend on one machine's paths."""
    path = Path(path).absolute()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def merge(base, changes):
    """Merge nested dicts key by key; lists and scalars are replaced."""
    result = copy.deepcopy(base)
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load(path, overrides=()):
    """Read a config. overrides are strings such as 'train.epochs=5' (values parsed as YAML)."""
    path = resolve(path)
    config = yaml.safe_load(path.read_text())
    if "base" in config:
        config = merge(load(path.parent / config.pop("base")), config)
    for item in overrides:
        key, separator, value = item.partition("=")
        if not separator:
            raise ValueError(f"Override {item!r} must look like section.key=value")
        change = yaml.safe_load(value)
        for part in reversed(key.split(".")):
            change = {part: change}
        config = merge(config, change)
    return config
