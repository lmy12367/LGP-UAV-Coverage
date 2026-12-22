"""Shared model-selection scenes for methods with four-scene reevaluation."""

from pathlib import Path


REEVALUATION_SCENES = ("308", "44", "296", "52")


def reevaluation_names(configured, available):
    """Preserve the configured order, independent of curriculum difficulty."""
    names = [str(stem) for stem in configured]
    if len(names) != 4 or len(set(names)) != 4:
        raise ValueError("Reevaluation requires four distinct training scenes.")
    missing = [name for name in names if name not in available]
    if missing:
        raise ValueError(f"Missing reevaluation scenes in the training set: {missing}")
    return names


def reevaluation_paths(configured, paths):
    by_name = {}
    for path in paths:
        stem = Path(path).stem
        if stem in by_name:
            raise ValueError(f"Duplicate training scene: {stem}")
        by_name[stem] = path
    return [by_name[name] for name in reevaluation_names(configured, by_name)]
