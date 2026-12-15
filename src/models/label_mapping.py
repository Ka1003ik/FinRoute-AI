"""Helpers for keeping model class IDs aligned with product labels."""


def build_label_mappings(labels: list[str]) -> tuple[dict[int, str], dict[str, int]]:
    """Build mappings that preserve the supplied class order."""
    if not labels:
        raise ValueError("labels must contain at least one product.")
    if len(set(labels)) != len(labels):
        raise ValueError("labels must be unique.")

    id2label = {index: str(label) for index, label in enumerate(labels)}
    label2id = {label: index for index, label in id2label.items()}
    return id2label, label2id
