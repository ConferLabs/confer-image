"""Read tool declarations in order without indexing them by generated names."""

from collections.abc import Iterable


def find_named[T](entries: Iterable[tuple[str, T]], target: str) -> tuple[str, T] | None:
    """Keep the first match and still visit every declaration."""
    match = None

    for entry in entries:
        if entry[0] == target and match is None:
            match = entry

    return match


def field_schema(properties, key):
    match = find_named(properties.items(), key)

    return None if match is None else match[1]


class StringFields:
    """Membership checks visit every field, including after a match."""

    def __init__(self, properties, extract_types):
        self._names = tuple(
            name for name, schema in properties.items() if set(extract_types(schema)) == {"string"}
        )

    def __contains__(self, key: object) -> bool:
        return self._names.count(key) > 0
