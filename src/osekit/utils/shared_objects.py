"""Shared objects serialization context var.

This registry can be used to serialize only once a shared object, e.g. the
FFT of SpectroData objects or the AudioFile(s) of AudioData objects.
"""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar

registry: ContextVar["SharedObjects|None"] = ContextVar("shared", default=None)


@contextmanager
def dict_registry(table: dict | None = None) -> Generator["SharedObjects", None, None]:
    """Set the registry for shared objects serialization.

    Parameters
    ----------
    table: dict|None=None
        The serialized dictionary to be deserialized.

    """
    shared = SharedObjects(table=table)
    token = registry.set(shared)
    try:
        yield shared
    finally:
        registry.reset(token)


class SharedObjects:
    def __init__(self, table: dict | None = None) -> None:
        """Initialize a ShareObjects."""
        self.table = table or {}  # Stores the class and serialized shared objects
        self._keys = {}  # For serialization: (kind,obj) -> key
        self._built = {}  # For deserialization: (kind,key) -> obj

    def dump(self, obj: object) -> str:
        """Write the obj in the table if it hasn't been done before.

        Parameters
        ----------
        obj: object
            The object to be serialized.

        Returns
        -------
        str:
            The key of the object in the table.

        """
        kind = type(obj).__name__
        if (kind, obj) not in self._keys:
            # Avoid issue with different objs that have the same str representation
            key = str(len(self._keys))
            self._keys[(kind, obj)] = key

            # Add obj to the registry: Only one to_dict() per shared object
            # TODO: make an interface for a clearer hint for obj
            self.table.setdefault(kind, {})[key] = obj.to_dict()

        return self._keys[(kind, obj)]

    def load(self, kind: str, key: str, build: Callable) -> object:
        """Load a built object from the registry.

        If the shared object hasn't been loaded yet, it will be built.

        Parameters
        ----------
        kind: str
            Type of the object.
        key: str
            Key of the object in the registry.
        build: Callable
            Build function to deserialize the object from a
            serialized dictionary.

        Returns
        -------
        object:
            The deserialized object.

        """
        if (kind, key) not in self._built:
            # First loading must build the object
            self._built[(kind, key)] = build(dict(self.table[kind][key]))
        return self._built[(kind, key)]
