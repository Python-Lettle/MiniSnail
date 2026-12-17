"""Publish paired data files only after both have been built successfully."""

from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


def _marker(path):
    return Path(str(path) + ".incomplete")


def check_complete(path):
    if _marker(path).exists():
        raise ValueError(f"Interrupted dataset publication for {path}. Re-run preprocessing.")


def check_paths(*paths):
    paths = [Path(p).resolve() for p in paths if p is not None]
    for i, path in enumerate(paths):
        if path.is_dir():
            raise IsADirectoryError(path)
        for other in paths[:i]:
            if path == other or (path.exists() and other.exists() and path.samefile(other)):
                raise ValueError(f"Data paths must be distinct: {path} and {other}")


@contextmanager
def staged_pair(first, second, *, source=None):
    """Keep old outputs during encoding. Readers reject a partially replaced pair."""
    paths = [Path(first), Path(second)]
    markers = [_marker(p) for p in paths]
    check_paths(source, *paths, *markers)
    for marker in markers:
        if marker.is_symlink() or (marker.exists() and marker.stat().st_size):
            raise FileExistsError(f"Unexpected file at dataset marker path: {marker}")
    with ExitStack() as stack:
        staged = []
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            directory = stack.enter_context(TemporaryDirectory(dir=path.parent))
            staged.append(Path(directory) / path.name)
        yield staged
        if any(p.stat().st_size == 0 for p in staged):
            raise ValueError("Cannot publish an empty dataset")
        # Each rename is atomic on its own filesystem, but the two together are not.
        for marker in markers:
            marker.touch()
        for tmp, path in zip(staged, paths):
            tmp.replace(path)
        for marker in markers:
            marker.unlink()
