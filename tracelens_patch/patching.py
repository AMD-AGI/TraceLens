###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Apply unified diffs, and build the mirror that copy mode patches.

The applier is strict: offsets but no fuzz, all or nothing. It is not
``git apply``, which inside a git checkout (editable SGLang installs) silently
skips paths outside the working directory. Copy mode patches a symlink mirror
of the package and never writes to the shared install.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_NO_NEWLINE = "\\ No newline at end of file"


class PatchError(Exception):
    """A patch does not apply, or cannot be parsed."""


@dataclass
class Hunk:
    old_start: int
    old_len: int
    new_start: int
    new_len: int
    lines: List[Tuple[str, str]] = field(default_factory=list)
    header: str = ""

    def reversed(self) -> "Hunk":
        swap = {" ": " ", "-": "+", "+": "-"}
        return Hunk(
            self.new_start,
            self.new_len,
            self.old_start,
            self.old_len,
            [(swap[tag], text) for tag, text in self.lines],
            self.header,
        )


@dataclass
class FilePatch:
    old_path: Optional[str]  # None for a new file
    new_path: Optional[str]  # None for a deleted file
    hunks: List[Hunk] = field(default_factory=list)

    @property
    def path(self) -> str:
        return self.new_path or self.old_path or ""

    def reversed(self) -> "FilePatch":
        return FilePatch(
            self.new_path, self.old_path, [hunk.reversed() for hunk in self.hunks]
        )


def split_lines(text: str) -> List[str]:
    """Split on ``\\n`` only; ``str.splitlines`` also splits on form feeds."""
    parts = text.split("\n")
    lines = [part + "\n" for part in parts[:-1]]
    if parts[-1]:
        lines.append(parts[-1])
    return lines


def _header_path(line: str) -> Optional[str]:
    path = line[4:].split("\t", 1)[0].strip()
    if path == "/dev/null":
        return None
    if path.startswith('"') and path.endswith('"'):
        path = path[1:-1]
    return path


def parse(text: str) -> List[FilePatch]:
    """Parse a git-style or plain unified diff."""
    lines = split_lines(text)
    files: List[FilePatch] = []
    current: Optional[FilePatch] = None
    hunk: Optional[Hunk] = None
    remaining = [0, 0]  # old and new lines still expected in ``hunk``
    index = 0
    while index < len(lines):
        raw = lines[index]
        line = raw.rstrip("\n")
        index += 1
        if hunk is not None and (remaining[0] > 0 or remaining[1] > 0):
            if line == _NO_NEWLINE:
                continue
            tag = raw[:1] if raw[:1] in (" ", "-", "+") else " "
            body = raw[1:] if raw[:1] in (" ", "-", "+") else raw
            if raw in ("\n", ""):  # an empty context line whose space was stripped
                tag, body = " ", "\n"
            if index < len(lines) and lines[index].rstrip("\n") == _NO_NEWLINE:
                body = body[:-1] if body.endswith("\n") else body
            hunk.lines.append((tag, body))
            if tag in (" ", "-"):
                remaining[0] -= 1
            if tag in (" ", "+"):
                remaining[1] -= 1
            continue
        if (
            line.startswith("--- ")
            and index < len(lines)
            and lines[index].startswith("+++ ")
        ):
            current = FilePatch(_header_path(line), _header_path(lines[index]))
            files.append(current)
            index += 1
            hunk = None
            continue
        match = _HUNK.match(line)
        if match:
            if current is None:
                raise PatchError(f"hunk without a file header: {line}")
            old_len = int(match.group(2)) if match.group(2) is not None else 1
            new_len = int(match.group(4)) if match.group(4) is not None else 1
            hunk = Hunk(
                int(match.group(1)), old_len, int(match.group(3)), new_len, [], line
            )
            current.hunks.append(hunk)
            remaining = [old_len, new_len]
            continue
    for file_patch in files:
        for each in file_patch.hunks:
            olds = sum(1 for tag, _ in each.lines if tag in (" ", "-"))
            news = sum(1 for tag, _ in each.lines if tag in (" ", "+"))
            if olds != each.old_len or news != each.new_len:
                raise PatchError(f"{file_patch.path}: truncated hunk {each.header}")
    if not files:
        raise PatchError("no file changes found")
    return files


def relative_path(path: str, package: str) -> str:
    """Strip a patch path down to the part that starts at ``package``."""
    parts = [part for part in path.split("/") if part and part != "."]
    if package in parts:
        return "/".join(parts[parts.index(package) :])
    raise PatchError(f"path {path!r} is outside package {package!r}")


def _find(lines: Sequence[str], expected: Sequence[str], guess: int, floor: int) -> int:
    last = len(lines) - len(expected)
    if last < floor:
        return -1
    guess = min(max(guess, floor), last)
    for distance in range(0, max(guess - floor, last - guess) + 1):
        for position in (guess - distance, guess + distance):
            if floor <= position <= last and list(
                lines[position : position + len(expected)]
            ) == list(expected):
                return position
    return -1


def apply_hunks(lines: Sequence[str], hunks: Iterable[Hunk], name: str) -> List[str]:
    out: List[str] = []
    cursor = 0
    offset = 0
    for hunk in hunks:
        expected = [text for tag, text in hunk.lines if tag in (" ", "-")]
        replacement = [text for tag, text in hunk.lines if tag in (" ", "+")]
        start = hunk.old_start - 1 if hunk.old_len else hunk.old_start
        if expected:
            position = _find(lines, expected, start + offset, cursor)
        else:
            position = min(max(start + offset, cursor), len(lines))
        if position < 0:
            raise PatchError(f"{name}: hunk {hunk.header} does not match")
        out.extend(lines[cursor:position])
        out.extend(replacement)
        cursor = position + len(expected)
        offset = position - start
    out.extend(lines[cursor:])
    return out


class Tree:
    """Pending file contents under ``root``; nothing is written until commit."""

    def __init__(self, root: Path, package: str):
        self.root = Path(root)
        self.package = package
        self._contents: Dict[str, Optional[List[str]]] = {}

    def _load(self, rel: str) -> Optional[List[str]]:
        if rel in self._contents:
            return self._contents[rel]
        path = self.root / rel
        if not path.is_file():
            return None
        try:
            return split_lines(path.read_bytes().decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise PatchError(f"{rel}: not UTF-8 text") from exc

    def apply(self, patches: Sequence[FilePatch]) -> None:
        """Apply ``patches`` to the pending state, or raise and change nothing."""
        staged: Dict[str, Optional[List[str]]] = {}

        def current(rel: str) -> Optional[List[str]]:
            return staged[rel] if rel in staged else self._load(rel)

        for file_patch in patches:
            rel = relative_path(file_patch.path, self.package)
            existing = current(rel)
            if file_patch.old_path is None:
                if existing is not None:
                    raise PatchError(f"{rel}: new file already exists")
                staged[rel] = apply_hunks([], file_patch.hunks, rel)
            elif file_patch.new_path is None:
                if existing is None:
                    raise PatchError(f"{rel}: file to delete is missing")
                if apply_hunks(existing, file_patch.hunks, rel):
                    raise PatchError(f"{rel}: file to delete has other contents")
                staged[rel] = None
            else:
                if existing is None:
                    raise PatchError(f"{rel}: file is missing")
                staged[rel] = apply_hunks(existing, file_patch.hunks, rel)
        self._contents.update(staged)

    def snapshot(self) -> Dict[str, Optional[List[str]]]:
        return dict(self._contents)

    def restore(self, snapshot: Dict[str, Optional[List[str]]]) -> None:
        self._contents = dict(snapshot)

    def rebased(self, root: Path) -> "Tree":
        """The same pending changes, to be written under another root."""
        other = Tree(root, self.package)
        other._contents = dict(self._contents)
        return other

    def changes(self) -> Dict[str, Optional[str]]:
        return {
            rel: (None if lines is None else "".join(lines))
            for rel, lines in self._contents.items()
        }

    def commit(self) -> Dict[str, Optional[str]]:
        """Write every pending change; restore the originals if a write fails."""
        originals: Dict[Path, Optional[bytes]] = {}
        written: Dict[str, Optional[str]] = {}
        try:
            for rel, text in sorted(self.changes().items()):
                path = self.root / rel
                originals[path] = path.read_bytes() if path.is_file() else None
                if text is None:
                    path.unlink()
                    written[str(path)] = None
                    continue
                data = text.encode("utf-8")
                write_atomic(path, data)
                written[str(path)] = hashlib.sha256(data).hexdigest()
        except OSError:
            for path, data in originals.items():
                try:
                    if data is None:
                        if path.exists() or path.is_symlink():
                            path.unlink()
                    else:
                        write_atomic(path, data)
                except OSError:
                    pass
            raise
        return written


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = 0o644
    if path.exists():
        mode = os.stat(path).st_mode & 0o7777
    handle, temp = tempfile.mkstemp(prefix=".tlpatch-", dir=str(path.parent))
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
        os.chmod(temp, mode)
        # Replaces a symlink itself, never the file it points to.
        os.replace(temp, path)
    except BaseException:
        if os.path.exists(temp):
            os.unlink(temp)
        raise


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _within(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


def build_mirror(package_dir: Path, site: Path) -> Path:
    """Create ``site/<package>`` mirroring ``package_dir``; replace any old one."""
    package_dir = Path(package_dir).resolve()
    site = Path(site).resolve()
    target = site / package_dir.name
    if _within(target, package_dir) or _within(package_dir, target):
        raise ValueError(f"--site {site} overlaps the installed package {package_dir}")
    if target.is_symlink() or target.is_file():
        target.unlink()
    elif target.is_dir():
        shutil.rmtree(target)
    for current, directories, files in os.walk(package_dir):
        relative = Path(current).relative_to(package_dir)
        destination = target / relative
        destination.mkdir(parents=True, exist_ok=True)
        linked = [name for name in directories if (Path(current) / name).is_symlink()]
        for name in linked:
            os.symlink((Path(current) / name).resolve(), destination / name)
        directories[:] = [
            name for name in directories if name != "__pycache__" and name not in linked
        ]
        for name in files:
            if name.endswith((".pyc", ".pyo")):
                continue
            os.symlink(Path(current) / name, destination / name)
    return target


def materialize(site: Path, relative_files: Iterable[str]) -> None:
    """Make parent directories real so writes never follow a symlink into the install."""
    site = Path(site)
    for rel in relative_files:
        current = site
        for part in Path(rel).parts[:-1]:
            current = current / part
            if current.is_symlink():
                source = current.resolve()
                current.unlink()
                current.mkdir()
                if source.is_dir():
                    for child in source.iterdir():
                        if child.name != "__pycache__":
                            os.symlink(child, current / child.name)
            else:
                current.mkdir(exist_ok=True)
        parent = (site / rel).parent.resolve()
        if not _within(parent, site.resolve()):
            raise ValueError(f"{rel} would be written outside the mirror {site}")
