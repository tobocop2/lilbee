"""Profile files: the file format, its validation, discovery across the folders, and writes."""

from __future__ import annotations

import re
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import cache, partial
from importlib.metadata import version as installed_version
from pathlib import Path
from typing import Any, TypeVar

import tomli_w
from packaging.version import InvalidVersion, Version
from pydantic import ValidationError

from lilbee.core.client_text import client_words, for_client, recorded
from lilbee.core.config import Config, cfg
from lilbee.core.config.enums import ProfileScope
from lilbee.core.config.model import ignore_not_settings
from lilbee.core.config.resolve import PROFILE_FIELDS, builtin_value
from lilbee.core.file_names import DEVICE_NAMES
from lilbee.core.security import write_text_atomically
from lilbee.core.system import canonical_data_root, default_data_dir
from lilbee.core.toml_read import loads_toml

T = TypeVar("T")

PROFILES_DIRNAME = "profiles"
BUILTIN_DIRNAME = "builtin"
PROFILE_SUFFIX = ".toml"
PACKAGE_PROFILES_DIR = Path(__file__).resolve().parent.parent / PROFILES_DIRNAME
MAX_PROFILE_BYTES = 256 * 1024

DEFAULT_PROFILE_NAME = "Default"
PROFILE_FORMAT = 1

META_TABLE = "profile"
VALUES_TABLE = "values"
_TOP_LEVEL_KEYS = frozenset({META_TABLE, VALUES_TABLE})
_STRING_META_KEYS = ("name", "description", "tested_on", "min_lilbee", "evidence")
_META_KEYS = frozenset({*_STRING_META_KEYS, "authors", "format"})
_AUTHOR_KEYS = frozenset({"name", "github"})

MAX_NAME_LENGTH = 40
_NAME_PATTERN = re.compile(rf"[A-Za-z0-9 _()-]{{1,{MAX_NAME_LENGTH}}}")
# words a profile name cannot be: fixed route words and the file names Windows keeps for devices
RESERVED_NAME_KEYS = frozenset(
    {
        "active",
        "new",
        "discard",
        "import",
        "validate",
        *(name.lower() for name in DEVICE_NAMES),
    }
)
# Where the TOML parser says the fault is; the digits are the one part of its text a client gets.
_TOML_PLACE = re.compile(r"\(at (line \d+, column \d+)\)")
_KEY_DROPPED = re.compile(r"[()]")
_KEY_SEPARATORS = re.compile(r"[\s_-]+")


class ProfileFolder(StrEnum):
    """A folder lilbee reads profiles from, highest precedence first."""

    PROJECT = "project"
    GLOBAL = "global"
    BUILTIN = "builtin"


class NameProblem(StrEnum):
    """Why a name cannot go on a new profile file in a folder."""

    EMPTY = "empty"
    INVALID = "invalid"
    RESERVED = "reserved"
    RESERVED_WORD = "reserved_word"
    TAKEN = "taken"


class ProfileFileError(ValueError):
    """A profile file lilbee cannot use, with the reason as its message."""


class ProfileNameClashError(ProfileFileError):
    """A write's profile name already names another file in the same folder."""


@dataclass(frozen=True)
class ProfileAuthor:
    """One credited author of a profile."""

    name: str
    github: str | None


@dataclass(frozen=True)
class ProfileFile:
    """A valid profile file: its metadata and the settings it holds."""

    name: str
    description: str | None
    authors: tuple[ProfileAuthor, ...]
    tested_on: str | None
    format: int
    min_lilbee: str | None
    evidence: str | None
    values: Mapping[str, Any]


@dataclass(frozen=True)
class ProfileEntry:
    """One profile file found in a folder; broken files carry the reason in ``error``."""

    name: str
    folder: ProfileFolder
    path: Path
    file: ProfileFile | None
    error: str | None
    shadowed_by: ProfileFolder | None = None


@dataclass(frozen=True)
class ProfileCatalog:
    """Every profile file found: Default, then the other built-ins, then the rest."""

    entries: tuple[ProfileEntry, ...]

    def usable_names(self) -> list[str]:
        """Names a pick can apply: valid profiles that no higher folder hides."""
        return [e.name for e in self.entries if e.file is not None and e.shadowed_by is None]

    def find(self, name: str) -> ProfileEntry | None:
        """The entry a name picks: the highest-precedence one with that lookup key."""
        key = profile_key(name)
        return next(
            (e for e in self.entries if e.shadowed_by is None and profile_key(e.name) == key),
            None,
        )


def profile_key(name: str) -> str:
    """The lookup key of a name and the stem of a file lilbee writes for it: a lowercase slug."""
    words = _KEY_DROPPED.sub("", name.casefold())
    return _KEY_SEPARATORS.sub("-", words).strip("-")


def profile_folders(data_root: Path) -> list[tuple[ProfileFolder, Path]]:
    """The profile folders for *data_root*, highest precedence first."""
    global_root = default_data_dir()
    folders = [
        (ProfileFolder.GLOBAL, global_root / PROFILES_DIRNAME),
        (ProfileFolder.BUILTIN, PACKAGE_PROFILES_DIR / BUILTIN_DIRNAME),
    ]
    if canonical_data_root(data_root) != canonical_data_root(global_root):
        folders.insert(0, (ProfileFolder.PROJECT, data_root / PROFILES_DIRNAME))
    return folders


def _needs_newer(min_lilbee: str | None) -> str | None:
    """The "needs a newer lilbee" message when *min_lilbee* is above the running version."""
    if min_lilbee is None or Version(min_lilbee) <= Version(installed_version("lilbee")):
        return None
    return f"Needs lilbee {min_lilbee} or newer"


def _optional_str(meta: Mapping[str, Any], key: str) -> str | None:
    value = meta.get(key)
    # untyped TOML: a metadata field can hold any TOML type
    if value is not None and not isinstance(value, str):
        raise for_client(ProfileFileError(f"{key} must be text"))
    return value


def _parse_author(raw: Any) -> ProfileAuthor:
    # untyped TOML: each author must be a table with a text name
    if not isinstance(raw, dict) or not isinstance(raw.get("name"), str):
        raise for_client(ProfileFileError("Each author needs a name"))
    unknown = sorted(set(raw) - _AUTHOR_KEYS)
    if unknown:
        raise for_client(ProfileFileError(f"Unknown author field: {unknown[0]}"))
    return ProfileAuthor(name=raw["name"], github=_optional_str(raw, "github"))


def _parse_authors(meta: Mapping[str, Any]) -> tuple[ProfileAuthor, ...]:
    raw = meta.get("authors", [])
    # untyped TOML: authors must be an array of tables
    if not isinstance(raw, list):
        raise for_client(ProfileFileError("authors must be a list of { name, github } tables"))
    return tuple(_parse_author(item) for item in raw)


def _parse_format(meta: Mapping[str, Any]) -> int:
    value = meta.get("format", PROFILE_FORMAT)
    if value != PROFILE_FORMAT or isinstance(value, bool):
        raise for_client(
            ProfileFileError(
                f"Unknown profile format {value!r}; this lilbee reads format {PROFILE_FORMAT}"
            )
        )
    return PROFILE_FORMAT


def _parse_min_lilbee(meta: Mapping[str, Any]) -> str | None:
    value = _optional_str(meta, "min_lilbee")
    if value is None:
        return None
    try:
        Version(value)
    except InvalidVersion:
        raise for_client(ProfileFileError(f"min_lilbee is not a version: {value!r}")) from None
    return value


def _bad_name(name: str) -> bool:
    return _NAME_PATTERN.fullmatch(name) is None or not profile_key(name)


def _check_name(meta: Mapping[str, Any], stem: str) -> str:
    raw = _optional_str(meta, "name")
    name = stem if raw is None else raw
    if _bad_name(name):
        raise for_client(
            ProfileFileError(
                f"Bad name {name!r}: use 1 to {MAX_NAME_LENGTH} ASCII letters, digits, spaces, "
                "hyphens, underscores or parentheses"
            )
        )
    if profile_key(name) in RESERVED_NAME_KEYS:
        raise for_client(ProfileFileError(f"Reserved name: {name} cannot name a profile"))
    return name


def _assign(trial: Config, key: str, value: Any) -> Any:
    """*value* as *trial* holds it after its field validator runs; raises on a bad value."""
    try:
        setattr(trial, key, value)
    except ValidationError as exc:
        raise for_client(
            ProfileFileError(f"Bad value for {key}: {exc.errors()[0]['msg']}")
        ) from None
    return getattr(trial, key)


def normalized_values(values: Mapping[str, Any]) -> dict[str, Any]:
    """Each value as Config holds it once its field validator runs; raises on a bad value."""
    trial = cfg.model_copy()
    return {key: _assign(trial, key, value) for key, value in values.items()}


def _normalized(trial: Config, key: str, value: Any, min_lilbee: str | None) -> Any:
    """*value* as Config holds it; raises when *key* is not a profile setting or *value* is bad."""
    if key not in Config.model_fields:
        raise for_client(ProfileFileError(_needs_newer(min_lilbee) or f"Unknown setting: {key}"))
    if key not in PROFILE_FIELDS:
        raise for_client(ProfileFileError(f"Profiles cannot set {key}"))
    try:
        return _assign(trial, key, value)
    except ProfileFileError as exc:
        raise for_client(ProfileFileError(_needs_newer(min_lilbee) or str(exc))) from None


def _overlap_problems(values: Mapping[str, Any]) -> list[str]:
    size, overlap = values.get("chunk_size"), values.get("chunk_overlap")
    if size is not None and overlap is not None and overlap >= size:
        return [f"chunk_overlap ({overlap}) must be < chunk_size ({size})"]
    return []


def _evidence_problems(values: Mapping[str, Any], evidence: str | None) -> list[str]:
    """A built-in profile sets a retrieval value unequal to the default only with evidence."""
    if evidence is not None:
        return []
    return [
        f"Sets retrieval setting {key} without evidence"
        for key, value in values.items()
        if PROFILE_FIELDS[key] is ProfileScope.RETRIEVAL and value != builtin_value(key)
    ]


def _value_problems(
    raw: Mapping[str, Any],
    min_lilbee: str | None,
    folder: ProfileFolder,
    evidence: str | None,
    label: str,
) -> list[str]:
    problems: list[str] = []
    normalized: dict[str, Any] = {}
    trial = cfg.model_copy()
    ignored = ignore_not_settings(label, raw)
    for key, value in raw.items():
        if key in ignored:
            continue
        try:
            normalized[key] = _normalized(trial, key, value, min_lilbee)
        except ProfileFileError as exc:
            problems.append(str(exc))
    problems += _overlap_problems(normalized)
    if folder is ProfileFolder.BUILTIN:
        problems += _evidence_problems(normalized, evidence)
    return problems


def _checked(problems: list[str], check: Callable[[], T]) -> T | None:
    """The result of *check*, or None with its reason added to *problems*."""
    try:
        return check()
    except ProfileFileError as exc:
        problems.append(str(exc))
        return None


def _meta_problems(meta: Mapping[str, Any], stem: str) -> tuple[list[str], str | None]:
    """Every problem in the ``[profile]`` table, and its ``min_lilbee`` when that is valid."""
    problems = [f"Unknown profile field: {key}" for key in sorted(set(meta) - _META_KEYS)]
    _checked(problems, partial(_check_name, meta, stem))
    for key in ("description", "tested_on", "evidence"):
        _checked(problems, partial(_optional_str, meta, key))
    min_lilbee = _checked(problems, partial(_parse_min_lilbee, meta))
    _checked(problems, partial(_parse_authors, meta))
    _checked(problems, partial(_parse_format, meta))
    return problems, min_lilbee


def profile_problems(data: Mapping[str, Any], stem: str, folder: ProfileFolder) -> list[str]:
    """Every reason parsed TOML is not a valid profile file; empty when it is one."""
    problems = [f"Unknown table: {key}" for key in sorted(set(data) - _TOP_LEVEL_KEYS)]
    meta = data.get(META_TABLE, {})
    # untyped TOML: [profile] must be a table
    if not isinstance(meta, dict):
        problems.append("[profile] must be a table")
        meta = {}
    meta_problems, min_lilbee = _meta_problems(meta, stem)
    problems += meta_problems
    raw = data.get(VALUES_TABLE)
    # untyped TOML: [values] must be a table
    if not isinstance(raw, dict):
        problems.append("Missing [values] table")
    else:
        evidence = meta.get("evidence")
        # untyped TOML: a non-text evidence is already a problem and counts as none
        evidence = evidence if isinstance(evidence, str) else None
        problems += _value_problems(raw, min_lilbee, folder, evidence, f"{stem}{PROFILE_SUFFIX}")
    return list(dict.fromkeys(problems))


def parse_profile(data: Mapping[str, Any], stem: str, folder: ProfileFolder) -> ProfileFile:
    """Validate parsed TOML as a profile file; raises ``ProfileFileError`` with the first reason."""
    problems = profile_problems(data, stem, folder)
    if problems:
        raise for_client(ProfileFileError(problems[0]))
    meta = data.get(META_TABLE, {})
    return ProfileFile(
        name=_check_name(meta, stem),
        description=meta.get("description"),
        authors=_parse_authors(meta),
        tested_on=meta.get("tested_on"),
        format=PROFILE_FORMAT,
        min_lilbee=meta.get("min_lilbee"),
        evidence=meta.get("evidence"),
        # A key that is not a setting passed the checks with a warning and is left out.
        values={k: v for k, v in data[VALUES_TABLE].items() if k in Config.model_fields},
    )


def _check_size(size: int) -> None:
    """Raise ``ProfileFileError`` when *size* bytes is over the profile file cap."""
    if size > MAX_PROFILE_BYTES:
        raise for_client(
            ProfileFileError(
                f"The file is over {MAX_PROFILE_BYTES // 1024} KB, too large for a profile file"
            )
        )


def _not_toml(exc: tomllib.TOMLDecodeError) -> str:
    """The refusal of a text that is not TOML, for a client: the place, none of the text."""
    place = _TOML_PLACE.search(str(exc))
    where = f" at {place[1]}" if place else ""
    return f"Not valid TOML{where}. Correct the text, then try again."


def _parse_toml(text: str) -> dict[str, Any]:
    """The parsed TOML in *text*; raises ``ProfileFileError`` when it is too large or not TOML."""
    _check_size(len(text.encode("utf-8")))
    try:
        return loads_toml(text)
    except tomllib.TOMLDecodeError as exc:
        raise for_client(ProfileFileError(f"Not valid TOML: {exc}"), _not_toml(exc)) from None


def read_profile_text(path: Path) -> str:
    """The text of the file at *path*; raises ``ProfileFileError`` when it cannot be read."""
    try:
        with path.open("rb") as f:
            data = f.read(MAX_PROFILE_BYTES + 1)
    except FileNotFoundError:
        raise for_client(
            ProfileFileError(f"No file at {path}"), "The profile file does not exist."
        ) from None
    except OSError as exc:
        raise for_client(
            ProfileFileError(f"Cannot read the file: {exc}"),
            f"Cannot read the file: {client_words(exc)}",
        ) from None
    _check_size(len(data))
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise for_client(ProfileFileError("Not UTF-8 text")) from None


def _load_toml(path: Path) -> dict[str, Any]:
    """The parsed TOML at *path*; raises ``ProfileFileError`` when it cannot be read or parsed."""
    return _parse_toml(read_profile_text(path))


def read_entry(path: Path, folder: ProfileFolder) -> ProfileEntry:
    """Read and validate one profile file; a broken file is returned with its reason."""
    try:
        data = _load_toml(path)
    except ProfileFileError as exc:
        return ProfileEntry(path.stem, folder, path, None, recorded(exc))
    try:
        profile = parse_profile(data, path.stem, folder)
    except ProfileFileError as exc:
        return ProfileEntry(_entry_name(data, path.stem), folder, path, None, str(exc))
    return ProfileEntry(profile.name, folder, path, profile, None)


def _entry_name(data: Mapping[str, Any], stem: str) -> str:
    """The name a broken file shows under: its own name when readable, else the file stem."""
    meta = data.get(META_TABLE)
    # untyped TOML: a broken file's [profile] table may hold anything
    name = meta.get("name") if isinstance(meta, dict) else None
    return name if isinstance(name, str) else stem


def _read_folder(folder: ProfileFolder, path: Path) -> list[ProfileEntry]:
    """Every profile file in *path*, sorted by file name; a missing folder is empty."""
    if not path.is_dir():
        return []
    files = sorted(p for p in path.glob(f"*{PROFILE_SUFFIX}") if p.is_file())
    return _mark_duplicates([read_entry(p, folder) for p in files])


def _broken(entry: ProfileEntry, reason: str) -> ProfileEntry:
    return replace(entry, file=None, error=reason)


def _mark_duplicates(entries: list[ProfileEntry]) -> list[ProfileEntry]:
    """Mark every entry whose lookup key another entry in the same folder shares."""
    keys = [profile_key(e.name) for e in entries]
    return [
        _broken(e, f"Duplicate name in the {e.folder.value} folder") if keys.count(key) > 1 else e
        for e, key in zip(entries, keys, strict=True)
    ]


def _reserved_reason(name: str) -> str:
    return f"Reserved name: {name} is a built-in profile"


def _settle_names(entries: list[ProfileEntry]) -> list[ProfileEntry]:
    """Break non-builtin entries that take a built-in name; shadow each lower entry by name."""
    reserved = {profile_key(e.name) for e in entries if e.folder is ProfileFolder.BUILTIN}
    owner: dict[str, ProfileFolder] = {}
    settled: list[ProfileEntry] = []
    for entry in entries:
        key = profile_key(entry.name)
        if entry.folder is not ProfileFolder.BUILTIN and key in reserved:
            entry = _broken(entry, _reserved_reason(entry.name))
            settled.append(replace(entry, shadowed_by=ProfileFolder.BUILTIN))
            continue
        winner = owner.setdefault(key, entry.folder)
        settled.append(entry if winner is entry.folder else replace(entry, shadowed_by=winner))
    return settled


def scan(folders: Sequence[tuple[ProfileFolder, Path]]) -> ProfileCatalog:
    """Read every profile file in *folders*, given highest precedence first.

    The catalog lists Default, then the other built-ins, then the rest.
    """
    entries = [entry for folder, path in folders for entry in _read_folder(folder, path)]
    return ProfileCatalog(entries=tuple(sorted(_settle_names(entries), key=_listing_rank)))


def _listing_rank(entry: ProfileEntry) -> int:
    """Sort key that lists Default first, then the other built-ins, then every other profile."""
    if entry.folder is not ProfileFolder.BUILTIN:
        return 2
    return 0 if profile_key(entry.name) == profile_key(DEFAULT_PROFILE_NAME) else 1


@dataclass(frozen=True)
class ProfileStore:
    """Scans the profile folders of the current data root on each call."""

    def scan(self) -> ProfileCatalog:
        """Every profile visible from ``cfg.data_root`` now."""
        return scan(profile_folders(cfg.data_root))


@dataclass(frozen=True)
class ProfileValidation:
    """Every problem found in one profile file; empty ``problems`` means it is valid."""

    path: Path
    name: str
    problems: tuple[str, ...]

    @property
    def valid(self) -> bool:
        """True when the file has no problems."""
        return not self.problems


@dataclass(frozen=True)
class PlannedWrite:
    """A validated profile file and the free path it goes to; nothing is written until ``write``."""

    path: Path
    folder: ProfileFolder
    profile: ProfileFile
    text: str
    replacing: Path | None

    def write(self) -> Path:
        """Write the file atomically, then remove the file it replaces when that is another file."""
        stale = (
            None
            if self.replacing is None or _same_file(self.replacing, self.path)
            else self.replacing
        )
        write_text_atomically(self.path, self.text)
        if stale is not None:
            stale.unlink(missing_ok=True)
        return self.path


def _same_file(first: Path, second: Path) -> bool:
    """True when both paths exist and name one file, whatever their spelling or case."""
    try:
        return first.samefile(second)
    except OSError:
        return False


@cache
def _keys_in(folder: Path) -> frozenset[str]:
    """The lookup keys of the built-in files in *folder*, which ship with the package."""
    return frozenset(profile_key(e.name) for e in _read_folder(ProfileFolder.BUILTIN, folder))


def builtin_keys() -> frozenset[str]:
    """The lookup keys of the built-in profiles, which no other profile may take."""
    return _keys_in(PACKAGE_PROFILES_DIR / BUILTIN_DIRNAME)


def validate_file(path: Path, folder: ProfileFolder) -> ProfileValidation:
    """Every problem with *path* as a profile file in *folder*."""
    try:
        text = read_profile_text(path)
    except ProfileFileError as exc:
        return ProfileValidation(path, path.stem, (recorded(exc),))
    return validate_text(text, path, folder)


def validate_text(text: str, path: Path, folder: ProfileFolder) -> ProfileValidation:
    """Every problem with *text*, the content of the file at *path*, as a profile in *folder*."""
    try:
        data = _parse_toml(text)
    except ProfileFileError as exc:
        return ProfileValidation(path, path.stem, (recorded(exc),))
    name = _entry_name(data, path.stem)
    problems = profile_problems(data, path.stem, folder)
    if folder is not ProfileFolder.BUILTIN and profile_key(name) in builtin_keys():
        problems.append(_reserved_reason(name))
    return ProfileValidation(path, name, tuple(problems))


def profile_text(profile: ProfileFile) -> str:
    """*profile* as the text of a clean profile file."""
    authors = [
        {k: v for k, v in (("name", a.name), ("github", a.github)) if v is not None}
        for a in profile.authors
    ]
    meta = {
        "name": profile.name,
        "description": profile.description,
        "authors": authors or None,
        "tested_on": profile.tested_on,
        "format": profile.format,
        "min_lilbee": profile.min_lilbee,
        "evidence": profile.evidence,
    }
    table = {key: value for key, value in meta.items() if value is not None}
    return tomli_w.dumps({META_TABLE: table, VALUES_TABLE: dict(profile.values)})


def parse_text(text: str, stem: str, folder: ProfileFolder) -> ProfileFile:
    """Validate *text* as a profile file named *stem* when it names none; raises on a problem."""
    return parse_profile(_parse_toml(text), stem, folder)


def _clash(directory: Path, planned: Path, replacing: Path | None) -> Path | None:
    """A file in *directory*, other than *replacing*, at *planned* or holding the same name."""
    if not directory.is_dir():
        return None
    key = planned.stem.casefold()
    for path in sorted(directory.glob(f"*{PROFILE_SUFFIX}")):
        if path != replacing and key in _name_keys(_file_name(path), path):
            return path
    return None


def _file_name(path: Path) -> str:
    """The name the file at *path* shows under, read without validating its values."""
    try:
        return _entry_name(_load_toml(path), path.stem)
    except ProfileFileError:
        return path.stem


def _name_keys(name: str, path: Path) -> tuple[str, str]:
    """The keys a profile takes: its name and its file stem, since a file system can fold case."""
    return profile_key(name), path.stem.casefold()


def name_problem(name: str, folder: ProfileFolder, catalog: ProfileCatalog) -> NameProblem | None:
    """Why ``plan_write`` would refuse *name* in *folder*, judged from *catalog*, or None."""
    if not name.strip():
        return NameProblem.EMPTY
    if _bad_name(name):
        return NameProblem.INVALID
    key = profile_key(name)
    if key in RESERVED_NAME_KEYS:
        return NameProblem.RESERVED_WORD
    taken = {(e.folder, k) for e in catalog.entries for k in _name_keys(e.name, e.path)}
    if (ProfileFolder.BUILTIN, key) in taken:
        return NameProblem.RESERVED
    return NameProblem.TAKEN if (folder, key) in taken else None


def plan_write(
    directory: Path, folder: ProfileFolder, text: str, *, stem: str, replacing: Path | None = None
) -> PlannedWrite:
    """Validate *text* and pick its file in *directory*, named by the profile's slug.

    Raises ``ProfileFileError`` when the text is invalid or another file there has the name;
    *replacing* is the file this write supersedes.
    """
    profile = parse_text(text, stem, folder)
    key = profile_key(profile.name)
    if key in builtin_keys():
        raise for_client(ProfileFileError(_reserved_reason(profile.name)))
    path = directory / f"{key}{PROFILE_SUFFIX}"
    clash = _clash(directory, path, replacing)
    if clash is not None:
        raise for_client(
            ProfileNameClashError(f"A profile named {profile.name} already exists: {clash}"),
            f"A profile named {profile.name} already exists: {clash.name}",
        )
    return PlannedWrite(path, folder, profile, text, replacing)
