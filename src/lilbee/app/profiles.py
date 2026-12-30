"""Profile use cases: list, show, the active profile, diff, apply, and the file operations."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any

import tomli_w

from lilbee.app.settings import (
    apply_profile_layer,
    index_has_chunks,
    inert_reindex_keys,
    list_settings,
    ocr_off_vision_notice,
    reset_settings,
)
from lilbee.app.status import held_out_sources
from lilbee.config_meta import PUBLIC_CONFIG_FIELDS, REINDEX_FIELDS
from lilbee.core import settings as persistent_settings
from lilbee.core.client_text import ClientFacing, client_text, for_client, full_text, joined
from lilbee.core.config import cfg
from lilbee.core.config.enums import ProfileScope, SettingCaller, SettingSource
from lilbee.core.config.resolve import (
    PROFILE_FIELDS,
    Resolved,
    SettingLayers,
    builtin_value,
    read_layers,
    read_profile_table,
    read_table_and_layers,
    resolve,
)
from lilbee.core.profile_files import (
    DEFAULT_PROFILE_NAME,
    META_TABLE,
    PROFILE_FORMAT,
    PROFILE_SUFFIX,
    VALUES_TABLE,
    PlannedWrite,
    ProfileAuthor,
    ProfileCatalog,
    ProfileEntry,
    ProfileFile,
    ProfileFileError,
    ProfileFolder,
    ProfileStore,
    ProfileValidation,
    normalized_values,
    parse_text,
    plan_write,
    profile_folders,
    profile_key,
    profile_text,
    read_entry,
    read_profile_text,
    validate_file,
    validate_text,
)
from lilbee.core.remedy import Step, remedy

_OVERRIDE_SOURCES = frozenset({SettingSource.ENV, SettingSource.USER})
_SAVE_FOLDERS = frozenset({ProfileFolder.PROJECT, ProfileFolder.GLOBAL})

ANALYZE_DESCRIPTION = (
    "Recommended by " + remedy(Step.ANALYZE, "lilbee analyze") + " for this corpus."
)

MCP_PROFILES_DISABLED_HINT = (
    "The profile tools are off. Turn them on with settings_set mcp_profiles_enabled true, "
    "then reconnect the MCP server."
)


class ProfileNotFoundError(ClientFacing, ValueError):
    """No profile has the name asked for."""


class ProfileEffect(StrEnum):
    """When a changed profile value takes effect."""

    REINDEX = "reindex"
    NEW_FILES_ONLY = "new_files_only"
    NOW = "now"


class ProfileStatus(StrEnum):
    """How the applied profile's file compares with the copy recorded on apply."""

    CURRENT = "current"
    CHANGED = "changed"
    MISSING = "missing"
    BROKEN = "broken"


@dataclass(frozen=True)
class DiffRow:
    """One setting a profile apply changes."""

    key: str
    current: Any
    current_source: SettingSource
    new: Any
    effect: ProfileEffect


@dataclass(frozen=True)
class ProfileDiff:
    """What applying a profile changes, which set values it keeps, and how many it never touches."""

    name: str
    changes: tuple[DiffRow, ...]
    kept: tuple[str, ...]
    untouched_count: int


@dataclass(frozen=True)
class ChangeRow:
    """A profile setting config.toml sets, next to the value and source it falls back to."""

    key: str
    yours: Any
    profile_value: Any
    profile_source: SettingSource
    effect: ProfileEffect


@dataclass(frozen=True)
class ActiveProfile:
    """The project's applied profile, its recorded values, your changes, and its file's state."""

    name: str
    values: Mapping[str, Any]
    status: ProfileStatus
    changes: tuple[ChangeRow, ...]
    error: str | None = None
    entry: ProfileEntry | None = None


@dataclass(frozen=True)
class ProfileLocation:
    """A profile file an operation wrote or removed."""

    name: str
    folder: ProfileFolder
    path: Path


@dataclass(frozen=True)
class SaveResult:
    """A saved profile file, the settings of yours it took over, and any notice the write
    raises."""

    location: ProfileLocation
    absorbed: tuple[str, ...]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class DiscardResult:
    """Your settings removed so the profile's values show through, whether to rebuild, and
    any notice the discard raises."""

    dropped: tuple[str, ...]
    reindex_required: bool
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class ApplyResult:
    """The outcome of a profile apply, and any notice it raises."""

    name: str
    changes: tuple[DiffRow, ...]
    reindex_required: bool
    new_files_only: tuple[str, ...]
    kept: tuple[str, ...]
    warnings: tuple[str, ...] = ()


def effect_of(key: str) -> ProfileEffect:
    """When a change to the profile setting *key* takes effect."""
    if key in REINDEX_FIELDS:
        return ProfileEffect.REINDEX
    if PROFILE_FIELDS[key] is ProfileScope.INGEST:
        return ProfileEffect.NEW_FILES_ONLY
    return ProfileEffect.NOW


def list_profiles(store: ProfileStore) -> ProfileCatalog:
    """Every profile file: the Default profile, the other built-ins, then the rest."""
    return store.scan()


def show(store: ProfileStore, name: str) -> ProfileEntry:
    """The entry *name* picks; raises ``ValueError`` when no profile has that name."""
    entry = store.scan().find(name)
    if entry is None:
        table, _ = read_table_and_layers(cfg.data_root)
        if table.name and profile_key(table.name) == profile_key(name):
            raise ProfileNotFoundError(
                f"No profile named {name!r}. {name!r} is this project's active profile, "
                "but no profile file has that name; the copy saved when you applied it "
                "stays in use. Save or import a profile with that name, or apply another "
                "profile."
            )
        raise ProfileNotFoundError(f"No profile named {name!r}")
    return entry


def _valid_file(entry: ProfileEntry) -> ProfileFile:
    """The profile file of *entry*; raises ``ValueError`` when it is broken."""
    if entry.file is None:
        refusal = joined(f"Profile {entry.name!r} cannot be used: ", entry.error or "")
        raise for_client(ValueError(full_text(refusal)), str(refusal))
    return entry.file


def usable(store: ProfileStore, name: str) -> ProfileFile:
    """The valid profile file *name* picks; raises ``ValueError`` when missing or broken."""
    return _valid_file(show(store, name))


def _file_status(entry: ProfileEntry | None, recorded: Mapping[str, Any]) -> ProfileStatus:
    if entry is None:
        return ProfileStatus.MISSING
    if entry.file is None:
        return ProfileStatus.BROKEN
    if dict(entry.file.values) != dict(recorded):
        return ProfileStatus.CHANGED
    return ProfileStatus.CURRENT


def active(store: ProfileStore) -> ActiveProfile:
    """The applied profile and whether its file is current, changed, gone or broken."""
    table, layers = read_table_and_layers(cfg.data_root)
    name = table.name or DEFAULT_PROFILE_NAME
    entry = store.scan().find(name)
    changes = _changes_in(layers)
    if profile_key(name) == profile_key(DEFAULT_PROFILE_NAME):
        return ActiveProfile(name, table.values, ProfileStatus.CURRENT, changes, entry=entry)
    error = entry.error if entry is not None else None
    status = _file_status(entry, table.values)
    return ActiveProfile(name, table.values, status, changes, error, entry)


def _diff(profile: ProfileFile) -> ProfileDiff:
    layers = read_layers(cfg.data_root)
    current = {key: resolve(key, layers) for key in PROFILE_FIELDS}
    kept = tuple(key for key in profile.values if current[key].source in _OVERRIDE_SOURCES)
    after = replace(layers, profile=dict(profile.values))
    open_keys = [key for key in PROFILE_FIELDS if current[key].source not in _OVERRIDE_SOURCES]
    new_values = normalized_values({key: resolve(key, after).value for key in open_keys})
    changes = tuple(
        DiffRow(key, getattr(cfg, key), current[key].source, new_values[key], effect_of(key))
        for key in open_keys
        if new_values[key] != getattr(cfg, key)
    )
    return ProfileDiff(
        name=profile.name,
        changes=changes,
        kept=kept,
        untouched_count=len(PUBLIC_CONFIG_FIELDS - set(PROFILE_FIELDS)),
    )


def preview(name: str, values: Mapping[str, Any]) -> ProfileDiff:
    """What applying an unsaved profile of *values* changes and which set values it keeps."""
    return _diff(_bare(name, values))


def diff(store: ProfileStore, name: str) -> ProfileDiff:
    """What applying *name* changes; raises ``ValueError`` when it is missing or broken."""
    return _diff(usable(store, name))


class RebuildReason(StrEnum):
    """Why a rebuild after applying or discarding profile values changes the index."""

    CHANGES = "changes"
    SETS_REINDEX = "sets_reindex"
    HELD_OUT = "held_out"


def rebuild_reason(keys: Iterable[str], reindex_required: bool) -> RebuildReason | None:
    """Why a rebuild after the profile's values of *keys* take effect changes the index.

    None when it changes nothing. A key whose gating setting is off, such as
    ``table_model`` without layout detection, changes no index. A rebuild also
    retries each held-out file, the only way a raised limit reaches them: a limit
    is not a setting that requires a rebuild.
    """
    if index_has_chunks():
        if reindex_required:
            return RebuildReason.CHANGES
        if (REINDEX_FIELDS - inert_reindex_keys()) & set(keys):
            return RebuildReason.SETS_REINDEX
    if held_out_sources()[1] > 0:
        return RebuildReason.HELD_OUT
    return None


def apply_needs_rebuild(store: ProfileStore, name: str, reindex_required: bool) -> bool:
    """Whether a rebuild after applying profile *name* changes the index."""
    return rebuild_reason(usable(store, name).values, reindex_required) is not None


def apply(store: ProfileStore, name: str) -> ApplyResult:
    """Record *name* as the project's profile and set cfg from it; user and env values stay."""
    profile = usable(store, name)
    planned = _diff(profile)
    result = apply_profile_layer(profile.name, profile.values)
    return _apply_result(planned, result.warnings)


def _apply_result(planned: ProfileDiff, warnings: tuple[str, ...] = ()) -> ApplyResult:
    effects = {row.key: row.effect for row in planned.changes}
    return ApplyResult(
        name=planned.name,
        changes=planned.changes,
        reindex_required=ProfileEffect.REINDEX in effects.values() and index_has_chunks(),
        new_files_only=tuple(k for k, e in effects.items() if e is ProfileEffect.NEW_FILES_ONLY),
        kept=planned.kept,
        warnings=warnings,
    )


def _target_dir(target: ProfileFolder) -> Path:
    """The folder a new profile file goes to; only this project's or the global folder."""
    if target not in _SAVE_FOLDERS:
        raise for_client(ValueError("Profiles are saved to this project or to all projects"))
    folders = dict(profile_folders(cfg.data_root))
    if target not in folders:
        raise for_client(
            ValueError(
                "lilbee is using the global data folder, so there is no project folder; "
                "save the profile for all projects instead"
            )
        )
    return folders[target]


def _location(planned: PlannedWrite) -> ProfileLocation:
    return ProfileLocation(planned.profile.name, planned.folder, planned.path)


def _written(planned: PlannedWrite) -> ProfileLocation:
    planned.write()
    return _location(planned)


def owned(store: ProfileStore, name: str, instead: str = "duplicate it") -> ProfileEntry:
    """The project or global profile *name* picks; raises for one that ships with lilbee."""
    entry = show(store, name)
    if entry.folder is ProfileFolder.BUILTIN:
        raise for_client(
            ValueError(f"{entry.name} ships with lilbee and cannot be changed; {instead} instead")
        )
    return entry


def _owned_file(
    store: ProfileStore, name: str, instead: str = "duplicate it"
) -> tuple[ProfileEntry, ProfileFile]:
    entry = owned(store, name, instead)
    return entry, _valid_file(entry)


def _commented(text: str) -> list[str]:
    return [f"# {line}" for line in text.strip().splitlines()]


def _template_lines(key: str, value: Any, help_text: str) -> list[str]:
    """A template entry: the help text, then *value* set, or the default commented out."""
    if value is not None:
        return [*_commented(help_text), tomli_w.dumps({key: value}).strip()]
    default = builtin_value(key)
    if default is None:
        return [
            *_commented(help_text),
            f"# {key} has no default: leaving it out lets lilbee decide",
        ]
    return [*_commented(help_text), *_commented(tomli_w.dumps({key: default}))]


def _template_text(name: str, values: Mapping[str, Any]) -> str:
    """A profile file that lists every profile setting, set from *values* or commented out."""
    help_texts = {info.key: info.help_text for info in list_settings()}
    blocks = [
        "\n".join(_template_lines(key, values.get(key), help_texts[key])) for key in PROFILE_FIELDS
    ]
    head = tomli_w.dumps({META_TABLE: {"name": name, "format": PROFILE_FORMAT}})
    return "\n\n".join([head.strip(), f"[{VALUES_TABLE}]", *blocks]) + "\n"


def new(
    store: ProfileStore,
    name: str,
    target: ProfileFolder = ProfileFolder.GLOBAL,
    from_name: str | None = None,
) -> ProfileLocation:
    """Write a template for *name* listing every profile setting; *from_name* sets its values."""
    values = usable(store, from_name).values if from_name is not None else {}
    text = _template_text(name, values)
    return _written(plan_write(_target_dir(target), target, text, stem=name))


def _your_profile_keys(layers: SettingLayers) -> tuple[str, ...]:
    """The profile settings config.toml sets, in profile-field order."""
    return tuple(key for key in PROFILE_FIELDS if key in layers.user)


def _changes_in(layers: SettingLayers) -> tuple[ChangeRow, ...]:
    underneath = replace(layers, user={})
    rows = (
        _change_row(key, layers.user[key], resolve(key, underneath))
        for key in _your_profile_keys(layers)
        if key not in layers.env
    )
    return tuple(row for row in rows if not _same_setting(row))


def _same_setting(row: ChangeRow) -> bool:
    """Whether your value and the profile's are one value once the setting's validator runs."""
    try:
        yours = normalized_values({row.key: row.yours})[row.key]
        theirs = normalized_values({row.key: row.profile_value})[row.key]
    except ProfileFileError:
        return bool(row.yours == row.profile_value)
    return bool(yours == theirs)


def _change_row(key: str, yours: Any, fallback: Resolved) -> ChangeRow:
    return ChangeRow(key, yours, fallback.value, fallback.source, effect_of(key))


def _project_values() -> tuple[dict[str, Any], tuple[str, ...]]:
    """The project's profile values with yours laid over them, and which keys are yours."""
    layers = read_layers(cfg.data_root)
    yours = _your_profile_keys(layers)
    return {**layers.profile, **{key: layers.user[key] for key in yours}}, yours


def _switch_to(planned: PlannedWrite, yours: tuple[str, ...]) -> SaveResult:
    """Write *planned*, then make it the project's profile, taking *yours* out of config.toml.

    A failure after the file is written keeps the file and says so.
    """
    written: list[Path] = []
    try:
        result = apply_profile_layer(
            planned.profile.name,
            planned.profile.values,
            absorb=yours,
            write_first=lambda: written.append(planned.write()),
        )
    except (OSError, ValueError) as exc:
        if not written:
            raise
        raise for_client(
            ValueError(
                f"Saved the profile to {planned.path}, but switching this project to it failed: "
                f"{exc}"
            ),
            "Saved the profile, but switching this project to it failed.",
        ) from exc
    return SaveResult(_location(planned), yours, result.warnings)


def _bare(name: str, values: Mapping[str, Any]) -> ProfileFile:
    return ProfileFile(
        name=name,
        description=None,
        authors=(),
        tested_on=None,
        format=PROFILE_FORMAT,
        min_lilbee=None,
        evidence=None,
        values=values,
    )


def save_as(name: str, target: ProfileFolder = ProfileFolder.GLOBAL) -> SaveResult:
    """Save the project's profile values plus yours as *name* and switch the project to it.

    ``absorbed`` names your settings the new profile now holds; they leave config.toml.
    Environment variables are not saved.
    """
    values, yours = _project_values()
    text = profile_text(_bare(name, values))
    return _switch_to(plan_write(_target_dir(target), target, text, stem=name), yours)


def update(store: ProfileStore, name: str | None = None) -> SaveResult:
    """Write the project's profile values plus yours into the active profile's own file.

    A given *name* must pick the active profile.
    """
    table = read_profile_table(cfg.data_root)
    active_name = table.name or DEFAULT_PROFILE_NAME
    if name is not None and profile_key(name) != profile_key(active_name):
        raise for_client(ValueError(f"{name} is not this project's profile; {active_name} is"))
    name = active_name
    entry, profile = _owned_file(store, name, "save your settings as a new profile")
    if dict(profile.values) != dict(table.values):
        raise for_client(
            ValueError(
                f"{entry.name} changed on disk since it was applied; apply it again to use "
                "the file, or save your settings as a new profile"
            )
        )
    values, yours = _project_values()
    text = profile_text(replace(profile, values=values))
    directory = entry.path.parent
    planned = plan_write(directory, entry.folder, text, stem=entry.path.stem, replacing=entry.path)
    return _switch_to(planned, yours)


def default_save_folder() -> ProfileFolder:
    """This project's profile folder, or the global one when lilbee uses the global data folder."""
    folders = dict(profile_folders(cfg.data_root))
    return ProfileFolder.PROJECT if ProfileFolder.PROJECT in folders else ProfileFolder.GLOBAL


def _analyze_file_to_replace(store: ProfileStore, folder: ProfileFolder, name: str) -> Path | None:
    """The analyze-made file named *name* in *folder*; raises when a hand-made one has the name."""
    path = _same_name_in(store, folder, name)
    if path is None:
        return None
    entry = read_entry(path, folder)
    if entry.file is None or entry.file.description != ANALYZE_DESCRIPTION:
        raise for_client(
            ValueError(
                f"A profile named {name} already exists in the {folder.value} folder; "
                "save the recommendation under another name with --save NAME"
            )
        )
    return path


def save_recommended(
    store: ProfileStore,
    name: str,
    values: Mapping[str, Any],
    target: ProfileFolder,
    *,
    switch: bool,
) -> SaveResult:
    """Save analyze's recommended *values* as *name*; *switch* also makes it this project's.

    An earlier analyze file with the name is replaced; a hand-made one is refused.
    """
    directory = _target_dir(target)
    replacing = _analyze_file_to_replace(store, target, name)
    text = profile_text(recommended_file(name, values))
    planned = plan_write(directory, target, text, stem=name, replacing=replacing)
    if switch:
        return _switch_to(planned, ())
    return SaveResult(_written(planned), ())


def recommended_file(name: str, values: Mapping[str, Any]) -> ProfileFile:
    """Analyze's recommended profile *name* of *values*, as it is saved."""
    return replace(_bare(name, values), description=ANALYZE_DESCRIPTION)


def apply_recommended(
    store: ProfileStore, name: str, values: Mapping[str, Any], target: ProfileFolder
) -> ApplyResult:
    """Save analyze's recommended *values* as *name* and switch this project to it."""
    planned = _diff(recommended_file(name, values))
    result = save_recommended(store, name, values, target, switch=True)
    return _apply_result(planned, result.warnings)


def discard() -> DiscardResult:
    """Remove your settings of profile keys from config.toml; environment variables stay."""
    yours = _your_profile_keys(read_layers(cfg.data_root))
    if not yours:
        return DiscardResult((), reindex_required=False)
    result = reset_settings(list(yours), caller=SettingCaller.AGENT)
    return DiscardResult(yours, result.reindex_required, ocr_off_vision_notice())


def duplicate(
    store: ProfileStore, name: str, new_name: str, target: ProfileFolder = ProfileFolder.GLOBAL
) -> ProfileLocation:
    """Copy the profile *name* picks, with its metadata, as *new_name*."""
    text = profile_text(replace(usable(store, name), name=new_name))
    return _written(plan_write(_target_dir(target), target, text, stem=new_name))


def rename(store: ProfileStore, name: str, new_name: str) -> ProfileLocation:
    """Rename a project or global profile in its folder; the project follows when it is active."""
    entry, profile = _owned_file(store, name)
    text = profile_text(replace(profile, name=new_name))
    planned = plan_write(entry.path.parent, entry.folder, text, stem=new_name, replacing=entry.path)
    location = _written(planned)
    table = read_profile_table(cfg.data_root)
    if table.name is not None and profile_key(table.name) == profile_key(entry.name):
        persistent_settings.write_profile_table(cfg.data_root, location.name, table.values)
    return location


def delete(store: ProfileStore, name: str) -> ProfileLocation:
    """Remove a project or global profile file; projects keep their recorded copy of it."""
    entry = owned(store, name)
    entry.path.unlink()
    return ProfileLocation(entry.name, entry.folder, entry.path)


@dataclass(frozen=True)
class ExportedProfile:
    """A profile as the text of a clean file, and the file name it goes under."""

    filename: str
    folder: ProfileFolder
    profile: ProfileFile
    text: str


def export_text(store: ProfileStore, name: str) -> ExportedProfile:
    """The profile *name* picks as the text of a clean file named by its slug.

    A built-in exports as "<name> copy": validate and import refuse the built-in name itself.
    """
    entry = show(store, name)
    profile = _valid_file(entry)
    if entry.folder is ProfileFolder.BUILTIN:
        profile = replace(profile, name=f"{profile.name} copy")
    filename = f"{profile_key(profile.name)}{PROFILE_SUFFIX}"
    return ExportedProfile(filename, entry.folder, profile, profile_text(profile))


def export(
    store: ProfileStore, name: str, dest: Path, *, overwrite: bool = False
) -> ProfileLocation:
    """Write the profile *name* picks as a clean file at *dest*, or in it when it is a folder.

    Refuses when the destination file exists unless *overwrite*. Not a project or global save:
    there is no name-clash check against the profile store, only against the destination itself.
    """
    exported = export_text(store, name)
    path = dest / exported.filename if dest.is_dir() else dest
    if path.exists() and not overwrite:
        raise for_client(ValueError(f"{path} already exists"))
    planned = PlannedWrite(
        path,
        exported.folder,
        parse_text(exported.text, path.stem, exported.folder),
        exported.text,
        None,
    )
    return _written(planned)


def _same_name_in(store: ProfileStore, folder: ProfileFolder, name: str) -> Path | None:
    key = profile_key(name)
    return next(
        (e.path for e in store.scan().entries if e.folder is folder and profile_key(e.name) == key),
        None,
    )


def import_profile(
    store: ProfileStore,
    source: Path,
    target: ProfileFolder = ProfileFolder.GLOBAL,
    *,
    overwrite: bool = False,
) -> ProfileLocation:
    """Validate the file at *source* and copy it into *target*; a taken name needs *overwrite*.

    A file that names no profile takes the slug of its file name as its name.
    """
    return import_text(store, read_profile_text(source), source.name, target, overwrite=overwrite)


def import_text(
    store: ProfileStore,
    text: str,
    filename: str,
    target: ProfileFolder = ProfileFolder.GLOBAL,
    *,
    overwrite: bool = False,
) -> ProfileLocation:
    """Validate *text*, a profile file named *filename*, and copy it into *target*."""
    directory = _target_dir(target)
    stem = profile_key(Path(filename).stem)
    profile = parse_text(text, stem, target)
    replacing = _same_name_in(store, target, profile.name) if overwrite else None
    return _written(plan_write(directory, target, text, stem=stem, replacing=replacing))


def validate(path: Path, folder: ProfileFolder = ProfileFolder.GLOBAL) -> ProfileValidation:
    """Every problem with the file at *path* as a profile in *folder*."""
    return validate_file(path, folder)


def validate_content(
    text: str, filename: str, folder: ProfileFolder = ProfileFolder.GLOBAL
) -> ProfileValidation:
    """Every problem with *text*, a profile file named *filename*, as a profile in *folder*."""
    return validate_text(text, Path(filename), folder)


_STATUS_NOTES = {
    ProfileStatus.CURRENT: None,
    ProfileStatus.CHANGED: "Its file changed since it was applied; apply it again to use the file.",
    ProfileStatus.MISSING: "Its file is gone; the copy saved when you applied it stays in use.",
    ProfileStatus.BROKEN: "Its file is broken; the copy saved when you applied it stays in use.",
}


def status_note(status: ProfileStatus) -> str | None:
    """What an applied profile's file state means for the project; None when it is current."""
    return _STATUS_NOTES[status]


def credit_line(authors: Sequence[ProfileAuthor]) -> str | None:
    """The authors as "by Jane Doe (@janedoe), Sam Roe"; None when the profile names none."""
    if not authors:
        return None
    names = [f"{a.name} (@{a.github})" if a.github else a.name for a in authors]
    return f"by {', '.join(names)}"


def tested_on_line(tested_on: str | None, template: str) -> str | None:
    """*template* filled with *tested_on*; None when there is nothing to show."""
    return template.format(text=tested_on) if tested_on else None


def file_failure_message(exc: OSError) -> str:
    """User-facing text for a profile or config file lilbee could not write or remove."""
    return f"Could not save the change: {exc}"


def client_file_failure_message(exc: OSError) -> str:
    """``file_failure_message`` as a client gets it, naming the file without its folder."""
    name = f" to {Path(exc.filename).name}" if exc.filename else ""
    return f"Could not save the change{name}: {client_text(exc)}"
