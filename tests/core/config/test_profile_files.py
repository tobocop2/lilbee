"""Profile files: the format, validation, the built-ins, and discovery across folders."""

import re
import tomllib
from pathlib import Path

import pytest
from tests.conftest import REAL_PACKAGE_PROFILES_DIR

from lilbee.core import profile_files
from lilbee.core.client_text import full_text
from lilbee.core.config import cfg
from lilbee.core.config import model as config_model
from lilbee.core.config.enums import ProfileScope
from lilbee.core.config.resolve import PROFILE_FIELDS
from lilbee.core.profile_files import (
    BUILTIN_DIRNAME,
    DEFAULT_PROFILE_NAME,
    PROFILES_DIRNAME,
    ProfileAuthor,
    ProfileFolder,
    ProfileStore,
    profile_folders,
    profile_key,
    read_entry,
    scan,
    validate_file,
)
from lilbee.core.system import default_data_dir

_LANGUAGE_KEYS = {"ocr_language", "fts_language"}


def _write(folder: Path, stem: str, text: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _entry(tmp_path: Path, text: str, folder: ProfileFolder = ProfileFolder.GLOBAL):
    return read_entry(_write(tmp_path / "p", "court-filings", text), folder)


def test_values_only_file_is_valid_and_named_by_stem(tmp_path):
    entry = _entry(tmp_path, "[values]\ntable_extraction = true\nchunk_size = 768\n")
    assert entry.error is None
    assert entry.name == "court-filings"
    assert entry.file is not None
    assert dict(entry.file.values) == {"table_extraction": True, "chunk_size": 768}
    assert entry.file.authors == ()
    assert entry.file.format == 1


def test_full_metadata_parses_authors_and_tested_on(tmp_path):
    entry = _entry(
        tmp_path,
        '[profile]\nname = "Court filings"\ndescription = "Scanned court PDFs."\n'
        'authors = [{ name = "Jane Doe", github = "janedoe" }, { name = "Sam" }]\n'
        'tested_on = "4,000 county filings"\nformat = 1\nmin_lilbee = "0.1.0"\n'
        'evidence = "https://example.org/run"\n[values]\nchunk_size = 768\n',
    )
    assert entry.error is None
    assert entry.file is not None
    assert entry.name == entry.file.name == "Court filings"
    assert entry.file.authors == (ProfileAuthor("Jane Doe", "janedoe"), ProfileAuthor("Sam", None))
    assert entry.file.tested_on == "4,000 county filings"
    assert entry.file.description == "Scanned court PDFs."
    assert (entry.file.min_lilbee, entry.file.evidence) == ("0.1.0", "https://example.org/run")


def test_unknown_key_names_min_lilbee_when_newer(tmp_path):
    entry = _entry(tmp_path, '[profile]\nmin_lilbee = "999.0"\n[values]\nbrand_new_knob = 3\n')
    assert entry.file is None
    assert entry.error == "Needs lilbee 999.0 or newer"


def test_bad_value_under_newer_min_lilbee_names_the_version(tmp_path):
    entry = _entry(tmp_path, '[profile]\nmin_lilbee = "999.0"\n[values]\nocr_strategy = "next"\n')
    assert entry.error == "Needs lilbee 999.0 or newer"


def test_unknown_key_without_min_lilbee_is_unknown_setting(tmp_path):
    entry = _entry(tmp_path, '[profile]\nmin_lilbee = "0.1"\n[values]\nbrand_new_knob = 3\n')
    assert entry.error == "Unknown setting: brand_new_knob"
    assert _entry(tmp_path, "[values]\nbrand_new_knob = 3\n").error == (
        "Unknown setting: brand_new_knob"
    )


def test_a_removed_token_sizing_key_is_ignored_with_the_config_toml_warning(tmp_path, caplog):
    with caplog.at_level("WARNING", logger="lilbee.core.config.load_warnings"):
        entry = _entry(tmp_path, "[values]\ntoken_sizing = true\nchunk_size = 768\n")
    assert entry.error is None
    assert entry.file is not None
    assert dict(entry.file.values) == {"chunk_size": 768}
    assert [r.getMessage() for r in caplog.records] == [
        "court-filings.toml: token_sizing is not a setting and is ignored; "
        "chunk_size always counts the embedding model's tokens"
    ]


def test_a_removed_token_sizing_key_leaves_validation_clean(tmp_path):
    path = _write(tmp_path / "p", "court-filings", "[values]\ntoken_sizing = true\n")
    assert validate_file(path, ProfileFolder.GLOBAL).problems == ()


def test_a_key_after_a_removed_token_sizing_key_is_still_checked(tmp_path):
    entry = _entry(tmp_path, "[values]\ntoken_sizing = true\nchunk_size = 10\n")
    assert entry.error == "Bad value for chunk_size: Input should be greater than or equal to 64"


@pytest.mark.parametrize(
    "key", ["chat_model", "num_ctx", "hf_token", "ocr_timeout", "table_model", "wiki", "theme"]
)
def test_disallowed_key_is_broken_with_reason(tmp_path, key):
    entry = _entry(tmp_path, f'[values]\n{key} = "x"\n')
    assert entry.file is None
    assert entry.error == f"Profiles cannot set {key}"


def test_bad_value_carries_validator_message(tmp_path):
    entry = _entry(tmp_path, "[values]\nchunk_size = 10\n")
    assert entry.error == "Bad value for chunk_size: Input should be greater than or equal to 64"
    bad_enum = _entry(tmp_path, '[values]\nocr_strategy = "sometimes"\n')
    assert bad_enum.error is not None
    assert bad_enum.error.startswith("Bad value for ocr_strategy: Input should be 'auto'")


def test_overlap_not_below_size_in_file_is_broken(tmp_path):
    entry = _entry(tmp_path, "[values]\nchunk_size = 256\nchunk_overlap = 256\n")
    assert entry.error == "chunk_overlap (256) must be < chunk_size (256)"
    assert _entry(tmp_path, "[values]\nchunk_size = 256\nchunk_overlap = 255\n").error is None


def test_builtin_retrieval_value_without_evidence_is_broken(tmp_path):
    folder = ProfileFolder.BUILTIN
    entry = _entry(tmp_path, "[values]\ntop_k = 20\n", folder)
    assert entry.error == "Sets retrieval setting top_k without evidence"
    same_as_builtin = _entry(tmp_path, "[values]\ntop_k = 12\nchunk_size = 768\n", folder)
    assert same_as_builtin.error is None
    with_evidence = _entry(tmp_path, '[profile]\nevidence = "bb-x"\n[values]\ntop_k = 20\n', folder)
    assert with_evidence.error is None


@pytest.mark.parametrize("folder", [ProfileFolder.PROJECT, ProfileFolder.GLOBAL])
def test_user_retrieval_value_without_evidence_is_valid(tmp_path, folder):
    entry = _entry(tmp_path, "[values]\ntop_k = 20\n", folder)
    assert entry.error is None
    assert entry.file is not None
    assert entry.file.values["top_k"] == 20


def test_validate_file_reports_an_unreadable_file(tmp_path):
    folder = tmp_path / "dir.toml"
    folder.mkdir()
    result = validate_file(folder, ProfileFolder.GLOBAL)
    assert result.name == "dir"
    assert len(result.problems) == 1
    assert result.problems[0].startswith("Cannot read the file")


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ('[profile]\nname = "a/b"\n[values]\n', "Bad name 'a/b'"),
        ('[profile]\nname = ""\n[values]\n', "Bad name ''"),
        ('[profile]\nname = " - _ "\n[values]\n', "Bad name ' - _ '"),
        (f'[profile]\nname = "{"x" * 41}"\n[values]\n', "Bad name"),
        ("[profile]\nformat = 2\n[values]\n", "Unknown profile format 2"),
        ("[profile]\nformat = true\n[values]\n", "Unknown profile format True"),
        ("[profile]\nlicense = 1\n[values]\n", "Unknown profile field: license"),
        ('[profile]\nmin_lilbee = "soon"\n[values]\n', "min_lilbee is not a version: 'soon'"),
        ("[profile]\ndescription = 3\n[values]\n", "description must be text"),
        ("[profile]\nauthors = 3\n[values]\n", "authors must be a list"),
        ('[profile]\nauthors = [{ github = "x" }]\n[values]\n', "Each author needs a name"),
        ('[profile]\nauthors = [{ name = "x", email = "y" }]\n[values]\n', "Unknown author field"),
        ('[profile]\nauthors = [{ name = "x", github = 1 }]\n[values]\n', "github must be text"),
        ('profile = "x"\n[values]\n', "[profile] must be a table"),
        ("[extras]\n[values]\n", "Unknown table: extras"),
        ('[profile]\nname = "x"\n', "Missing [values] table"),
        ("[values\n", "Not valid TOML"),
    ],
)
def test_bad_name_and_unknown_format_are_broken(tmp_path, text, error):
    entry = _entry(tmp_path, text)
    assert entry.file is None
    assert entry.error is not None
    assert entry.error.startswith(error)


def test_broken_file_keeps_its_own_name(tmp_path):
    entry = _entry(tmp_path, '[profile]\nname = "Court filings"\n[values]\nchat_model = "x"\n')
    assert (entry.name, entry.error) == ("Court filings", "Profiles cannot set chat_model")


def test_unreadable_file_is_broken(tmp_path):
    folder = tmp_path / "p" / "dir.toml"
    folder.mkdir(parents=True)
    entry = read_entry(folder, ProfileFolder.GLOBAL)
    assert entry.error is not None
    assert entry.error.startswith("Cannot read the file")


def test_non_utf8_file_is_broken_and_costs_only_itself():
    folder = cfg.data_root / PROFILES_DIRNAME
    _write(folder, "good", "[values]\nchunk_size = 900\n")
    raw = b"# caf\xe9\n[values]\nchunk_size = 800\n"
    with pytest.raises(UnicodeDecodeError):
        raw.decode("utf-8")
    (folder / "latin.toml").write_bytes(raw)
    catalog = ProfileStore().scan()
    latin = catalog.find("latin")
    assert latin is not None and latin.file is None
    assert latin.error == "Not UTF-8 text"
    good = catalog.find("good")
    assert good is not None and good.file is not None


def test_deeply_nested_file_is_broken_and_costs_only_itself():
    folder = cfg.data_root / PROFILES_DIRNAME
    _write(folder, "good", "[values]\nchunk_size = 900\n")
    nested = "x = " + "[" * 1000 + "]" * 1000 + "\n"
    with pytest.raises(RecursionError):
        tomllib.loads(nested)
    _write(folder, "deep", nested)
    catalog = ProfileStore().scan()
    deep = catalog.find("deep")
    assert deep is not None and deep.file is None
    assert deep.error is not None and full_text(deep.error).startswith("Not valid TOML: ")
    good = catalog.find("good")
    assert good is not None and good.file is not None


def test_value_whose_validator_raises_a_type_error_is_broken(tmp_path):
    entry = _entry(tmp_path, "[values]\nocr_language = 5\n")
    assert entry.file is None
    assert entry.error is not None
    assert entry.error.startswith("Bad value for ocr_language: ")


def test_validator_error_other_than_a_type_error_propagates(tmp_path):
    with pytest.MonkeyPatch.context() as patch, pytest.raises(AttributeError, match="fullmatch"):
        patch.setattr(config_model, "_TESSERACT_LANGUAGE_CODE", None)
        _entry(tmp_path, '[values]\nocr_language = "eng"\n')


_TOML_VALUES = (
    "5",
    "-3",
    "0.5",
    "true",
    '"banana"',
    '""',
    "[]",
    '[1, "a"]',
    "{ a = 1 }",
    "1979-05-27T07:32:00Z",
    "1979-05-27",
    "07:32:00",
)


def test_every_profile_field_with_every_toml_type_is_listed_never_raised():
    folder = cfg.data_root / PROFILES_DIRNAME
    cases = [(key, value) for key in sorted(PROFILE_FIELDS) for value in _TOML_VALUES]
    for index, (key, value) in enumerate(cases):
        _write(folder, f"case-{index:04d}", f"[values]\n{key} = {value}\n")
    _write(folder, "keeper", "[values]\nchunk_size = 900\n")
    project = [e for e in ProfileStore().scan().entries if e.folder is ProfileFolder.PROJECT]
    assert len(cases) > 300
    assert len(project) == len(cases) + 1
    broken = [e for e in project if e.file is None]
    assert all(e.error for e in broken)
    assert all(e.error is None for e in project if e.file is not None)
    assert 0 < len(broken) < len(project)
    keeper = next(e for e in project if e.name == "keeper")
    assert keeper.file is not None


@pytest.mark.parametrize(
    ("running", "min_lilbee", "error"),
    [
        ("0.6.90b447", "0.6.90", "Needs lilbee 0.6.90 or newer"),
        ("0.6.90b447", "0.6.90b1", "Unknown setting: future_key"),
        ("0.6.9", "0.6.10", "Needs lilbee 0.6.10 or newer"),
        ("0.6.10", "0.6.9", "Unknown setting: future_key"),
    ],
)
def test_min_lilbee_compares_as_pep440_versions(tmp_path, monkeypatch, running, min_lilbee, error):
    monkeypatch.setattr(profile_files, "installed_version", lambda _dist: running)
    text = f'[profile]\nmin_lilbee = "{min_lilbee}"\n[values]\nfuture_key = 1\n'
    assert _entry(tmp_path, text).error == error


def _folders(tmp_path: Path) -> list[tuple[ProfileFolder, Path]]:
    return [
        (ProfileFolder.PROJECT, tmp_path / "project"),
        (ProfileFolder.GLOBAL, tmp_path / "global"),
        (ProfileFolder.BUILTIN, profile_files.PACKAGE_PROFILES_DIR / BUILTIN_DIRNAME),
    ]


def test_project_beats_global_beats_builtin_and_losers_are_shadowed(tmp_path):
    body = '[profile]\nname = "Court filings"\n[values]\nchunk_size = {}\n'
    _write(tmp_path / "project", "court", body.format(900))
    _write(tmp_path / "global", "court", body.format(800))
    _write(tmp_path / "global", "only-global", "[values]\nchunk_size = 600\n")
    catalog = scan(_folders(tmp_path))
    court = [e for e in catalog.entries if e.name == "Court filings"]
    assert [(e.folder, e.shadowed_by) for e in court] == [
        (ProfileFolder.PROJECT, None),
        (ProfileFolder.GLOBAL, ProfileFolder.PROJECT),
    ]
    winner = catalog.find("court filings")
    assert winner is not None and winner.file is not None
    assert winner.file.values["chunk_size"] == 900
    only_global = catalog.find("only-global")
    assert only_global is not None and only_global.folder is ProfileFolder.GLOBAL
    builtin = catalog.find("scanned archive")
    assert builtin is not None and builtin.folder is ProfileFolder.BUILTIN


def test_broken_higher_file_still_takes_the_name(tmp_path):
    _write(tmp_path / "project", "court", '[profile]\nname = "Court"\n[values]\nchat_model = "x"\n')
    _write(tmp_path / "global", "court", '[profile]\nname = "Court"\n[values]\nchunk_size = 800\n')
    winner = scan(_folders(tmp_path)).find("Court")
    assert winner is not None
    assert (winner.folder, winner.error) == (
        ProfileFolder.PROJECT,
        "Profiles cannot set chat_model",
    )


@pytest.mark.parametrize("folder", [ProfileFolder.PROJECT, ProfileFolder.GLOBAL])
def test_builtin_name_in_any_other_folder_is_broken_reserved(tmp_path, folder):
    body = '[profile]\nname = "default"\n[values]\nchunk_size = 900\n'
    _write(tmp_path / folder.value, "mine", body)
    catalog = scan(_folders(tmp_path))
    reserved = [e for e in catalog.entries if e.folder is folder]
    assert len(reserved) == 1
    assert reserved[0].file is None
    assert reserved[0].error == "Reserved name: default is a built-in profile"
    assert reserved[0].shadowed_by is ProfileFolder.BUILTIN
    picked = catalog.find("Default")
    assert picked is not None and picked.folder is ProfileFolder.BUILTIN


def test_case_duplicates_in_one_folder_are_both_broken(tmp_path):
    _write(tmp_path / "global", "a", '[profile]\nname = "Court Filings"\n[values]\n')
    _write(tmp_path / "global", "b", '[profile]\nname = "court_filings"\n[values]\n')
    _write(tmp_path / "global", "c", '[profile]\nname = "Other"\n[values]\n')
    entries = [e for e in scan(_folders(tmp_path)).entries if e.folder is ProfileFolder.GLOBAL]
    assert [(e.name, e.error) for e in entries] == [
        ("Court Filings", "Duplicate name in the global folder"),
        ("court_filings", "Duplicate name in the global folder"),
        ("Other", None),
    ]


def test_lookup_ignores_case_hyphens_and_underscores(tmp_path):
    _write(tmp_path / "global", "x", '[profile]\nname = "Court filings"\n[values]\n')
    catalog = scan(_folders(tmp_path))
    for spelling in ("court-filings", "COURT_FILINGS", "  court   filings ", "Court-_filings"):
        entry = catalog.find(spelling)
        assert entry is not None, spelling
        assert entry.name == "Court filings"
    assert catalog.find("court filing") is None


@pytest.mark.parametrize(
    ("names", "key"),
    [
        (("Court (A)", "Court A", "court-a", "COURT_(A)"), "court-a"),
        (("a_b", "a b", "A-B", " a - _ b "), "a-b"),
        (
            ("Scanned  Archive (city-records)", "Scanned archive city records"),
            "scanned-archive-city-records",
        ),
    ],
)
def test_key_is_the_file_slug_and_spellings_of_one_name_share_it(names, key):
    assert {profile_key(name) for name in names} == {key}
    assert profile_key(key) == key
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", key)


def test_names_sharing_a_slug_are_duplicates_in_a_folder_and_shadowed_across(tmp_path):
    _write(tmp_path / "project", "one", '[profile]\nname = "Court (A)"\n[values]\n')
    _write(tmp_path / "global", "two", '[profile]\nname = "Court A"\n[values]\n')
    _write(tmp_path / "global", "three", '[profile]\nname = "court_a"\n[values]\n')
    catalog = scan(_folders(tmp_path))
    # The catalog lists the built-ins first now, so pick out the three files this test wrote.
    court = [
        (e.name, e.folder, e.error, e.shadowed_by)
        for e in catalog.entries
        if e.folder is not ProfileFolder.BUILTIN
    ]
    duplicate = "Duplicate name in the global folder"
    assert court == [
        ("Court (A)", ProfileFolder.PROJECT, None, None),
        ("court_a", ProfileFolder.GLOBAL, duplicate, ProfileFolder.PROJECT),
        ("Court A", ProfileFolder.GLOBAL, duplicate, ProfileFolder.PROJECT),
    ]
    picked = catalog.find("court-a")
    assert picked is not None and picked.name == "Court (A)"


def test_rescan_sees_file_added_after_first_scan(tmp_path):
    store = ProfileStore()
    assert store.scan().find("late") is None
    _write(cfg.data_root / PROFILES_DIRNAME, "late", "[values]\nchunk_size = 900\n")
    entry = store.scan().find("late")
    assert entry is not None
    assert entry.folder is ProfileFolder.PROJECT


def test_global_root_has_no_project_folder(tmp_path):
    project = profile_folders(tmp_path / "proj" / ".lilbee")
    assert [f for f, _ in project] == list(ProfileFolder)
    assert project[0][1] == tmp_path / "proj" / ".lilbee" / PROFILES_DIRNAME
    assert project[1][1] == default_data_dir() / PROFILES_DIRNAME
    on_global = profile_folders(default_data_dir())
    assert [f for f, _ in on_global] == [ProfileFolder.GLOBAL, ProfileFolder.BUILTIN]


def test_missing_folders_are_empty(tmp_path):
    folders = [(ProfileFolder.PROJECT, tmp_path / "none"), (ProfileFolder.GLOBAL, tmp_path / "x")]
    assert scan(folders).entries == ()


def test_every_builtin_file_validates_and_holds_no_language_or_retrieval_key():
    catalog = scan([(ProfileFolder.BUILTIN, profile_files.PACKAGE_PROFILES_DIR / BUILTIN_DIRNAME)])
    names = {e.name: e for e in catalog.entries}
    assert set(names) == {
        "Default",
        "Scanned archive",
        "Research papers",
        "Code repository",
        "Notes and markdown",
    }
    for entry in catalog.entries:
        assert entry.error is None, (entry.name, entry.error)
        assert entry.file is not None
        assert entry.file.description
        assert not set(entry.file.values) & _LANGUAGE_KEYS
        assert all(PROFILE_FIELDS[k] is ProfileScope.INGEST for k in entry.file.values)
        assert entry.file.evidence is None
    default = names[DEFAULT_PROFILE_NAME].file
    assert default is not None and dict(default.values) == {}


def test_frozen_binary_ships_the_package_profiles_folder():
    repo = Path(__file__).resolve().parents[3]
    build = (repo / "tools" / "wheel-build" / "build_lilbee_binary.sh").read_text(encoding="utf-8")
    package = REAL_PACKAGE_PROFILES_DIR.relative_to(repo / "src").parts[0]
    assert re.search(rf"^\s*--include-package-data={package}\s*\\?$", build, re.MULTILINE)


@pytest.mark.parametrize("text", ["[values\n", "x = " + "[" * 1000 + "]" * 1000 + "\n"])
def test_text_that_is_not_toml_is_refused_before_any_write(tmp_path, text):
    with pytest.raises(profile_files.ProfileFileError, match=r"^Not valid TOML: "):
        profile_files.plan_write(tmp_path, ProfileFolder.GLOBAL, text, stem="x")
    assert list(tmp_path.iterdir()) == []


RESERVED_SPELLINGS = ["active", "Active", "(new)", "_import_", "Validate", "discard"]
DEVICE_SPELLINGS = ["CON", "prn", "Aux", "nul", "com1", "COM9", "Lpt1", "lpt9", "com0"]


@pytest.mark.parametrize("name", RESERVED_SPELLINGS + DEVICE_SPELLINGS)
def test_a_reserved_name_is_broken_on_disk_and_refused_on_write(tmp_path, name):
    reason = f"Reserved name: {name} cannot name a profile"
    named = _entry(tmp_path, f'[profile]\nname = "{name}"\n[values]\n')
    assert (named.file, named.error) == (None, reason)
    target = tmp_path / "w"
    with pytest.raises(profile_files.ProfileFileError, match=re.escape(reason)):
        profile_files.plan_write(target, ProfileFolder.GLOBAL, "[values]\n", stem=name)
    checked = profile_files.validate_text("[values]\n", Path(f"{name}.toml"), ProfileFolder.GLOBAL)
    assert checked.problems == (reason,)
    assert not target.exists()


@pytest.mark.parametrize("name", ["Active scans", "newer", "console", "com10", "lpt", "con-1"])
def test_a_name_that_only_contains_a_reserved_word_is_valid(tmp_path, name):
    entry = _entry(tmp_path, f'[profile]\nname = "{name}"\n[values]\n')
    assert (entry.name, entry.error) == (name, None)


def test_reserved_profile_files_are_listed_as_broken(tmp_path):
    folder = cfg.data_root / PROFILES_DIRNAME
    _write(folder, "active", "[values]\nchunk_size = 900\n")
    _write(folder, "court-filings", '[profile]\nname = "CON"\n[values]\n')
    catalog = ProfileStore().scan()
    for name in ("active", "CON"):
        listed = catalog.find(name)
        assert listed is not None and listed.folder is ProfileFolder.PROJECT
        assert listed.error == f"Reserved name: {name} cannot name a profile"


def _padded(size: int) -> str:
    head = "[values]\n#"
    return head + "x" * (size - len(head) - 1) + "\n"


def test_text_at_the_size_cap_is_written_and_one_byte_over_is_refused(tmp_path):
    at_cap = _padded(profile_files.MAX_PROFILE_BYTES)
    assert len(at_cap.encode("utf-8")) == profile_files.MAX_PROFILE_BYTES
    planned = profile_files.plan_write(tmp_path, ProfileFolder.GLOBAL, at_cap, stem="fits")
    assert planned.path == tmp_path / "fits.toml"
    over = _padded(profile_files.MAX_PROFILE_BYTES + 1)
    reason = "The file is over 256 KB, too large for a profile file"
    with pytest.raises(profile_files.ProfileFileError, match=reason):
        profile_files.plan_write(tmp_path, ProfileFolder.GLOBAL, over, stem="big")
    checked = profile_files.validate_text(over, Path("big.toml"), ProfileFolder.GLOBAL)
    assert (checked.path, checked.problems) == (Path("big.toml"), (reason,))
    assert list(tmp_path.iterdir()) == []


def test_the_size_cap_counts_utf8_bytes_not_characters(tmp_path):
    wide = "[values]\n#" + "é" * (profile_files.MAX_PROFILE_BYTES // 2) + "\n"
    assert len(wide) < profile_files.MAX_PROFILE_BYTES < len(wide.encode("utf-8"))
    with pytest.raises(profile_files.ProfileFileError, match="too large for a profile file"):
        profile_files.plan_write(tmp_path, ProfileFolder.GLOBAL, wide, stem="wide")


def test_a_file_over_the_cap_is_too_large_even_when_the_cut_splits_a_character(tmp_path):
    raw = _padded(profile_files.MAX_PROFILE_BYTES).encode() + "é".encode()
    with pytest.raises(UnicodeDecodeError):
        raw[: profile_files.MAX_PROFILE_BYTES + 1].decode("utf-8")
    path = tmp_path / "p" / "big.toml"
    path.parent.mkdir()
    path.write_bytes(raw)
    entry = read_entry(path, ProfileFolder.GLOBAL)
    assert entry.error == "The file is over 256 KB, too large for a profile file"


@pytest.mark.parametrize(
    ("name", "folder", "problem"),
    [
        ("", ProfileFolder.GLOBAL, profile_files.NameProblem.EMPTY),
        ("   ", ProfileFolder.GLOBAL, profile_files.NameProblem.EMPTY),
        ("court/filings", ProfileFolder.GLOBAL, profile_files.NameProblem.INVALID),
        ("x" * 41, ProfileFolder.GLOBAL, profile_files.NameProblem.INVALID),
        ("()", ProfileFolder.GLOBAL, profile_files.NameProblem.INVALID),
        ("Research papers", ProfileFolder.GLOBAL, profile_files.NameProblem.RESERVED),
        ("research_PAPERS", ProfileFolder.PROJECT, profile_files.NameProblem.RESERVED),
        ("active", ProfileFolder.GLOBAL, profile_files.NameProblem.RESERVED_WORD),
        ("CON", ProfileFolder.PROJECT, profile_files.NameProblem.RESERVED_WORD),
        ("court filings", ProfileFolder.GLOBAL, profile_files.NameProblem.TAKEN),
        ("Oddly Named", ProfileFolder.GLOBAL, profile_files.NameProblem.TAKEN),
        ("court filings", ProfileFolder.PROJECT, None),
        ("Tax returns", ProfileFolder.GLOBAL, None),
    ],
)
def test_name_problem_agrees_with_plan_write(tmp_path, name, folder, problem):
    _write(tmp_path / "global", "court", '[profile]\nname = "Court filings"\n[values]\n')
    _write(tmp_path / "global", "oddly-named", '[profile]\nname = "Else"\n[values]\n')
    catalog = scan(_folders(tmp_path))
    assert profile_files.name_problem(name, folder, catalog) is problem
    directory = dict(_folders(tmp_path))[folder]
    text = f"[profile]\nname = {name!r}\n[values]\n".replace("'", '"')
    if problem is None:
        profile_files.plan_write(directory, folder, text, stem="x")
    else:
        with pytest.raises(profile_files.ProfileFileError, match=r"\S"):
            profile_files.plan_write(directory, folder, text, stem="x")


def test_usable_names_leave_out_broken_and_shadowed_profiles(tmp_path):
    _write(tmp_path / "project", "court", '[profile]\nname = "Court"\n[values]\n')
    _write(tmp_path / "global", "court", '[profile]\nname = "Court"\n[values]\n')
    _write(tmp_path / "global", "busted", "not toml [")
    names = scan(_folders(tmp_path)).usable_names()
    assert names.count("Court") == 1
    assert "busted" not in names
    assert "Research papers" in names


def test_the_bad_name_message_says_ascii_because_an_accented_letter_is_refused():
    result = profile_files.validate_text(
        '[profile]\nname = "Café"\n[values]\n', Path("cafe.toml"), ProfileFolder.GLOBAL
    )
    assert "ASCII letters" in result.problems[0]


def test_validating_a_profile_copies_the_config_once_for_all_its_values(monkeypatch):
    # The first call reads and validates the built-in files, which copy the config too.
    profile_files.builtin_keys()
    calls = []
    real_copy = config_model.Config.model_copy

    def counting_copy(self, *args, **kwargs):
        calls.append(1)
        return real_copy(self, *args, **kwargs)

    monkeypatch.setattr(config_model.Config, "model_copy", counting_copy)
    text = "[values]\nchunk_size = 900\nchunk_overlap = 50\ntop_k = 4\n"
    result = profile_files.validate_text(text, Path("many.toml"), ProfileFolder.GLOBAL)
    assert result.problems == ()
    assert len(calls) == 1


def test_builtin_keys_reads_the_built_in_files_once_per_folder(monkeypatch):
    reads = []
    real_read = profile_files._read_folder

    def counting_read(folder, path):
        reads.append(path)
        return real_read(folder, path)

    monkeypatch.setattr(profile_files, "_read_folder", counting_read)
    profile_files._keys_in.cache_clear()
    first = profile_files.builtin_keys()
    assert profile_files.builtin_keys() == first
    assert len(reads) == 1
    assert profile_key(DEFAULT_PROFILE_NAME) in first


@pytest.mark.parametrize(
    ("stem", "text", "name"),
    [
        ("court", '[profile]\nname = "Court"\n[values]\n', "Court"),
        ("other", '[profile]\nname = "Court Filings"\n[values]\n', "court filings"),
        ("court", '[profile]\nname = "Else"\n[values]\n', "COURT"),
        ("court", "not toml [", "Court"),
        ("other", '[profile]\nname = "Court filings"\n[values]\ntop_k = "x"\n', "court-filings"),
    ],
    ids=["same-name", "folded-name", "folded-stem", "broken-file", "bad-value"],
)
def test_plan_write_refuses_a_name_or_stem_held_without_parsing_the_values(
    tmp_path, monkeypatch, stem, text, name
):
    _write(tmp_path, stem, text)
    real_read_entry = profile_files.read_entry

    def parsed(path, folder):
        # Only the folder under test: the first built-in-keys lookup in a process reads
        # and validates the built-in files, which is not the clash check.
        if path.parent == tmp_path:
            raise AssertionError("the clash check validated a file")
        return real_read_entry(path, folder)

    monkeypatch.setattr(profile_files, "read_entry", parsed)
    new = f'[profile]\nname = "{name}"\n[values]\n'
    with pytest.raises(profile_files.ProfileNameClashError):
        profile_files.plan_write(tmp_path, ProfileFolder.GLOBAL, new, stem="x")


def test_plan_write_lets_a_file_be_replaced_by_its_own_name(tmp_path):
    path = _write(tmp_path, "court", '[profile]\nname = "Court"\n[values]\n')
    planned = profile_files.plan_write(
        tmp_path,
        ProfileFolder.GLOBAL,
        '[profile]\nname = "Court"\n[values]\n',
        stem="x",
        replacing=path,
    )
    assert planned.path == path
