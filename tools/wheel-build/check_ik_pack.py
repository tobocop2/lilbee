"""Check the notices and the licence expression of an ik_llama.cpp pack.

Usage: check_ik_pack.py <archive> <backend> <licence-expression> <upstream-commit> <adapter.py> <ik.env>

The pack must hold each notice of the code that the server carries, with its text, one copy of the
Apache-2.0 text, and the licence expression that the build stated. A CUDA pack also holds the
NVIDIA EULA, and a CPU pack also holds the notice of the OpenMP runtime. The expression must be the one that the lilbee adapter pins, and the commit the
one of the pin file. The adapter file is parsed, not imported. Prints one line for each problem to stderr and exits 1.
"""

from __future__ import annotations

import ast
import json
import sys
import tarfile
from pathlib import Path

GRANT = "Permission is hereby granted"
THIRD = "licenses/THIRD-PARTY/ik_llama.cpp/"
NVIDIA_NOTICE = "licenses/NOTICE-NVIDIA-CUDA"
NVIDIA_TEXTS = ["Attachment A", "libcublasLt", "libcudart", "libcublas"]
LIBGOMP_NOTICE = "licenses/NOTICE-libgomp"
LIBGOMP_TEXTS = ["libgomp", "GCC RUNTIME LIBRARY EXCEPTION"]
MIN_EULA_CHARS = 20000
APACHE_PHRASE = "TERMS AND CONDITIONS FOR USE, REPRODUCTION"
NOTICES = {
    "licenses/LICENSE-ik_llama.cpp": [GRANT],
    THIRD + "examples/server/public/index.html.gz.NOTICE": ["@license React", GRANT],
    THIRD + "examples/server/public_llamacpp/index_llamacpp.html.gz.NOTICE": [
        "Mozilla Foundation",
        "Apache License, Version 2.0",
    ],
    THIRD + "vendor/nlohmann/json.hpp.NOTICE": ["Niels Lohmann", GRANT],
    THIRD + "vendor/cpp-httplib/httplib.h.NOTICE": ["Yuji Hirose", GRANT],
    THIRD + "vendor/stb/stb_image_resize2.h.NOTICE": [
        "Sean Barrett",
        "ALTERNATIVE A - MIT License",
        GRANT,
    ],
}


def notice_problems(files: list[tuple[str, bytes]], backend: str) -> list[str]:
    """Each notice of a pack of *backend* that the licence *files* of the pack lack."""
    wanted = dict(NOTICES)
    if backend == "cuda":
        wanted[NVIDIA_NOTICE] = NVIDIA_TEXTS
    else:
        wanted[LIBGOMP_NOTICE] = LIBGOMP_TEXTS
    found = []
    for suffix, phrases in wanted.items():
        hits = [data for name, data in files if name.endswith(suffix)]
        if len(hits) != 1:
            found.append(f"the pack holds {len(hits)} entries that end with {suffix}, not one")
        text = hits[0].decode("utf-8") if len(hits) == 1 else ""
        found += [f"{suffix} lacks the text: {p}" for p in phrases if p not in text]
        if suffix == NVIDIA_NOTICE and len(text) < MIN_EULA_CHARS:
            found.append("NOTICE-NVIDIA-CUDA is shorter than the EULA")
    # Apache-2.0 section 4(a): the pack carries one copy of the licence text.
    apache = [name for name, data in files if APACHE_PHRASE.encode() in data]
    if len(apache) != 1:
        found.append(f"the Apache-2.0 text is in {len(apache)} licence files, not one: {apache}")
    return found


def licence_problems(stated: str, expression: str) -> list[str]:
    """``pack.json`` must state the licence expression of the build."""
    if stated != expression:
        return [f"pack.json states the licence {stated!r}, not {expression!r}"]
    return []


def pin_problems(
    adapter: Path, pin_file: Path, backend: str, expression: str, commit: str
) -> list[str]:
    """The licence expression must be the one of the adapter, the commit the one of the pin file."""
    values = {
        node.targets[0].id: node.value
        for node in ast.parse(adapter.read_text(encoding="utf-8")).body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }
    licences = "_CUDA_LICENCES" if backend == "cuda" else "_CPU_LICENCES"
    names = ("_CPU_LICENCES", "_CUDA_LICENCES")
    missing = [name for name in names if name not in values]
    if missing:
        return [f"the adapter at the lilbee tag has no {name}" for name in missing]
    pinned = {name: ast.literal_eval(values[name]) for name in names}
    found = []
    if pinned[licences] != [expression]:
        found.append(f"the lilbee pin names {pinned[licences]}, the pack states {expression}")
    lines = pin_file.read_text(encoding="utf-8").splitlines()
    if f"IK_LLAMA_COMMIT={commit}" not in lines:
        found.append("the lilbee pin names another ik_llama.cpp commit than this pack builds")
    return found


def main(argv: list[str]) -> None:
    if len(argv) != 7:
        raise SystemExit(__doc__)
    archive, backend, expression, commit, adapter, pin_file = argv[1:]
    with tarfile.open(archive) as tar:
        members = [(m.name, tar.extractfile(m)) for m in tar.getmembers() if m.isfile()]
        contents = [(name, stream.read()) for name, stream in members if stream is not None]
    # Two members can have one name: each one counts, with the bytes that unpacking leaves.
    unpacked = dict(contents)
    files = [(name, unpacked[name]) for name, _ in contents if name.startswith("licenses/")]
    stated = json.loads(dict(contents)["pack.json"])["license"]
    found = [
        *notice_problems(files, backend),
        *licence_problems(stated, expression),
        *pin_problems(Path(adapter), Path(pin_file), backend, expression, commit),
    ]
    if found:
        raise SystemExit("\n".join(found))
    print("notices, Apache-2.0 text and licence expression: ok")


if __name__ == "__main__":
    main(sys.argv)
