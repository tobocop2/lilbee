"""Check that a text-embeddings-router wheel carries its binary and every licence file it needs.

Usage: check_tei_wheel.py <wheel> <backend> <licence-expression-file> [<cuda-version>]

The wheel must hold an executable router, LICENSE-tei, a non-empty THIRD-PARTY/tei folder and the
licence expression that the build wrote. A CUDA backend also needs a non-empty NOTICE-NVIDIA-CUDA
and the NVIDIA licence term, and the cutlass licence under THIRD-PARTY/tei-notices; no other backend
may carry the NVIDIA notice. A Linux wheel also holds LICENSE-openssl.
An expression with MPL-2.0 needs a non-empty SOURCE-MPL-2.0. A router that holds ONNX Runtime is refused.
A CUDA backend also needs the pinned CUDA version. The check reads the PTX ISA version of each PTX module in
the router, and refuses an ISA newer than that toolkit writes: a driver loads PTX only if it knows the ISA. It
decompresses each compressed (zstd or LZ4) PTX entry of a fatbin first, with the zstandard and lz4 packages of
tei-check-tools.constraints; a compressed entry with no decoder installed is a problem. A fatbin magic with
a version other than 1, or with sizes that do not fit the router, is chance data and is skipped. The nvcc and ptxas
strings inside cubins are not PTX and are not read.
Prints one line for each problem and exits 1, or prints OK.
"""

from __future__ import annotations

import email
import re
import struct
import stat
import sys
import zipfile
from pathlib import Path

NVIDIA_TERM = "LicenseRef-NVIDIA-CUDA-EULA"
NVIDIA_NOTICE = "NOTICE-NVIDIA-CUDA"
ROUTER = "lilbee_engine_tei/bin/text-embeddings-router"
ORT_MARK = b"onnxruntime"
PTX_MODULE = re.compile(rb"\.version (\d+)\.(\d+)\r?\n\.target sm_\d+")
TOOLKIT_PTX_ISA = {"12.8": (8, 7), "12.9": (8, 8)}
"""The newest PTX ISA that nvcc of a CUDA release writes (NVIDIA PTX ISA release table)."""
FATBIN_MAGIC = b"\x50\xed\x55\xba"
FATBIN_HEADER = struct.Struct("<4sHHQ")
"""A fatbin container: magic, version, header size, and the size of the entries after the header."""
FATBIN_VERSION = 1
FATBIN_ENTRY = struct.Struct("<HHIIIIIIIIIQQQ")
"""A fatbin entry header of 64 bytes: kind, header and padded sizes, payload size, flags, plain size."""
FATBIN_KIND_PTX = 1
FATBIN_CUT = "a fatbin of the router has a header that cannot be read"
FATBIN_COMPRESSED = 0x3000
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"


def _decompress(payload: bytes, size: int) -> bytes:
    """The *size* bytes that a zstd or LZ4 block *payload* holds."""
    if payload.startswith(ZSTD_MAGIC):
        import zstandard

        return zstandard.ZstdDecompressor().decompress(payload, max_output_size=size)
    import lz4.block

    return lz4.block.decompress(payload, uncompressed_size=size)


def _is_fatbin(router: bytes, at: int) -> bool:
    """Whether the magic at *at* can start a container: the version field, if it is there, is 1."""
    version = router[at + 4 : at + 6]
    return len(version) < 2 or int.from_bytes(version, "little") == FATBIN_VERSION


def fatbin_ptx(router: bytes) -> tuple[bytes, list[str]]:
    """The PTX text that the compressed fatbin entries of *router* hold, and each entry that cannot be read."""
    texts: list[bytes] = []
    found: list[str] = []
    at = router.find(FATBIN_MAGIC)
    while at != -1:
        if not _is_fatbin(router, at):
            at = router.find(FATBIN_MAGIC, at + 1)
            continue
        if at + FATBIN_HEADER.size > len(router):
            found.append(FATBIN_CUT)
            break
        _, _, header_size, files_size = FATBIN_HEADER.unpack_from(router, at)
        cursor, end = at + header_size, at + header_size + files_size
        if header_size < FATBIN_HEADER.size or end > len(router):
            at = router.find(FATBIN_MAGIC, at + 1)
            continue
        while cursor + FATBIN_ENTRY.size <= end:
            kind, _, entry_header, padded, _, size, _, _, _, _, _, flags, _, uncompressed = (
                FATBIN_ENTRY.unpack_from(router, cursor)
            )
            if entry_header < FATBIN_ENTRY.size:
                found.append(FATBIN_CUT)
                break
            start = cursor + entry_header
            cursor = start + padded
            if kind != FATBIN_KIND_PTX or not flags & FATBIN_COMPRESSED:
                continue
            try:
                texts.append(_decompress(router[start : start + size], uncompressed))
            except ImportError as error:
                found.append(
                    f"a compressed PTX entry needs the {error.name} package of tei-check-tools.constraints"
                )
            except Exception as error:  # the decoders of zstandard and lz4 raise their own types
                found.append(f"a compressed PTX entry of the router cannot be read: {error}")
        at = router.find(FATBIN_MAGIC, max(end, at + len(FATBIN_MAGIC)))
    return b"\n".join(texts), found


def ptx_problems(router: bytes, cuda_version: str) -> list[str]:
    """Each way in which the PTX modules of *router* need a newer driver than toolkit *cuda_version*."""
    if not cuda_version:
        return ["no CUDA version to check the PTX of the router against"]
    release = ".".join(cuda_version.split(".")[:2])
    limit = TOOLKIT_PTX_ISA.get(release)
    if limit is None:
        return [f"no PTX ISA is known for CUDA {release}; add it to TOOLKIT_PTX_ISA"]
    compressed, unread = fatbin_ptx(router)
    found = {(int(major), int(minor)) for major, minor in PTX_MODULE.findall(router + b"\n" + compressed)}
    if not found:
        return [*unread, "the router holds no PTX module"]
    newest = max(found)
    if newest > limit:
        return [
            *unread,
            f"the router holds PTX of ISA {newest[0]}.{newest[1]}, "
            f"above ISA {limit[0]}.{limit[1]} of CUDA {release}",
        ]
    return unread


def problems(wheel: Path, backend: str, expected: str, cuda_version: str = "") -> list[str]:
    """Each way in which *wheel* lacks what a pack of *backend* needs."""
    found: list[str] = []
    with zipfile.ZipFile(wheel) as archive:
        infos = {info.filename: info for info in archive.infolist()}
        metadata = [name for name in infos if name.endswith(".dist-info/METADATA")]
        if len(metadata) != 1:
            return [f"{wheel.name}: expected one METADATA file, found {len(metadata)}"]
        dist = metadata[0].removesuffix("/METADATA")
        declared = email.message_from_bytes(archive.read(metadata[0])).get("License-Expression")
        router_bytes = archive.read(ROUTER) if ROUTER in infos else b""
    has_ort = ORT_MARK in router_bytes
    if has_ort:
        found.append("the router holds ONNX Runtime, whose notices this wheel does not carry")
    router = infos.get(ROUTER)
    if router is None:
        found.append(f"no {ROUTER}")
    elif not (
        stat.S_ISREG(router.external_attr >> 16) and router.external_attr >> 16 & stat.S_IXUSR
    ):
        found.append(f"{ROUTER} is not an executable file")
    required = ["LICENSE-tei"]
    if "manylinux" in wheel.name:
        required.append("LICENSE-openssl")
    for name in required:
        info = infos.get(f"{dist}/licenses/{name}")
        if info is None or info.file_size == 0:
            found.append(f"no non-empty licenses/{name}")
    third = [
        n
        for n, i in infos.items()
        if n.startswith(f"{dist}/licenses/THIRD-PARTY/tei/") and i.file_size
    ]
    if not third:
        found.append("no non-empty file under licenses/THIRD-PARTY/tei/")
    notice = infos.get(f"{dist}/licenses/{NVIDIA_NOTICE}")
    cuda = backend.startswith("cuda")
    if cuda and router is not None:
        found.extend(ptx_problems(router_bytes, cuda_version))
    if cuda and (notice is None or notice.file_size == 0):
        found.append(f"no non-empty licenses/{NVIDIA_NOTICE}")
    cutlass = [
        n
        for n, i in infos.items()
        if i.file_size
        and n.startswith(f"{dist}/licenses/THIRD-PARTY/tei-notices/")
        and "/cutlass/" in n
        and n.rsplit("/", 1)[-1].upper().startswith("LICENSE")
    ]
    if cuda and not cutlass:
        found.append("no cutlass licence file under licenses/THIRD-PARTY/tei-notices/")
    if not cuda and notice is not None:
        found.append(f"licenses/{NVIDIA_NOTICE} in a build with no NVIDIA files")
    if declared != expected:
        found.append(f"License-Expression is {declared!r}, the build wrote {expected!r}")
    terms = (declared or "").replace(" AND ", " ").split()
    mpl = infos.get(f"{dist}/licenses/SOURCE-MPL-2.0")
    if "MPL-2.0" in terms and (mpl is None or mpl.file_size == 0):
        found.append("no non-empty licenses/SOURCE-MPL-2.0 for the MPL-2.0 crates")
    if "Apache-2.0" not in terms:
        found.append("License-Expression lacks Apache-2.0")
    if cuda != (NVIDIA_TERM in terms):
        found.append(f"License-Expression and backend {backend} disagree on {NVIDIA_TERM}")
    return found


def main(argv: list[str]) -> int:
    if len(argv) not in (4, 5):
        print(__doc__)
        return 2
    expected = Path(argv[3]).read_text(encoding="utf-8").strip()
    found = problems(Path(argv[1]), argv[2], expected, argv[4] if len(argv) == 5 else "")
    for line in found:
        print(line)
    if not found:
        print("OK")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
