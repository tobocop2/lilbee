"""Check that a text-embeddings-router wheel carries its binary and every licence file it needs.

Usage: check_tei_wheel.py <wheel> <backend> <licence-expression-file> [<cuda-version>]

The wheel must hold an executable router, LICENSE-tei, a non-empty THIRD-PARTY/tei folder and the
licence expression that the build wrote. A CUDA backend also needs a non-empty NOTICE-NVIDIA-CUDA
and the NVIDIA licence term, and the cutlass licence under THIRD-PARTY/tei-notices; no other backend
may carry the NVIDIA notice. A Linux wheel also holds LICENSE-openssl.
An expression with MPL-2.0 needs a non-empty SOURCE-MPL-2.0. A router that holds ONNX Runtime is refused.
A CUDA backend also needs the pinned CUDA version. The check reads the PTX ISA version of each uncompressed
PTX module in the router, and refuses an ISA newer than that toolkit writes: a driver loads PTX only if it
knows the ISA. The nvcc and ptxas strings inside cubins are not PTX and are not read. The check cannot see
PTX in a compressed fatbin entry, so such PTX is not checked.
Prints one line for each problem and exits 1, or prints OK.
"""

from __future__ import annotations

import email
import re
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


def ptx_problems(router: bytes, cuda_version: str) -> list[str]:
    """Each way in which the PTX modules of *router* need a newer driver than toolkit *cuda_version*."""
    if not cuda_version:
        return ["no CUDA version to check the PTX of the router against"]
    release = ".".join(cuda_version.split(".")[:2])
    limit = TOOLKIT_PTX_ISA.get(release)
    if limit is None:
        return [f"no PTX ISA is known for CUDA {release}; add it to TOOLKIT_PTX_ISA"]
    found = {(int(major), int(minor)) for major, minor in PTX_MODULE.findall(router)}
    if not found:
        return ["the router holds no PTX module"]
    newest = max(found)
    if newest > limit:
        return [
            f"the router holds PTX of ISA {newest[0]}.{newest[1]}, "
            f"above ISA {limit[0]}.{limit[1]} of CUDA {release}"
        ]
    return []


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
