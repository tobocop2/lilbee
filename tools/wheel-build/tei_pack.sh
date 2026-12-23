#!/usr/bin/env bash
# Put a built text-embeddings-router and its licences into the pack folder.
#
# Usage: tei_pack.sh <tei-source-dir> <router-binary> <cargo-features> <target-triple> <out-dir>
#
# NOTICE-NVIDIA-CUDA must already sit in <out-dir>/pack-root/licenses when the build holds NVIDIA files; the pack then
# names the NVIDIA licence. OPENSSL_LICENSE names a licence file to ship as LICENSE-openssl (a Linux pack that carries
# the system OpenSSL). The licence expression is Apache-2.0 (the router) and every licence that cargo-about found.
# Writes <out-dir>/pack-root, <out-dir>/license-expression.txt and <out-dir>/source-date-epoch.
# cargo-about, jq and cargo must be on PATH. PYTHON names the interpreter (default python3).
set -euo pipefail

test "$#" -eq 5 || {
  echo "usage: tei_pack.sh <tei-source-dir> <router-binary> <cargo-features> <target-triple> <out-dir>" >&2
  exit 2
}
src="$1" binary="$2" features="$3" target="$4" out="$5"
python="${PYTHON:-python3}"
here="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "${out}/pack-root/bin" "${out}/pack-root/licenses"
licenses="${out}/pack-root/licenses"

cp "${src}/LICENSE" "${licenses}/LICENSE-tei"
if [ -n "${OPENSSL_LICENSE:-}" ]; then
  cp "${OPENSSL_LICENSE}" "${licenses}/LICENSE-openssl"
fi
bash "${here}/rust_licences.sh" "${src}" "${features}" "${target}" "${licenses}/THIRD-PARTY/tei" "${out}/terms.txt"
"${python}" "${here}/mpl_notice.py" "${out}/terms.json" "${src}/Cargo.lock" "${licenses}/SOURCE-MPL-2.0"
bash "${here}/vendored_notices.sh" "${src}" "${licenses}/THIRD-PARTY/tei-notices"

expression="Apache-2.0"
while IFS= read -r term; do
  case " ${expression//AND/} " in *" ${term} "*) continue ;; esac
  expression="${expression} AND ${term}"
done < "${out}/terms.txt"
if [ -f "${licenses}/NOTICE-NVIDIA-CUDA" ]; then
  expression="${expression} AND LicenseRef-NVIDIA-CUDA-EULA"
fi
echo "License-Expression: ${expression}"
printf '%s\n' "${expression}" > "${out}/license-expression.txt"

cp "${binary}" "${out}/pack-root/bin/text-embeddings-router"
chmod 755 "${out}/pack-root/bin/text-embeddings-router"
# Every member of the archive carries the commit time of the source.
bash "${here}/source_date_epoch.sh" "${src}" > "${out}/source-date-epoch"
