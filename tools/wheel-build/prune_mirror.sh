#!/usr/bin/env bash
# List, and with --delete remove, the engine-mirror assets that no supported ref
# can ask for. Supported refs are the base ref (main) and the newest --tags
# release tags. An asset is kept when a supported ref computes its key (the
# engine recipe hash, or the Nuitka lock hash plus the age bucket the ref's own
# mirror script uses), or when it is younger than --grace-days. A name this
# script does not recognize is kept.
#
# The default run only prints one line per asset: VERDICT, size, created, name,
# reason. Deleting needs the explicit --delete flag.
#
# Usage:
#   prune_mirror.sh [--delete] [--base REF] [--tags N] [--grace-days D] [--now EPOCH]
#
# Run it from a clone that holds the tags and full history. Reads:
#   GITHUB_REPOSITORY   owner/repo (set by Actions)
#   GH_TOKEN            token for gh; contents: write only with --delete
#   MIRROR_RELEASE_TAG  mirror release tag (default engine-binaries)

set -euo pipefail

readonly DEFAULT_RELEASE_TAG="engine-binaries"
readonly DEFAULT_TAGS=2
readonly DEFAULT_GRACE_DAYS=14
# The age bucket in days when a ref's nuitka-object-cache action sets no default.
readonly DEFAULT_REFRESH_DAYS=30
readonly SECONDS_PER_DAY=86400
readonly ENGINE_RE='^engine-.+-[0-9a-f]{64}\.tar\.gz$'
readonly NUITKA_RE='^nuitka-objects-.+-[0-9a-f]{64}(\.b[0-9]+)?\.tar\.gz$'

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="${GITHUB_REPOSITORY:?GITHUB_REPOSITORY is required}"
release_tag="${MIRROR_RELEASE_TAG:-${DEFAULT_RELEASE_TAG}}"

delete=0
base_ref="HEAD"
tag_count="${DEFAULT_TAGS}"
grace_days="${DEFAULT_GRACE_DAYS}"
now="$(date -u +%s)"

while [ $# -gt 0 ]; do
    case "$1" in
        --delete) delete=1 ;;
        --base) base_ref="${2:?--base needs a ref}"; shift ;;
        --tags) tag_count="${2:?--tags needs a number}"; shift ;;
        --grace-days) grace_days="${2:?--grace-days needs a number}"; shift ;;
        --now) now="${2:?--now needs epoch seconds}"; shift ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done
for number in "${tag_count}" "${grace_days}" "${now}"; do
    [[ "${number}" =~ ^[0-9]+$ ]] || { echo "expected a whole number, got '${number}'." >&2; exit 2; }
done

# GitHub's hashFiles: sha256 over the concatenated sha256 digests of the files.
# A file the ref does not have is skipped, as hashFiles skips a missing pattern.
hash_blobs() {
    local ref="${1}" path
    shift
    for path in "$@"; do
        git cat-file -e "${ref}:${path}" 2>/dev/null || continue
        git show "${ref}:${path}" | openssl dgst -sha256 -binary
    done | openssl dgst -sha256 -r | cut -d' ' -f1
}

# The files hashed into a ref's engine key, one path per line: the hashFiles list
# in that ref's own bundle-llama-server action, so a recipe file added later
# needs no second edit here.
engine_recipe_files() {
    local ref="${1}" files
    files="$(git show "${ref}:.github/actions/bundle-llama-server/action.yml" 2>/dev/null \
        | grep -o "hashFiles('engine-versions.env', [^)]*)" | head -n 1 | grep -o "'[^']*'" | tr -d "'")" || true
    [ -n "${files}" ] || { echo "No engine recipe list in the bundle-llama-server action at ${ref}." >&2; return 1; }
    printf '%s\n' "${files}"
}

nuitka_hash() {
    local ref="${1}" hash
    git cat-file -e "${ref}:uv.lock" 2>/dev/null || return 0
    git cat-file -e "${ref}:scripts/strip_own_version.sh" 2>/dev/null || return 0
    hash="$(bash <(git show "${ref}:scripts/strip_own_version.sh") <(git show "${ref}:uv.lock") /dev/stdout \
        | openssl dgst -sha256 -binary | openssl dgst -sha256 -r | cut -d' ' -f1)" || return 0
    printf '%s\n' "${hash}"
}

# 0 when the ref's mirror script has no age bucket: its names carry no .b<N>.
refresh_days() {
    local ref="${1}" action
    if ! git show "${ref}:tools/wheel-build/ci_mirror.sh" 2>/dev/null | grep -q 'MIRROR_REFRESH_DAYS'; then
        echo 0
        return 0
    fi
    action="$(git show "${ref}:.github/actions/nuitka-object-cache/action.yml" 2>/dev/null \
        | awk '/^  refresh-days:/ { seen = 1 } seen && /default:/ { gsub(/[^0-9]/, "", $0); print; exit }')"
    echo "${action:-${DEFAULT_REFRESH_DAYS}}"
}

# Each keep entry is "<asset-name suffix>|<ref>"; an asset is asked for when its
# name ends in "-<suffix>". The suffix comes from ci_mirror.sh, the same
# derivation the workflows use for the asset name.
keep_suffixes=()
add_suffix() {
    local key="${1}" ref_label="${2}"
    keep_suffixes+=("$(GITHUB_REPOSITORY="${repo}" bash "${script_dir}/ci_mirror.sh" asset-name "${key}")|${ref_label}")
}

build_keep_set() {
    local label ref engine nuitka days bucket entry path files recipe tag_n=0
    local refs=("main|${base_ref}")
    while IFS= read -r label; do
        [ -z "${label}" ] || { refs+=("${label}|${label}"); tag_n=$((tag_n + 1)); }
    done < <(git tag --sort=-creatordate --list 'v*' | head -n "${tag_count}")
    if [ "${tag_n}" -lt "${tag_count}" ]; then
        echo "Found ${tag_n} release tags, expected ${tag_count}; fetch the tags before a prune." >&2
        return 1
    fi
    for entry in "${refs[@]}"; do
        label="${entry%%|*}"
        ref="${entry#*|}"
        files="$(engine_recipe_files "${ref}")" || return 1
        recipe=()
        while IFS= read -r path; do recipe+=("${path}"); done <<< "${files}"
        engine="$(hash_blobs "${ref}" "${recipe[@]}")"
        add_suffix "${engine}" "${label}"
        nuitka="$(nuitka_hash "${ref}")"
        days="$(refresh_days "${ref}")"
        echo "# ref ${label} (${ref}): engine_hash=${engine:0:12} nuitka_hash=${nuitka:0:12} refresh_days=${days}"
        [ -n "${nuitka}" ] || continue
        if [ "${days}" -eq 0 ]; then
            add_suffix "${nuitka}" "${label}"
        else
            bucket=$(( now / (days * SECONDS_PER_DAY) ))
            add_suffix "${nuitka}.b${bucket}" "${label}"
            add_suffix "${nuitka}.b$((bucket - 1))" "${label}"
        fi
    done
}

# Prints "<refs>" for the refs whose key matches the asset name, or nothing.
asking_refs() {
    local name="${1}" entry hits=""
    for entry in "${keep_suffixes[@]}"; do
        case "${name}" in
            *"-${entry%%|*}") hits="${hits}${hits:+,}${entry#*|}" ;;
        esac
    done
    printf '%s\n' "${hits}"
}

decide() {
    local name="${1}" created="${2}" age_days="${3}" hits
    if [[ "${name}" =~ ${ENGINE_RE} || "${name}" =~ ${NUITKA_RE} ]]; then
        hits="$(asking_refs "${name}")"
        if [ -n "${hits}" ]; then
            echo "KEEP|key of ${hits}"
        elif [ "${age_days}" -lt "${grace_days}" ]; then
            echo "KEEP|grace: created ${age_days} days ago"
        else
            echo "PRUNE|no supported ref asks for it"
        fi
    else
        echo "KEEP|unrecognized name, never pruned"
    fi
}

main() {
    local release_id listing id name size created created_epoch verdict why age_days
    local keep_n=0 prune_n=0 prune_bytes=0

    build_keep_set
    release_id="$(gh api "repos/${repo}/releases/tags/${release_tag}" --jq .id)"
    listing="$(gh api --paginate "repos/${repo}/releases/${release_id}/assets?per_page=100" \
        --jq '.[] | [.id, .name, .size, .created_at, (.created_at | fromdateiso8601)] | @tsv')"
    if [ -z "${listing}" ]; then
        echo "The release ${release_tag} lists no assets; nothing to prune." >&2
        return 1
    fi

    echo "# columns: verdict	size	created	name	why"
    while IFS=$'\t' read -r id name size created created_epoch; do
        age_days=$(( (now - created_epoch) / SECONDS_PER_DAY ))
        why="$(decide "${name}" "${created}" "${age_days}")"
        verdict="${why%%|*}"
        why="${why#*|}"
        printf '%s\t%s\t%s\t%s\t%s\n' "${verdict}" "${size}" "${created}" "${name}" "${why}"
        if [ "${verdict}" = "KEEP" ]; then
            keep_n=$((keep_n + 1))
        else
            prune_n=$((prune_n + 1))
            prune_bytes=$((prune_bytes + size))
            if [ "${delete}" -eq 1 ]; then
                gh api -X DELETE "repos/${repo}/releases/assets/${id}" >/dev/null
                echo "# deleted ${name}"
            fi
        fi
    done <<< "${listing}"
    echo "# KEEP assets=${keep_n}"
    echo "# PRUNE assets=${prune_n} bytes=${prune_bytes}"
    [ "${delete}" -eq 1 ] || echo "# list only: nothing deleted; pass --delete to remove the PRUNE assets"
}

main
