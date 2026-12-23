/**
 * GitHub release listing with the build each release ships for a host:
 * the CUDA build the driver supports, the ROCm build when its gfx manifest
 * covers every host GPU, else the baseline build of the host's CPU family.
 */

import { assetNameFor } from "./assets.mjs";
import { detectHost, MACOS_FLOORS } from "./detect.mjs";
import { launcherFetch } from "./fetch.mjs";
import { LauncherError } from "./errors.mjs";

export const DEFAULT_REPO = "tobocop2/lilbee";
export const USER_AGENT = "lilbee-npm-launcher";

const GITHUB_API = "https://api.github.com";
const RELEASE_HISTORY_LIMIT = 10;
const RELEASE_PAGE_SIZE = 100;
const RELEASE_PAGE_BUDGET = 3;
const RATE_LIMIT_STATUSES = new Set([403, 429]);
const GITHUB_RATE_LIMITED = "GitHub's rate limit was reached; release checks reset within the hour.";
const GFX_MANIFEST_SUFFIX = ".gfx.txt";

/** A release candidate: a tag ending in `rc<n>`, or in the `.dev<n>` of older candidates. */
export function isReleaseCandidate(tag) {
  return /(rc\d+|\.dev\d*)$/i.test(tag);
}

const TAG_PATTERN = /^v?(\d+(?:\.\d+)*)(?:(b|rc)(\d+))?(?:\.dev(\d+))?$/i;
// A .dev build of a version with no suffix comes before its betas.
const PHASE_DEV = 0;
const PHASE_BETA = 1;
const PHASE_CANDIDATE = 2;
const PHASE_FINAL = 3;

/** The parts of a tag, most significant first; a tag of another shape sorts oldest. */
function orderKey(tag) {
  const match = TAG_PATTERN.exec(String(tag));
  if (!match) return [];
  const [, release, suffix, number, dev] = match;
  const parts = release.split(".").map(Number);
  while (parts.length < 3) parts.push(0);
  let phase = dev === undefined ? PHASE_FINAL : PHASE_DEV;
  if (suffix) phase = suffix.toLowerCase() === "b" ? PHASE_BETA : PHASE_CANDIDATE;
  return [...parts, phase, Number(number ?? 0), dev === undefined ? Number.MAX_SAFE_INTEGER : Number(dev)];
}

/** Order release tags newest-first: beta, then release candidate, then the final release. */
export function compareReleaseTags(a, b) {
  const ka = orderKey(a);
  const kb = orderKey(b);
  for (let i = 0; i < Math.max(ka.length, kb.length); i += 1) {
    const d = (kb[i] ?? -1) - (ka[i] ?? -1);
    if (d) return d;
  }
  return 0;
}

function githubHeaders(env) {
  const headers = { "user-agent": USER_AGENT, accept: "application/vnd.github+json" };
  const token = env.GITHUB_TOKEN || env.GH_TOKEN;
  if (token) headers.authorization = `Bearer ${token}`;
  return headers;
}

async function fetchGitHub(fetchImpl, url, env) {
  const res = await fetchImpl(url, { headers: githubHeaders(env) });
  if (RATE_LIMIT_STATUSES.has(res.status)) throw new LauncherError("rate-limited", GITHUB_RATE_LIMITED, { status: res.status });
  return res;
}

/** The hex sha256 GitHub reports for an asset, or null when the release carries none. */
function digestOf(asset) {
  const digest = asset.digest;
  return typeof digest === "string" && digest.startsWith("sha256:") ? digest.slice("sha256:".length) : null;
}

/** The gfx targets a manifest lists, or null when it is missing, unreachable, or empty. */
async function shippedGfxTargets(fetchImpl, manifest) {
  if (!manifest) return null;
  try {
    const res = await fetchImpl(manifest.browser_download_url, { headers: { "user-agent": USER_AGENT } });
    if (!res.ok) return null;
    const targets = (await res.text()).split("\n").map((line) => line.trim()).filter(Boolean);
    return targets.length ? new Set(targets) : null;
  } catch {
    return null;
  }
}

/** The GPU build the host's variant asks for, and the baseline build it falls back to. */
function buildsFor(host) {
  const compat = host.variant === "compat" || host.variant.startsWith("compat-");
  const baseline = compat ? "compat" : "default";
  const gpu = host.variant === baseline ? null : host.variant;
  return { baseline, gpu };
}

/** The baseline asset of `data` for the host, or null when the release ships none for it. */
function baselineAsset(data, host) {
  const { baseline } = buildsFor(host);
  let name;
  try {
    name = assetNameFor(host.platform, host.arch, baseline);
  } catch {
    return null;
  }
  return (data.assets ?? []).find((a) => a.name === name) ?? null;
}

/** The macOS floors behind a Mac's compat build, as a sentence that ends in `missing`; "" for any other host. */
function oldMacosReason(host, missing) {
  const floors = MACOS_FLOORS[host.arch];
  if (host.platform !== "darwin" || buildsFor(host).baseline !== "compat" || !floors || floors.compat === floors.main) return "";
  const asset = assetNameFor(host.platform, host.arch, "compat");
  return ` The main build needs macOS ${floors.main} or newer; an older macOS from ${floors.compat} on needs ${asset}, ${missing}.`;
}

/** The build of `data` this host should run: its GPU build when the release ships one it can run, else `fallback`. */
async function resolveBuild(data, fallback, host, fetchImpl) {
  const { baseline, gpu } = buildsFor(host);
  const find = (name) => (data.assets ?? []).find((a) => a.name === name);
  let pick = { variant: baseline, asset: fallback };
  let amd = host.detection.amd;
  if (gpu) {
    const gpuAsset = find(assetNameFor(host.platform, host.arch, gpu));
    const refusal = await gpuRefusal(gpu, gpuAsset, host, find, fetchImpl);
    if (refusal === null) pick = { variant: gpu, asset: gpuAsset };
    else if (isRocm(gpu) && amd.status === "detected") amd = { status: "unsupported", gfxTargets: amd.gfxTargets, reason: refusal };
  }
  return {
    tag: data.tag_name,
    releaseCandidate: isReleaseCandidate(data.tag_name),
    assetName: pick.asset.name,
    variant: pick.variant,
    detection: { ...host.detection, amd },
    size: pick.asset.size,
    digest: digestOf(pick.asset),
    url: pick.asset.browser_download_url,
  };
}

function isRocm(variant) {
  return variant.endsWith("rocm");
}

/** Why the release's GPU build cannot serve the host, or null when it can. */
async function gpuRefusal(gpu, gpuAsset, host, find, fetchImpl) {
  if (!gpuAsset) return "no-asset";
  if (!isRocm(gpu) || host.amdGfxTargets.length === 0) return null;
  const shipped = await shippedGfxTargets(fetchImpl, find(gpuAsset.name + GFX_MANIFEST_SUFFIX));
  if (shipped === null) return "no-manifest";
  return host.amdGfxTargets.every((target) => shipped.has(target)) ? null : "missing-kernels";
}

async function resolveQuery(query) {
  const env = query.env ?? process.env;
  return {
    repo: query.repo ?? DEFAULT_REPO,
    includeReleaseCandidates: query.includeReleaseCandidates ?? false,
    env,
    host: query.host ?? (await detectHost(env)),
    fetchImpl: query.fetch ?? (await launcherFetch(env)),
  };
}

/** Releases that ship a baseline build for the host, newest first, within the per-kind quotas. */
async function collectInstallable(q, limit) {
  const found = [];
  let stable = 0;
  let candidates = 0;
  for (let page = 1; page <= RELEASE_PAGE_BUDGET; page += 1) {
    const url = `${GITHUB_API}/repos/${q.repo}/releases?per_page=${RELEASE_PAGE_SIZE}&page=${page}`;
    const res = await fetchGitHub(q.fetchImpl, url, q.env);
    if (!res.ok) throw new LauncherError("http", `GET ${url} -> HTTP ${res.status}`, { status: res.status });
    const releases = await res.json();
    for (const data of releases) {
      if (data.draft) continue;
      const isCandidate = isReleaseCandidate(data.tag_name);
      if (isCandidate && !q.includeReleaseCandidates) continue;
      // A release candidate stays a GitHub pre-release.
      if (data.prerelease && !isCandidate) continue;
      if (isCandidate ? candidates >= limit : stable >= limit) continue;
      const fallback = baselineAsset(data, q.host);
      if (!fallback) continue;
      found.push({ data, fallback });
      if (isCandidate) candidates += 1;
      else stable += 1;
      if (stable >= limit && (!q.includeReleaseCandidates || candidates >= limit)) return found;
    }
    if (releases.length < RELEASE_PAGE_SIZE) break;
  }
  return found;
}

/**
 * Published releases that ship a build for the host, newest first: up to `limit`
 * stable releases plus up to `limit` release candidates when `includeReleaseCandidates` is set.
 */
export async function listReleases(query = {}) {
  const q = await resolveQuery(query);
  const limit = query.limit ?? RELEASE_HISTORY_LIMIT;
  const candidates = await collectInstallable(q, limit);
  return Promise.all(candidates.map(({ data, fallback }) => resolveBuild(data, fallback, q.host, q.fetchImpl)));
}

/** The newest installable release on the chosen channel. Throws when none exists. */
export async function latestRelease(query = {}) {
  const { host, fetchImpl } = await resolveQuery(query);
  const [newest] = await listReleases({ ...query, host, fetch: fetchImpl, limit: 1 });
  if (!newest) throw new LauncherError("no-release", `No installable lilbee release was found.${oldMacosReason(host, "which no release ships yet")}`);
  return newest;
}

/** One release by tag, resolved for the host. Throws when the tag or the host's build is missing. */
export async function releaseByTag(tag, query = {}) {
  const q = await resolveQuery(query);
  const url = `${GITHUB_API}/repos/${q.repo}/releases/tags/${tag}`;
  const res = await fetchGitHub(q.fetchImpl, url, q.env);
  if (res.status === 404) throw new LauncherError("no-release", `Release ${tag} was not found in ${q.repo}.`, { status: res.status });
  if (!res.ok) throw new LauncherError("http", `GET ${url} -> HTTP ${res.status}`, { status: res.status });
  const data = await res.json();
  const fallback = baselineAsset(data, q.host);
  if (!fallback) {
    const reason = oldMacosReason(q.host, "which this release does not ship");
    throw new LauncherError("no-release", `Release ${tag} has no build for ${q.host.platform}/${q.host.arch}.${reason}`);
  }
  return resolveBuild(data, fallback, q.host, q.fetchImpl);
}
