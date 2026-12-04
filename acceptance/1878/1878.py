"""Acceptance for #1878: the RAM the catalog fit counts for offloaded experts is sized by the RAM rule.

Run:  PYTHONPATH=<tree>/src UV_NO_SYNC=1 <python of the tree> 1878.py   (no argument, no GPU)

Rule under test. On a host whose fit budget is discrete NVIDIA memory, with expert offload
configured, the system RAM added to the fit budget is the installed RAM less the OS reserve
(cfg.system_memory_reserve_gb, capped at a quarter of installed RAM) less the loopback-preset
reserves. This is the budget the load-time planner uses for host-side memory when it places
one pool (host_cache budget, unified admission budget). cfg.gpu_memory_fraction is a VRAM
setting and does not touch it.

Oracle: the closed formula below, written from the rule and not read from the code under test.
The probes (has_nvidia_gpu, total_system_memory, get_card_memory) are stubbed, so no GPU is needed.
LILBEE_DATA is a fresh folder, so no loopback preset reserves anything.

Cell classes printed on every ROW:
  RED    the issue names it: expected != the base formula (RAM * gpu_memory_fraction).
  KEEP   expected == base: a context that must not change; head equals base.
  GREEN  expected happens to equal the base formula for this input.
Exit code 0 when every row's actual equals its expected; the base run is expected to exit 1.
"""

from __future__ import annotations

import os
import sys
import tempfile

os.environ["LILBEE_DATA"] = tempfile.mkdtemp(prefix="acc1878-")

from contextlib import contextmanager  # noqa: E402
from unittest import mock  # noqa: E402

from lilbee.catalog.header_probe import ExpertLayout  # noqa: E402
from lilbee.core.config import cfg  # noqa: E402
from lilbee.providers import model_cache  # noqa: E402
from lilbee.providers.model_cache import CardMemory  # noqa: E402
from lilbee.runtime import hardware  # noqa: E402

GIB = 1024**3
FAILS: list[str] = []
COUNTS = {"RED": 0, "KEEP": 0, "GREEN": 0}


@contextmanager
def host(*, ram_gib: float, nvidia: bool = True, fraction: float = 0.75, reserve_gib: float = 4.0,
         cpu_moe: bool = True, n_cpu_moe: int | None = None):
    saved = {k: getattr(cfg, k) for k in
             ("gpu_memory_fraction", "system_memory_reserve_gb", "cpu_moe", "n_cpu_moe")}
    cfg.gpu_memory_fraction = fraction
    cfg.system_memory_reserve_gb = reserve_gib
    cfg.cpu_moe = cpu_moe
    cfg.n_cpu_moe = n_cpu_moe
    ram = int(ram_gib * GIB)
    try:
        with mock.patch.object(model_cache, "has_nvidia_gpu", lambda: nvidia), \
                mock.patch.object(model_cache, "total_system_memory", lambda: ram):
            yield ram
    finally:
        for k, v in saved.items():
            setattr(cfg, k, v)


def reserve_oracle(ram: int, reserve_gib: float) -> int:
    return ram - min(int(reserve_gib * GIB), ram // 4)


def row(cell: str, name: str, base_formula: int, expected: int, actual: int) -> None:
    cls = "RED" if expected != base_formula else "KEEP"
    ok = actual == expected
    COUNTS[cls] += 1
    print(f"ROW {cls:4} {'ok  ' if ok else 'FAIL'} {cell} {name}: base_formula={base_formula} "
          f"expected={expected} actual={actual}")
    if not ok:
        FAILS.append(f"{cell} {name}")


def planner_budget() -> int | None:
    """The load-time planner's host RAM budget for one pool, by whichever name the tree has."""
    from lilbee.providers.fleet import planning
    for mod, name in ((planning, "_host_cache_budget"), (model_cache, "host_memory_budget"),
                      (planning, "host_memory_budget")):
        fn = mod.__dict__.get(name)
        if fn is not None:
            return fn()
    return None


# A. headroom grid: RAM x reserve x gpu_memory_fraction.
for ram_gib in (16, 32, 64, 128):
    for reserve in (0.0, 4.0, 16.0):
        for frac in (0.1, 0.3, 0.5, 0.75, 0.9, 1.0):
            with host(ram_gib=ram_gib, fraction=frac, reserve_gib=reserve) as ram:
                row("A-grid", f"ram={ram_gib}G reserve={reserve:g}G fraction={frac}",
                    int(ram * frac), reserve_oracle(ram, reserve), hardware._expert_offload_headroom())

# A2. the reserve cap: a small host keeps a proportional reserve.
with host(ram_gib=8, reserve_gib=4.0) as ram:
    row("A-cap", "ram=8G reserve=4G (cap 2G)", int(ram * 0.75), 6 * GIB, hardware._expert_offload_headroom())

# B. the headroom does not move with gpu_memory_fraction.
for ram_gib in (16, 64):
    seen = set()
    for frac in (0.1, 0.5, 1.0):
        with host(ram_gib=ram_gib, fraction=frac):
            seen.add(hardware._expert_offload_headroom())
    ok = len(seen) == 1
    COUNTS["RED"] += 1
    print(f"ROW RED  {'ok  ' if ok else 'FAIL'} B-indep ram={ram_gib}G distinct headrooms over 3 fractions: {len(seen)} (expected 1)")
    if not ok:
        FAILS.append(f"B-indep ram={ram_gib}G")

# C. the catalog headroom equals the planner's RAM budget for the same host.
for ram_gib in (16, 64):
    for frac in (0.5, 0.9):
        with host(ram_gib=ram_gib, fraction=frac) as ram:
            planned = planner_budget()
            actual = hardware._expert_offload_headroom()
            expected = planned if planned is not None else -1
            row("C-planner", f"ram={ram_gib}G fraction={frac} (planner budget {planned})",
                int(ram * frac), expected, actual)

# D. contexts that must not change: head equals base.
with host(ram_gib=64, nvidia=False):
    row("D-keep", "no NVIDIA GPU", 0, 0, hardware._expert_offload_headroom())
with host(ram_gib=64, cpu_moe=False, n_cpu_moe=None):
    row("D-keep", "offload not configured", 0, 0, hardware._expert_offload_headroom())
for n in (0, -3):
    with host(ram_gib=64, cpu_moe=False, n_cpu_moe=n):
        row("D-keep", f"n_cpu_moe={n}", 0, 0, hardware._expert_offload_headroom())
with host(ram_gib=64, cpu_moe=False, n_cpu_moe=1, fraction=0.75) as ram:
    row("D-on", "n_cpu_moe=1 turns it on", int(ram * 0.75), reserve_oracle(ram, 4.0), hardware._expert_offload_headroom())
with host(ram_gib=64):
    def boom() -> int:
        raise OSError("probe failed")
    with mock.patch.object(model_cache, "total_system_memory", boom):
        row("D-keep", "RAM probe raises", 0, 0, hardware._expert_offload_headroom())
    with mock.patch.object(model_cache, "has_nvidia_gpu", boom):
        row("D-keep", "GPU probe raises", 0, 0, hardware._expert_offload_headroom())


# E. the catalog fit end to end: 24 GiB card, 64 GiB RAM, default reserve 4 GiB.
def fit_rows(frac: float, size_gib: float, layout: ExpertLayout, one_card: bool = False):
    hardware._available_memory_cache.clear()
    card = int(24 * GIB * frac)
    with host(ram_gib=64, fraction=frac), \
            mock.patch.object(model_cache, "get_card_memory", lambda f: CardMemory(int(24 * GIB * f), int(24 * GIB * f))):
        budget = hardware.fit_budget()
        assert budget is not None and budget.fleet_bytes == card
        pool = budget.pool(one_card, layout)
        chip = hardware.compute_fit(hardware.size_bytes_of(size_gib), pool)
    return card, pool, chip


for frac in (0.9, 0.5, 1.0):
    for size_gib in (40, 44, 78, 85):
        card, pool, chip = fit_rows(frac, size_gib, ExpertLayout.SPARSE)
        base_pool = card + int(64 * GIB * frac)
        exp_pool = card + 60 * GIB
        base_chip = hardware.compute_fit(hardware.size_bytes_of(size_gib), base_pool)
        exp_chip = hardware.compute_fit(hardware.size_bytes_of(size_gib), exp_pool)
        cls = "RED" if (exp_chip.level, round(exp_chip.headroom_gb, 2)) != (base_chip.level, round(base_chip.headroom_gb, 2)) else "KEEP"
        ok = (chip.level, round(chip.headroom_gb, 2)) == (exp_chip.level, round(exp_chip.headroom_gb, 2))
        COUNTS[cls] += 1
        print(f"ROW {cls:4} {'ok  ' if ok else 'FAIL'} E-fit sparse {size_gib}G fraction={frac}: "
              f"base={base_chip.level.value}/{base_chip.headroom_gb:+.1f}G "
              f"expected={exp_chip.level.value}/{exp_chip.headroom_gb:+.1f}G "
              f"actual={chip.level.value}/{chip.headroom_gb:+.1f}G")
        if not ok:
            FAILS.append(f"E-fit sparse {size_gib}G fraction={frac}")

# F. dense and unknown layouts and a one-card engine do not use the RAM: head equals base.
for layout in (ExpertLayout.DENSE, ExpertLayout.UNKNOWN):
    for frac in (0.9, 0.5):
        card, pool, _ = fit_rows(frac, 40, layout)
        row("F-keep", f"{layout.name} layout fraction={frac} pool", card, card, pool)
for frac in (0.9, 0.5):
    card, pool, _ = fit_rows(frac, 40, ExpertLayout.SPARSE, one_card=True)
    row("F-keep", f"one-card engine fraction={frac} pool", card, card, pool)

print(f"SUMMARY rows red={COUNTS['RED']} keep={COUNTS['KEEP']} failing={len(FAILS)}")
if FAILS:
    print("FAILING-CELLS", len(FAILS), "first:", "; ".join(FAILS[:5]))
    sys.exit(1)
print("ACCEPT-OK")
