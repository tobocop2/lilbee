from lilbee.app import engine_service
from tests.e2e import cells
from tests.e2e.scenarios import load_scenarios


def test_probe() -> None:
    ref = "Qwen/Qwen3-1.7B-GGUF"
    for o in engine_service.engine_options(ref):
        print("ROW", o.name, o.installed, o.route, o.offers_download, o.selectable)
    print("selectable", cells.selectable_engines(ref))
    sc = next(s for s in load_scenarios() if s.id == "macos-m3:mistral.rs:metal:chat")
    for path in cells.expand(sc):
        print("KEYS", path.name, [s.keys for s in path.steps if "Down" in s.keys])
