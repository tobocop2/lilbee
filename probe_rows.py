from lilbee.app import engine_service
from tests.e2e import cells
from tests.e2e.scenarios import load_scenarios

ref = "Qwen/Qwen3-1.7B-GGUF"
print("selectable", cells.selectable_engines(ref), "file", cells.__file__)
sc = next(s for s in load_scenarios() if s.id == "macos-m3:mistral.rs:metal:chat")
for path in cells.expand(sc):
    keys = [s.keys for s in path.steps if "Down" in s.keys]
    print(path.name, keys)
