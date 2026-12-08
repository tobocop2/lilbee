from lilbee.app import engine_service
from tests.e2e import cells

ref = "Qwen/Qwen3-1.7B-GGUF"
for o in engine_service.engine_options(ref):
    print(o.name, "installed=", o.installed, "route=", o.route, "bytes=", o.download_bytes, "offers=", o.offers_download, "selectable=", o.selectable)
print("picker", cells.picker_engines(ref))
print("selectable", cells.selectable_engines(ref))
