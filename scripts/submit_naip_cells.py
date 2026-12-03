"""最小提交驱动：对选定格提交灾前/灾后 NAIP toDrive 任务。

保留全部安全闸（网格断言、逐格日期预检、fileDimensions 单文件），省去完整 CLI/监控/重试。
用法（在仓库根目录）:
  python scripts/submit_naip_cells.py r04:c04   # 指定格（门禁）
  python scripts/submit_naip_cells.py           # 全部 90 格
已 COMPLETED 的任务自动跳过（可安全重跑）。
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.download_full_fire_naip import parse_cells_spec, write_json_atomic
from scripts.export_naip_to_drive import (
    DEFAULT_CELLS_JSON, DEFAULT_GPKG, DEFAULT_MANIFEST, DEFAULT_STATE, FIRE_DATE,
    PHASES, assert_grid_matches_perimeter, build_export_config, build_mosaic,
    cell_scenes, check_dates, init_ee, load_cells_doc, manifest_entry, submit_cell,
)

FIRE_EPOCH_MS = int(
    datetime.fromisoformat(FIRE_DATE).replace(tzinfo=timezone.utc).timestamp() * 1000)


def main() -> int:
    spec = sys.argv[1] if len(sys.argv) > 1 else None
    doc = load_cells_doc(json.loads(DEFAULT_CELLS_JSON.read_text(encoding="utf-8")))
    assert_grid_matches_perimeter(doc, DEFAULT_GPKG)
    if spec:
        r0, r1, c0, c1 = parse_cells_spec(spec, doc["grid"]["rows"], doc["grid"]["cols"])
        cells = [c for c in doc["cells"] if r0 <= c["r"] <= r1 and c0 <= c["c"] <= c1]
    else:
        cells = doc["cells"]
    print(f"网格断言通过；本次 {len(cells)} 格 × {len(PHASES)} 时相")

    manifest = (json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8"))
                if DEFAULT_MANIFEST.exists() else {"entries": {}})
    state = (json.loads(DEFAULT_STATE.read_text(encoding="utf-8"))
             if DEFAULT_STATE.exists() else {"tasks": {}})

    init_ee()
    n_ok = n_skip = n_done = 0
    for cell in cells:
        for phase in PHASES:
            cfg = build_export_config(cell, phase)
            if state["tasks"].get(cfg["description"], {}).get("last_state") == "COMPLETED":
                print(f"[SKIP-DONE] {cfg['description']}")
                n_done += 1
                continue
            try:
                prov = check_dates(
                    cell_scenes(cell["bounds_3857"], phase), phase, FIRE_EPOCH_MS)
            except ValueError as e:
                print(f"[SKIP] {cfg['description']}: {e}")
                n_skip += 1
                continue
            manifest["entries"][cfg["description"]] = manifest_entry(cell, phase, prov)
            task_id = submit_cell(build_mosaic(cell["bounds_3857"], phase), cfg)
            state["tasks"][cfg["description"]] = {
                "task_id": task_id, "cell_id": cell["id"], "phase": phase,
                "last_state": "SUBMITTED",
                "submitted_at": datetime.now(tz=timezone.utc).isoformat(),
                "error_message": None,
            }
            print(f"[SUBMIT] {cfg['description']} -> {task_id} "
                  f"(dates={prov['acquisition_dates']})")
            n_ok += 1
    write_json_atomic(DEFAULT_MANIFEST, manifest)
    write_json_atomic(DEFAULT_STATE, state)
    print(f"提交 {n_ok}，预检跳过 {n_skip}，已完成跳过 {n_done}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
