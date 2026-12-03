# scripts/verify_naip_drive_export.py
"""GEE NAIP Drive 导出下载后校验：坐标/波段/尺寸/dtype/GSD/日期三方核对。

用法：
  python scripts/verify_naip_drive_export.py <下载目录> \
      --manifest data/raw/naip_full/gee_drive_manifest.json
输出 verification_report.csv（同目录），任一 FAIL 退出码非 0。
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

BOUNDS_TOL_M = 1e-6
GSD_TOL_M = 1e-9


def check_raster(path: Path, exp: dict) -> list[dict]:
    """单文件坐标/波段/尺寸检查；返回 issue 列表（空=全过）。"""
    issues = []

    def fail(check, detail):
        issues.append({"file": path.name, "check": check, "status": "FAIL",
                       "detail": detail})

    try:
        import rasterio
        with rasterio.open(path) as ds:
            if ds.crs is None or ds.crs.to_string() != exp["crs"]:
                fail("crs", f"{ds.crs} != {exp['crs']}")
            if ds.count != len(exp["bands"]):
                fail("band_count", f"{ds.count} != {len(exp['bands'])}")
            elif any(d != exp["dtype"] for d in ds.dtypes):
                fail("dtype", f"{ds.dtypes} != {exp['dtype']}")
            if (ds.width, ds.height) != (exp["width_px"], exp["height_px"]):
                fail("size", f"{ds.width}x{ds.height} != "
                             f"{exp['width_px']}x{exp['height_px']}")
            t = ds.transform
            if abs(t.a - exp["gsd"]) > GSD_TOL_M or abs(t.e + exp["gsd"]) > GSD_TOL_M:
                fail("gsd", f"transform {t.a}/{t.e} != ±{exp['gsd']}")
            xmin, ymin, xmax, ymax = exp["bounds_3857"]
            if abs(t.c - xmin) > BOUNDS_TOL_M or abs(t.f - ymax) > BOUNDS_TOL_M:
                fail("origin", f"origin ({t.c},{t.f}) != ({xmin},{ymax})")
            b = ds.bounds
            # 左/上（origin）严格 1e-6；右/下由 origin+dims*gsd 派生——cells.json 的
            # width_px=round(w/gsd)，名义 bounds 与导出网格右/下边可差半像元
            half_px = exp["gsd"] / 2 + 1e-6
            if abs(b.left - xmin) > BOUNDS_TOL_M or abs(b.top - ymax) > BOUNDS_TOL_M:
                fail("bounds", f"left/top {(b.left, b.top)} != {(xmin, ymax)}")
            if abs(b.right - xmax) > half_px or abs(b.bottom - ymin) > half_px:
                fail("bounds", f"right/bottom {(b.right, b.bottom)} != "
                               f"{(xmax, ymax)} (±{half_px:.4f}m 半像元)")
    except Exception as e:  # 文件损坏/缺band等
        fail("open", repr(e))
    return issues


def check_adjacency(exps: list[dict], phase_key) -> list[dict]:
    """同时相内相邻格无缝无重叠检查（按 bounds 空间关系，容差 1e-3m）。"""
    tol = 1e-3
    issues = []
    groups = defaultdict(list)
    for e in exps:
        groups[phase_key(e)].append(e)
    for phase, es in groups.items():
        by_row = defaultdict(list)
        for e in es:
            by_row[round(e["bounds_3857"][1], 3)].append(e)  # 同 ymin 视为同排
        for ymin, row in by_row.items():
            row.sort(key=lambda e: e["bounds_3857"][0])
            for a, b in zip(row, row[1:]):
                gap = b["bounds_3857"][0] - a["bounds_3857"][2]
                if abs(gap) > tol:
                    issues.append({"check": "adjacency", "status": "FAIL",
                                   "detail": f"{phase} 排 ymin={ymin} 格缝 {gap:+.6f}m"})
    return issues


def nir_heuristic(path: Path, warn_threshold: float = 1.0) -> str | None:
    """波段序启发式：抽稀读全图，均值 N 应 > R（植被主导的乡村火场）。仅 WARN。"""
    try:
        import numpy as np
        import rasterio
        with rasterio.open(path) as ds:
            small = ds.read(out_shape=(ds.count, 256, 256))
        if small.shape[0] < 4:
            return None
        r_mean, n_mean = float(small[0].mean()), float(small[3].mean())
        if n_mean <= r_mean * warn_threshold:
            return (f"WARN: NIR({n_mean:.1f}) <= R({r_mean:.1f})，"
                    f"波段序可能异常（不判 FAIL）")
        return None
    except Exception:
        return None


def date_cross_check(entry: dict) -> str | None:
    """文件名年份 ↔ phase ↔ provenance 日期 ↔ 起火日 三方核对。"""
    m = re.search(r"_(before|after)_(\d{4})\.tif$", entry["drive_file"])
    if not m:
        return f"FAIL: 文件名不含时相/年份: {entry['drive_file']}"
    kind, year = m.group(1), m.group(2)
    if f"{kind}_{year}" != entry["phase"]:
        return f"FAIL: 文件名 {kind}_{year} != phase {entry['phase']}"
    fire = entry["fire_date"]
    for d in entry["provenance"]["acquisition_dates"]:
        if kind == "before" and not (d < fire and d.startswith(year)):
            return f"FAIL: 灾前日期 {d} 违规（fire={fire}, year={year}）"
        if kind == "after" and not (d > fire and d.startswith(year)):
            return f"FAIL: 灾后日期 {d} 违规（fire={fire}, year={year}）"
    return None


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="GEE NAIP Drive 导出下载后校验")
    p.add_argument("download_dir", type=Path)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--report", type=Path, default=None)
    args = p.parse_args(argv)

    import json
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entries = manifest["entries"]
    report_path = args.report or (args.download_dir / "verification_report.csv")

    rows, n_fail, n_warn, n_missing = [], 0, 0, 0
    exps_by_file = {}
    for desc, entry in sorted(entries.items()):
        f = args.download_dir / entry["drive_file"]
        exps_by_file[entry["drive_file"]] = entry["expected"]
        if not f.exists():
            rows.append({"file": entry["drive_file"], "check": "exists",
                         "status": "FAIL", "detail": "文件缺失"})
            n_fail += 1
            n_missing += 1
            continue
        for issue in check_raster(f, entry["expected"]):
            rows.append(issue)
            n_fail += 1
        msg = date_cross_check(entry)
        if msg:
            rows.append({"file": entry["drive_file"], "check": "dates",
                         "status": "FAIL", "detail": msg})
            n_fail += 1
        w = nir_heuristic(f)
        if w:
            rows.append({"file": entry["drive_file"], "check": "band_order",
                         "status": "WARN", "detail": w})
            n_warn += 1
        if not any(r["file"] == entry["drive_file"] and r["status"] == "FAIL"
                   for r in rows):
            rows.append({"file": entry["drive_file"], "check": "*",
                         "status": "PASS", "detail": ""})

    # 目录里不应存在的文件（EE 自动切片产物 / 重试残留，均破坏 180 文件契约）
    known = {e["drive_file"] for e in entries.values()}
    for extra in sorted(args.download_dir.glob("*.tif")):
        if extra.name not in known:
            rows.append({"file": extra.name, "check": "unexpected_file",
                         "status": "FAIL", "detail": "不在 manifest 中（疑似 EE 切片/残留副本）"})
            n_fail += 1

    for issue in check_adjacency(list(exps_by_file.values()),
                                 # 文件名 -> "before"/"after"：灾前/灾后各自组内做邻接检查
                                 # （不能只删年份——格 id 仍在文件名里，键会退化成每格一组）
                                 phase_key=lambda e: re.sub(r".*_(before|after)_\d{4}\.tif$",
                                     r"\1",
                                     next(k for k, v in exps_by_file.items()
                                          if v is e))):
        rows.append({"file": "(grid)", **issue})
        n_fail += 1

    with open(report_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "check", "status", "detail"])
        w.writeheader()
        w.writerows(rows)
    total = len(entries)
    print(f"校验 {total} 个文件: FAIL={n_fail} (缺失 {n_missing}), WARN={n_warn}")
    print(f"报告: {report_path}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
