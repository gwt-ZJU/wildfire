# scripts/sampling/core.py
import pandas as pd

DENSITY_BANDS = (6.18, 49.0, 742.0)   # 户/km², WUI 规范阈值

def wui_group(cls):
    """WUI_CLASS -> 4 组。"""
    if pd.isna(cls):
        return "无人/水域"
    if cls in ("Uninhabited_Veg", "Uninhabited_NoVeg", "Water"):
        return "无人/水域"
    if "Interface" in cls:
        return "Interface"
    if "Intermix" in cls:
        return "Intermix"
    return "非WUI居住"

def density_band(huden):
    """HUDEN -> 档位 0..3（≤6.18 / 6.18-49 / 49-742 / >742）；缺失按 0。"""
    if pd.isna(huden) or huden <= 0:
        return 0
    if huden <= DENSITY_BANDS[0]:
        return 0
    if huden <= DENSITY_BANDS[1]:
        return 1
    if huden <= DENSITY_BANDS[2]:
        return 2
    return 3

def cell_key(wui_g, band, cond):
    return f"{wui_g}|{band}|{cond}"
