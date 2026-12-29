#!/usr/bin/env python3
"""
绘制《01_阵营与地缘格局/欧亚中间带与次级大国》博物馆级区域战略地图：
- 地图/亚欧腹地裂解、草原走廊与咽喉地形图.png
"""

import json
import os
import urllib.request
import zipfile
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Circle

Image.MAX_IMAGE_PIXELS = None

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "地图"))
os.makedirs(OUT_DIR, exist_ok=True)
CACHE_DIR = os.environ.get("NMS_MAP_CACHE", "/tmp/nms_map_data_cache")
os.makedirs(CACHE_DIR, exist_ok=True)


def ensure_data():
    files = {
        "ne_relief.zip": "https://naciscdn.org/naturalearth/50m/raster/HYP_50M_SR_W.zip",
        "ob_50m.zip": "https://naciscdn.org/naturalearth/50m/raster/OB_50M.zip",
        "coastline.geojson": "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_coastline.geojson",
        "rivers.geojson": "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_rivers_lake_centerlines.geojson",
        "submarine_cables.json": "https://www.submarinecablemap.com/api/v3/cable/cable-geo.json",
    }
    for fname, url in files.items():
        fpath = os.path.join(CACHE_DIR, fname)
        if not os.path.exists(fpath):
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req) as resp, open(fpath, "wb") as out:
                out.write(resp.read())
    if not os.path.exists(os.path.join(CACHE_DIR, "HYP_50M_SR_W.tif")):
        with zipfile.ZipFile(os.path.join(CACHE_DIR, "ne_relief.zip")) as zf:
            zf.extractall(CACHE_DIR)
    if not os.path.exists(os.path.join(CACHE_DIR, "OB_50M", "OB_50M.tif")):
        with zipfile.ZipFile(os.path.join(CACHE_DIR, "ob_50m.zip")) as zf:
            zf.extractall(CACHE_DIR)


def get_fonts():
    return (
        font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
        font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"),
    )


def load_crop(lon0, lon1, lat0, lat1):
    npy_cache = os.path.join(CACHE_DIR, "museum_comp_50m.npy")
    if os.path.exists(npy_cache):
        comp = np.load(npy_cache, mmap_mode="r")
    else:
        hyp = np.array(Image.open(os.path.join(CACHE_DIR, "HYP_50M_SR_W.tif"))).astype(np.float32)
        ob = np.array(Image.open(os.path.join(CACHE_DIR, "OB_50M", "OB_50M.tif"))).astype(np.float32)
        water = ((hyp[:, :, 2] - hyp[:, :, 0]) > 35) & (hyp[:, :, 1] > 175)
        comp = hyp.copy()
        comp[~water] = np.clip(comp[~water] * 0.78 + np.array([18.0, 20.0, 22.0]), 0, 232)
        comp[water] = np.clip((0.18 * hyp[water] + 0.82 * ob[water]) * np.array([0.58, 0.68, 0.82]) + np.array([8.0, 14.0, 26.0]), 0, 255)
        comp = comp.astype(np.uint8)
        np.save(npy_cache, comp)
    h, w, _ = comp.shape
    x0, x1 = int((lon0 + 180) / 360 * w), int((lon1 + 180) / 360 * w)
    y0, y1 = int((90 - lat1) / 180 * h), int((90 - lat0) / 180 * h)
    return comp[y0:y1, x0:x1]


def plot_geojson(ax, fc, lon0, lon1, lat0, lat1, color, lw, alpha=0.75, zorder=3):
    for feat in fc["features"]:
        geom = feat.get("geometry")
        if not geom:
            continue
        gtype = geom["type"]
        coords_list = [geom["coordinates"]] if gtype == "LineString" else (
            geom["coordinates"] if gtype in ("MultiLineString", "Polygon") else
            [ring for poly in geom["coordinates"] for ring in poly]
        )
        for line in coords_list:
            pts = np.asarray(line)
            if pts.ndim != 2 or len(pts) < 2:
                continue
            lons, lats = pts[:, 0], pts[:, 1]
            if lons.max() < lon0 or lons.min() > lon1 or lats.max() < lat0 or lats.min() > lat1:
                continue
            if len(np.where(np.abs(np.diff(lons)) > 90)[0]) == 0:
                ax.plot(lons, lats, color=color, lw=lw, alpha=alpha, zorder=zorder)


def lbl(ax, font, x, y, text, color="#f8fafc", fs=7.8, dx=0.0, dy=0.0, ha="left", va="center", lw=2.3, alpha=1.0, zorder=16):
    t = ax.text(x + dx, y + dy, text, fontproperties=font, fontsize=fs, color=color, ha=ha, va=va, alpha=alpha, zorder=zorder)
    t.set_path_effects([pe.withStroke(linewidth=lw, foreground="#090e16")])
    return t


def pt_lbl(ax, font, x, y, text, marker="o", mcol="#facc15", ms=5.4, tcol="#f8fafc", fs=7.5, dx=0.8, dy=0.0, ha="left", zorder=15):
    ax.plot(x, y, marker=marker, color=mcol, markersize=ms, markeredgecolor="#111827", markeredgewidth=0.85, zorder=zorder)
    if text:
        lbl(ax, font, x, y, text, color=tcol, fs=fs, dx=dx, dy=dy, ha=ha, zorder=zorder + 1)


def draw_poly(ax, coords, fc, ec, alpha_f=0.22, lw=1.2, ls="-", hatch=None, zorder=5):
    pts = np.asarray(coords, dtype=float)
    p = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, lw=lw, ls=ls, hatch=hatch, zorder=zorder)
    p.set_alpha(alpha_f)
    ax.add_patch(p)
    ring = np.vstack([pts, pts[0]])
    ax.plot(ring[:, 0], ring[:, 1], color=ec, lw=lw, ls=ls, alpha=0.85, zorder=zorder + 0.2)


def draw_railway(ax, pts, color="#fde047", lw=1.7, step=1.5, tlen=0.42, zorder=8):
    arr = np.asarray(pts, dtype=float)
    ax.plot(arr[:, 0], arr[:, 1], color="#0f172a", lw=lw + 1.1, zorder=zorder)
    ax.plot(arr[:, 0], arr[:, 1], color=color, lw=lw, zorder=zorder + 0.1)
    for i in range(len(arr) - 1):
        p0, p1 = arr[i], arr[i + 1]
        v = p1 - p0
        d = np.hypot(v[0], v[1])
        if d < 1e-6:
            continue
        u = v / d
        n = np.array([-u[1], u[0]]) * tlen
        for s in np.arange(step * 0.5, d, step):
            c = p0 + u * s
            ax.plot([c[0] - n[0], c[0] + n[0]], [c[1] - n[1], c[1] + n[1]], color=color, lw=0.85, zorder=zorder + 0.2)


def main():
    ensure_data()
    f_sans, f_bold, f_serif = get_fonts()
    plt.rcParams["axes.unicode_minus"] = False

    lon0, lon1, lat0, lat1 = 18.0, 98.0, 6.0, 65.0
    img = load_crop(lon0, lon1, lat0, lat1)

    with open(os.path.join(CACHE_DIR, "coastline.geojson"), "r", encoding="utf-8") as f:
        coast = json.load(f)
    with open(os.path.join(CACHE_DIR, "rivers.geojson"), "r", encoding="utf-8") as f:
        rivers = json.load(f)
    with open(os.path.join(CACHE_DIR, "submarine_cables.json"), "r", encoding="utf-8") as f:
        cables = json.load(f)

    fig, ax = plt.subplots(figsize=(16.0, 11.6), dpi=160)
    fig.patch.set_facecolor("#0b111b")
    ax.set_facecolor("#0b111b")
    ax.imshow(img, extent=[lon0, lon1, lat0, lat1], origin="upper", aspect="auto")
    plot_geojson(ax, rivers, lon0, lon1, lat0, lat1, color="#3b82f6", lw=0.8, alpha=0.8)
    plot_geojson(ax, coast, lon0, lon1, lat0, lat1, color="#111923", lw=0.55, alpha=0.82)
    plot_geojson(ax, cables, lon0, lon1, lat0, lat1, color="#22d3ee", lw=0.8, alpha=0.6, zorder=4)

    lbl(ax, f_serif, 64.0, 14.0, "阿 拉 伯 海", color="#93c5fd", fs=10.0, ha="center", alpha=0.55)
    lbl(ax, f_serif, 88.5, 13.5, "孟 加 拉 湾", color="#93c5fd", fs=9.8, ha="center", alpha=0.55)

    # 1. 自然地貌轮廓多边形（全部采用贴合地形的有机多顶点边界）
    # 西俄去军事化缓冲带
    draw_poly(ax, [(27.5, 51.0), (39.0, 48.5), (50.2, 47.0), (54.8, 51.8), (58.2, 57.5), (58.6, 63.8), (33.0, 63.8), (28.0, 58.0)],
              "#c084fc", "#d8b4fe", 0.16, 1.1, ls="--")
    lbl(ax, f_serif, 41.0, 58.5, "西 俄 缓 冲 带", color="#e9d5ff", fs=9.6, ha="center")

    # 西西伯利亚大泥沼（鄂毕河—额尔齐斯河沼泽盆地自然轮廓）
    draw_poly(ax, [(61.5, 58.5), (66.0, 57.0), (76.0, 56.8), (85.5, 57.8), (88.0, 61.5), (84.0, 64.2), (69.0, 64.4), (61.2, 62.2)],
              "#38bdf8", "#7dd3fc", 0.16, 1.0, ls=":", hatch="..")
    lbl(ax, f_serif, 74.5, 61.0, "西 西 伯 利 亚 泥 沼", color="#bae6fd", fs=9.3, ha="center")

    # 北纬 46-52 度平坦草原机动走廊带
    draw_poly(ax, [(41.5, 48.2), (51.0, 46.8), (62.0, 46.5), (76.5, 46.2), (78.5, 50.8), (68.0, 52.5), (53.0, 52.4), (42.5, 51.2)],
              "#fb7185", "#fda4af", 0.14, 1.0, ls="--")
    lbl(ax, f_serif, 59.5, 49.6, "北 纬 50° 欧 亚 草 原 走 廊", color="#fecdd3", fs=9.1, ha="center")

    # 楚-萨雷苏巨型天然铀矿盆地
    draw_poly(ax, [(63.8, 43.8), (66.8, 42.4), (71.2, 43.0), (71.8, 45.6), (68.5, 46.7), (64.2, 45.8)], "#f59e0b", "#fbbf24", 0.35, 1.4)
    lbl(ax, f_bold, 67.6, 44.5, "楚-萨雷苏 [U]", color="#fef08a", fs=7.9, ha="center")

    # 扎格罗斯山墙（沿波斯湾北侧真实山脊弧线）
    draw_poly(ax, [(45.5, 36.2), (48.5, 33.0), (52.5, 29.2), (56.8, 27.8), (58.2, 29.8), (53.5, 33.5), (48.5, 37.2)],
              "#94a3b8", "#cbd5e1", 0.21, 1.0, hatch="\\\\")
    lbl(ax, f_serif, 52.2, 32.6, "扎格罗斯山墙", color="#e2e8f0", fs=8.5, ha="center")

    # 喜马拉雅—兴都库什—青藏南缘绝壁（真实弧形山系轮廓）
    hima_arc = [(68.5, 35.0), (73.5, 34.2), (78.0, 31.0), (84.0, 28.0), (91.5, 27.5), (95.5, 29.2), (94.5, 32.8), (85.0, 33.5), (76.5, 36.8), (70.5, 37.2)]
    draw_poly(ax, hima_arc, "#94a3b8", "#e2e8f0", 0.22, 1.1, hatch="//")
    lbl(ax, f_serif, 83.8, 31.4, "喜 马 拉 雅 — 青 藏 绝 壁", color="#f8fafc", fs=9.1, ha="center")

    # 海湾光储算力城邦与南亚沿海托管走廊
    draw_poly(ax, [(50.2, 24.2), (53.5, 23.4), (56.2, 24.8), (55.5, 26.4), (51.0, 26.2)], "#2dd4bf", "#5eead4", 0.34, 1.3)
    draw_poly(ax, [(72.3, 19.8), (74.8, 18.6), (77.8, 13.5), (80.5, 13.2), (79.5, 10.5), (75.2, 11.2), (73.2, 15.5)], "#2dd4bf", "#5eead4", 0.28, 1.2)

    # 后石油与枯萎病失序带（恒河平原、两河流域、尼罗河下游）
    draw_poly(ax, [(74.5, 28.8), (79.5, 24.2), (86.5, 22.6), (89.5, 24.0), (87.5, 26.8), (80.5, 28.8)], "#ef4444", "#f87171", 0.16, 0.9, ls=":")
    lbl(ax, f_sans, 82.2, 25.8, "恒河内陆失序带", color="#fca5a5", fs=7.6, ha="center")

    draw_poly(ax, [(29.6, 26.2), (32.4, 26.5), (32.2, 31.4), (29.8, 31.2)], "#ef4444", "#f87171", 0.16, 0.9, ls=":")
    draw_poly(ax, [(41.2, 35.2), (44.5, 31.0), (48.2, 30.2), (47.2, 33.2), (43.5, 36.5)], "#ef4444", "#f87171", 0.16, 0.9, ls=":")

    # 2. 乌拉尔—伏尔加事实裂解线与东欧/地中海防线
    ax.plot([59.2, 58.6, 55.2, 51.2, 50.0], [64.5, 56.0, 51.5, 49.0, 46.2], color="#fef08a", lw=2.6, ls="-.", zorder=9)
    lbl(ax, f_bold, 58.0, 58.8, "乌拉尔—伏尔加线", color="#fef08a", fs=7.9, ha="left", dx=0.8)

    ax.plot([21.5, 24.5, 26.8], [55.5, 50.5, 45.2], color="#f43f5e", lw=2.2, ls="-", zorder=9)
    lbl(ax, f_bold, 22.8, 53.2, "东欧防线", color="#fda4af", fs=7.7, ha="right", dx=-0.7)

    ax.plot([19.0, 25.5, 31.0], [36.0, 34.8, 33.5], color="#f43f5e", lw=2.0, ls="--", zorder=9)
    lbl(ax, f_sans, 24.5, 33.6, "东地中海防线", color="#fda4af", fs=7.4, ha="center")

    # 3. 宽轨与内陆铁路网
    draw_railway(ax, [(97.5, 40.0), (87.6, 43.8), (82.6, 45.2), (76.9, 43.2), (67.8, 44.8)], color="#fde047", lw=1.8, step=1.5)
    draw_railway(ax, [(82.6, 45.2), (80.0, 49.5), (82.9, 55.0), (60.6, 56.8)], color="#fde047", lw=1.5, step=1.6)
    draw_railway(ax, [(71.4, 51.2), (67.8, 44.8), (69.2, 41.3)], color="#fde047", lw=1.4, step=1.6)

    for cx, cy in [(32.5, 29.9), (43.3, 12.6)]:
        ax.add_patch(Circle((cx, cy), 1.7, fc="#ef444438", ec="#ef4444", lw=1.3, ls="--", zorder=11))

    # 4. 极简术语标点（曼德海峡向右上移入亚丁湾，彻底避开左下角图例框！）
    pts = [
        (21.0, 52.2, "华沙", "o", "#93c5fd", 4.5, -0.7, 0.5, "right"),
        (23.0, 54.1, "苏瓦乌基", "s", "#fda4af", 5.0, 0.8, 0.7, "left"),
        (30.5, 50.4, "基辅", "o", "#e9d5ff", 4.6, 0.8, 0.4, "left"),
        (37.6, 55.7, "莫斯科", "o", "#e9d5ff", 5.2, -0.8, 0.7, "right"),
        (30.3, 59.9, "圣彼得堡", "o", "#e9d5ff", 4.8, 0.8, 0.5, "left"),
        (44.5, 48.7, "伏尔加格勒", "D", "#fda4af", 5.4, -0.8, -0.8, "right"),
        (55.1, 51.8, "奥伦堡缺口", "D", "#fef08a", 6.0, -0.8, 1.0, "right"),
        (60.6, 56.8, "叶卡捷琳堡", "o", "#fef08a", 4.8, 0.8, 0.4, "left"),
        (82.9, 55.0, "新西伯利亚", "D", "#facc15", 5.6, 0.9, 0.5, "left"),
        (71.4, 51.2, "阿斯塔纳", "o", "#facc15", 5.0, 0.8, 0.5, "left"),
        (69.2, 41.3, "塔什干", "o", "#facc15", 4.8, 0.8, -0.5, "left"),
        (49.9, 40.4, "巴库", "o", "#cbd5e1", 4.5, -0.8, 0.4, "right"),
        (82.6, 45.2, "阿拉山口", "P", "#fde047", 6.8, 0.9, 0.8, "left"),
        (80.4, 44.2, "霍尔果斯", "P", "#fde047", 5.8, 0.9, -0.8, "left"),
        (32.5, 29.9, "苏伊士", "X", "#ef4444", 6.6, 0.9, 0.7, "left"),
        (31.2, 30.0, "开罗", "o", "#fca5a5", 4.6, -0.8, -0.8, "right"),
        (44.4, 33.3, "巴格达", "o", "#fca5a5", 4.6, -0.8, 0.5, "right"),
        (51.4, 35.7, "德黑兰", "o", "#cbd5e1", 4.8, 0.8, 0.5, "left"),
        (69.2, 34.5, "喀布尔", "o", "#cbd5e1", 4.5, -0.8, 0.5, "right"),
        (56.3, 27.1, "霍尔木兹", "o", "#94a3b8", 4.6, 0.8, 0.5, "left"),
        (54.4, 24.5, "阿布扎比/迪拜", "s", "#2dd4bf", 5.6, 0.9, -0.9, "left"),
        (51.5, 25.3, "多哈", "s", "#2dd4bf", 4.8, -0.7, -0.8, "right"),
        (43.3, 12.6, "曼德海峡", "X", "#ef4444", 6.8, 1.4, 1.2, "left"),
        (43.1, 11.6, "吉布提", "^", "#60a5fa", 5.2, 1.4, -0.8, "left"),
        (67.0, 24.9, "卡拉奇", "o", "#fca5a5", 4.6, -0.8, -0.7, "right"),
        (77.2, 28.6, "新德里", "o", "#fca5a5", 5.0, -0.8, 0.6, "right"),
        (72.8, 19.0, "孟买", "s", "#2dd4bf", 5.6, -0.9, 0.3, "right"),
        (77.6, 13.0, "班加罗尔", "s", "#2dd4bf", 5.2, -0.9, -0.3, "right"),
        (80.3, 13.1, "钦奈", "s", "#2dd4bf", 5.2, 0.9, -0.2, "left"),
        (96.2, 16.8, "仰光", "o", "#fde047", 4.8, -0.8, -0.7, "right"),
    ]
    for x, y, txt, mk, col, ms, dx, dy, ha in pts:
        pt_lbl(ax, f_bold, x, y, txt, marker=mk, mcol=col, ms=ms, tcol="#f8fafc", fs=7.5, dx=dx, dy=dy, ha=ha)

    ax.set_xlim(lon0, lon1)
    ax.set_ylim(lat0, lat1)
    xticks = np.arange(20, 99, 10)
    yticks = np.arange(10, 66, 10)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xticklabels([f"{x}°E" for x in xticks], fontproperties=f_sans, fontsize=8.2, color="#cbd5e1")
    ax.set_yticklabels([f"{y}°N" for y in yticks], fontproperties=f_sans, fontsize=8.2, color="#cbd5e1")
    ax.grid(True, linestyle=":", linewidth=0.55, alpha=0.35, color="#cbd5e1")
    for sp in ax.spines.values():
        sp.set_edgecolor("#94a3b8")
        sp.set_linewidth(1.1)

    ax.set_title("欧亚中间带地缘格局图：乌拉尔裂解断层、北纬50度草原走廊、红海海沟与南亚分化", fontproperties=f_serif, fontsize=13.8, color="#f8fafc", pad=10)

    legs = [
        Line2D([0], [0], color="#fef08a", lw=2.4, ls="-.", label="乌拉尔—伏尔加事实裂解线"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#c084fc", alpha=0.55, markersize=8, lw=0, label="西俄军控缓冲带"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#fb7185", alpha=0.55, markersize=8, lw=0, label="北纬46°–52°平坦草原机动走廊"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#f59e0b", alpha=0.75, markersize=8, lw=0, label="楚-萨雷苏天然铀矿带 [U]"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#2dd4bf", alpha=0.75, markersize=8, lw=0, label="海湾光储城邦 / 南亚沿海托管飞地"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#94a3b8", alpha=0.6, markersize=8, lw=0, label="高山绝壁与北方泥沼（重装禁区）"),
        Line2D([0], [0], color="#fde047", lw=1.8, label="内陆欧亚宽轨与阿拉山口能源干线"),
        Line2D([0], [0], color="#22d3ee", lw=1.6, label="红海—印度洋跨洲主干海缆束"),
    ]
    # 图例置于左下非洲内陆苏丹—刚果边缘空白处，完全不碰曼德海峡（43°E, 12.6°N）
    lg = ax.legend(handles=legs, loc="lower left", ncol=1, prop=f_sans, fontsize=7.8,
                   framealpha=0.92, facecolor="#0b111b", edgecolor="#475569", labelcolor="#f1f5f9")
    lg.set_zorder(25)
    fig.tight_layout()

    out_path = os.path.join(OUT_DIR, "亚欧腹地裂解、草原走廊与咽喉地形图.png")
    tmp = out_path + ".tmp.png"
    fig.savefig(tmp, facecolor=fig.get_facecolor())
    plt.close(fig)
    im = Image.open(tmp).convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
    im.save(out_path, format="PNG", optimize=True)
    os.remove(tmp)
    print("欧亚中间带地缘图（Round 2）绘制完成。")


if __name__ == "__main__":
    main()
