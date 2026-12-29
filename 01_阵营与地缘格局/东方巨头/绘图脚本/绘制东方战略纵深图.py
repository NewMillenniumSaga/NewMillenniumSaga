#!/usr/bin/env python3
"""
绘制《01_阵营与地缘格局/东方巨头》附图：
- 地图/中国与内陆欧亚新三线纵深、能源走廊与战略西迁图.png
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
from matplotlib.patches import Polygon, FancyArrowPatch, Rectangle, Ellipse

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


def pt_lbl(ax, font, x, y, text, marker="o", mcol="#facc15", ms=5.5, tcol="#f8fafc", fs=7.5, dx=0.8, dy=0.0, ha="left", zorder=15):
    ax.plot(x, y, marker=marker, color=mcol, markersize=ms, markeredgecolor="#111827", markeredgewidth=0.85, zorder=zorder)
    if text:
        lbl(ax, font, x, y, text, color=tcol, fs=fs, dx=dx, dy=dy, ha=ha, zorder=zorder + 1)


def draw_poly(ax, coords, fc, ec, alpha_f=0.24, lw=1.3, ls="-", hatch=None, zorder=5):
    pts = np.asarray(coords, dtype=float)
    p = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, lw=lw, ls=ls, hatch=hatch, zorder=zorder)
    p.set_alpha(alpha_f)
    ax.add_patch(p)
    ring = np.vstack([pts, pts[0]])
    ax.plot(ring[:, 0], ring[:, 1], color=ec, lw=lw, ls=ls, alpha=0.9, zorder=zorder + 0.2)


def draw_railway(ax, pts, color="#fde047", lw=1.7, step=1.4, tlen=0.4, zorder=8):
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


def draw_broad_arrow(ax, p0, p1, col="#fb923c", rad=0.15, tw=2.3, hw=7.0, zorder=11):
    arr = FancyArrowPatch(
        p0, p1, connectionstyle=f"arc3,rad={rad}",
        arrowstyle=f"Simple,tail_width={tw},head_width={hw},head_length=7.0",
        facecolor=col, edgecolor="#0f172a", linewidth=0.85, alpha=0.88, zorder=zorder,
    )
    ax.add_patch(arr)


def draw_crenellated(ax, pts, col="#f97316", lw=2.2, zorder=10):
    arr = np.asarray(pts, dtype=float)
    ax.plot(arr[:, 0], arr[:, 1], color=col, lw=lw, zorder=zorder)
    for i in range(len(arr) - 1):
        p0, p1 = arr[i], arr[i + 1]
        v = p1 - p0
        d = np.hypot(v[0], v[1])
        u = v / d
        n = np.array([-u[1], u[0]]) * 0.42
        for s in np.arange(0.6, d, 1.15):
            c = p0 + u * s
            ax.add_patch(Polygon([c - u * 0.28, c + u * 0.28, c + u * 0.28 + n, c - u * 0.28 + n],
                                 closed=True, fc=col, ec="#111", lw=0.4, zorder=zorder + 0.1))


def draw_corps_box(ax, font, x, y, title, col="#facc15"):
    w, h = 2.6, 1.3
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc="#422006e8", ec=col, lw=1.2, zorder=14))
    ax.add_patch(Ellipse((x, y), w * 0.6, h * 0.52, fc="none", ec=col, lw=0.9, zorder=14.1))
    lbl(ax, font, x, y + h / 2 + 0.55, title, color=col, fs=7.0, ha="center", lw=2.0, zorder=15)


def main():
    ensure_data()
    f_sans, f_bold, f_serif = get_fonts()
    plt.rcParams["axes.unicode_minus"] = False

    lon0, lon1, lat0, lat1 = 63.0, 142.0, 11.0, 57.0
    img = load_crop(lon0, lon1, lat0, lat1)

    with open(os.path.join(CACHE_DIR, "coastline.geojson"), "r", encoding="utf-8") as f:
        coast = json.load(f)
    with open(os.path.join(CACHE_DIR, "rivers.geojson"), "r", encoding="utf-8") as f:
        rivers = json.load(f)

    fig, ax = plt.subplots(figsize=(16.2, 11.2), dpi=160)
    fig.patch.set_facecolor("#0b111b")
    ax.set_facecolor("#0b111b")
    ax.imshow(img, extent=[lon0, lon1, lat0, lat1], origin="upper", aspect="auto")
    plot_geojson(ax, rivers, lon0, lon1, lat0, lat1, color="#3b82f6", lw=0.8, alpha=0.8)
    plot_geojson(ax, coast, lon0, lon1, lat0, lat1, color="#111923", lw=0.55, alpha=0.82)

    lbl(ax, f_serif, 87.5, 32.8, "青  藏  高  原", color="#e2e8f0", fs=10.5, ha="center", alpha=0.65)
    lbl(ax, f_serif, 114.8, 14.8, "南 海 深 海 盆", color="#7dd3fc", fs=9.2, ha="center", alpha=0.82)
    lbl(ax, f_serif, 134.0, 21.5, "菲  律  宾  海", color="#93c5fd", fs=10.0, ha="center", alpha=0.55)
    lbl(ax, f_serif, 104.0, 46.8, "蒙 古 高 原", color="#cbd5e1", fs=9.2, ha="center", alpha=0.6)

    # 1. 新三线核心深潜腹地（贴合四川盆地—秦巴—云贵高原及河西走廊自然边界）
    s3_main = [(101.2, 34.5), (105.5, 35.5), (109.8, 34.6), (110.5, 31.0), (109.2, 25.5), (105.5, 23.8), (100.8, 24.5), (99.8, 29.5)]
    s3_hexi = [(93.2, 41.2), (97.5, 40.8), (103.5, 38.0), (104.2, 36.0), (101.0, 36.2), (95.5, 38.5), (92.6, 39.5)]
    draw_poly(ax, s3_main, "#facc15", "#fde047", 0.23, 1.5, hatch="//")
    draw_poly(ax, s3_hexi, "#facc15", "#fde047", 0.25, 1.5, hatch="//")
    lbl(ax, f_serif, 103.6, 28.5, "新三线深潜腹地", color="#fef08a", fs=9.2, ha="center")

    # 2. 东部沿海自动化留守工业带
    draw_poly(ax, [(117.5, 39.6), (122.6, 37.5), (122.3, 29.8), (119.5, 30.2), (117.2, 35.5)], "#38bdf8", "#7dd3fc", 0.19, 1.1, ls="--")
    draw_poly(ax, [(112.2, 21.6), (115.0, 22.7), (114.4, 23.8), (111.9, 22.6)], "#38bdf8", "#7dd3fc", 0.19, 1.1, ls="--")

    # 3. 楚-萨雷苏天然铀矿盆地与戈壁叠层光储带（自然轮廓）
    draw_poly(ax, [(63.8, 43.8), (66.8, 42.5), (71.2, 43.2), (71.8, 45.8), (68.5, 46.8), (64.2, 46.0)], "#f59e0b", "#fbbf24", 0.34, 1.3)
    lbl(ax, f_bold, 67.8, 47.8, "楚-萨雷苏 [U]", color="#fbbf24", fs=8.0, ha="center")

    draw_poly(ax, [(87.5, 41.2), (90.5, 40.2), (94.2, 40.8), (93.8, 42.8), (89.5, 43.0)], "#34d399", "#6ee7b7", 0.24, 1.0)
    lbl(ax, f_sans, 92.2, 43.9, "哈密光储基地", color="#6ee7b7", fs=7.4, ha="center")

    # 4. 南海深海盆潜航器堡垒与浙闽筑垒海岸、三八线防线
    draw_poly(ax, [(110.2, 13.5), (116.5, 13.0), (119.4, 15.5), (119.2, 19.5), (114.0, 19.6), (110.2, 18.0)], "#06b6d4", "#22d3ee", 0.17, 1.2, ls="--")
    draw_crenellated(ax, [(121.4, 29.2), (120.4, 27.2), (119.2, 25.2), (117.0, 23.4)], col="#f97316", lw=2.3)
    lbl(ax, f_bold, 120.8, 25.6, "浙闽反舰筑垒带", color="#fdba74", fs=7.6, ha="left")
    ax.plot([126.0, 128.9], [37.9, 38.5], color="#fb7185", lw=2.2, zorder=10)

    # 5. 内陆欧亚宽轨/泛亚重载铁路
    rail_lines = [
        [(121.4, 31.2), (118.8, 32.1), (113.6, 34.7), (108.9, 34.3), (103.8, 36.0), (98.5, 39.7), (87.6, 43.8), (82.6, 45.2), (76.9, 43.2), (67.8, 44.8)],
        [(82.6, 45.2), (80.0, 49.5), (82.9, 55.0), (104.3, 52.3), (127.5, 50.2), (131.9, 43.1)],
        [(71.4, 51.2), (67.8, 44.8), (69.2, 41.3)],
        [(108.9, 34.3), (104.1, 30.6), (106.6, 26.6), (102.7, 25.0), (100.8, 16.0), (100.5, 13.8)],
        [(116.4, 39.9), (113.5, 37.8), (108.9, 34.3)],
        [(116.4, 39.9), (123.4, 41.8), (125.7, 39.0)],
        [(104.1, 30.6), (114.3, 30.6), (118.2, 30.1)],
    ]
    for rl in rail_lines:
        draw_railway(ax, rl, color="#fde047", lw=1.6, step=1.4, tlen=0.38)

    # 6. “燧人”装甲晶体密钥押运干线
    for sr in [
        [(113.5, 37.8), (108.9, 34.3), (98.5, 39.7), (93.0, 40.5)],
        [(108.9, 34.3), (104.7, 31.5), (106.6, 26.6)],
        [(108.9, 34.3), (114.3, 30.6), (118.2, 30.1)],
    ]:
        xs, ys = zip(*sr)
        ax.plot(xs, ys, color="#ef4444", lw=2.0, ls=":", zorder=9.5)

    # 7. 2059年后战略西迁宽箭头
    draw_broad_arrow(ax, (120.5, 31.8), (106.2, 30.9), col="#fb923c", rad=0.14)
    draw_broad_arrow(ax, (119.0, 36.8), (100.2, 39.2), col="#fb923c", rad=-0.15)
    draw_broad_arrow(ax, (113.5, 23.2), (107.2, 26.3), col="#fb923c", rad=0.15)

    # 8. 战区重装预备兵团番号框
    draw_corps_box(ax, f_bold, 76.5, 48.2, "西部联防集群")
    draw_corps_box(ax, f_bold, 115.2, 33.4, "中原预备集群")

    # 9. 第一岛链外部参考线
    ax.plot([130.2, 127.8, 122.2, 121.0], [32.5, 26.5, 21.0, 15.0], color="#c084fc", lw=1.8, ls="--", zorder=8)
    lbl(ax, f_sans, 128.8, 25.5, "第一岛链封锁线", color="#e9d5ff", fs=7.4, ha="left")

    # 10. 极简术语标点（零重叠）
    hubs = [
        (98.5, 39.7, "祁连枢纽", "h", "#facc15", 7.6, -0.5, 1.3, "center"),
        (103.8, 36.0, "兰州", "o", "#fde047", 4.6, -0.8, -0.7, "right"),
        (108.9, 34.3, "西安", "o", "#fde047", 4.8, 0.8, 0.6, "left"),
        (107.6, 33.8, "秦岭(“建木”)", "h", "#facc15", 6.8, -0.9, 0.7, "right"),
        (104.4, 31.2, "绵阳—成都", "D", "#facc15", 6.2, -0.9, 0.6, "right"),
        (106.6, 29.6, "重庆", "D", "#facc15", 5.8, 0.8, -0.4, "left"),
        (106.6, 26.6, "贵安", "D", "#facc15", 5.8, 0.8, -0.6, "left"),
        (114.3, 30.6, "武汉", "o", "#fde047", 4.8, 0.7, 0.6, "left"),
        (116.4, 39.9, "北京", "o", "#fde047", 5.0, 0.8, 0.6, "left"),
        (113.5, 37.8, "太行", "D", "#facc15", 6.2, -0.9, 0.6, "right"),
        (118.2, 30.1, "皖南深隧", "h", "#fbbf24", 6.2, -0.8, -0.9, "right"),
        (89.5, 38.2, "阿尔金微震阵", "^", "#34d399", 5.8, 0.0, -1.2, "center"),
        (87.6, 43.8, "乌鲁木齐", "o", "#fde047", 4.8, -0.9, -0.8, "right"),
        (82.6, 45.2, "阿拉山口", "P", "#fde047", 6.8, 0.8, 0.9, "left"),
        (80.4, 44.2, "霍尔果斯", "P", "#fde047", 5.8, -0.9, -0.8, "right"),
        (71.4, 51.2, "阿斯塔纳", "o", "#fde047", 5.0, -0.8, 0.8, "right"),
        (69.2, 41.3, "塔什干", "o", "#fde047", 4.6, 0.8, -0.5, "left"),
        (109.5, 18.2, "三亚/榆林", "^", "#22d3ee", 6.5, -0.9, -0.9, "right"),
        (110.4, 21.2, "湛江", "^", "#22d3ee", 5.0, -0.9, 0.4, "right"),
        (121.2, 38.8, "旅顺", "^", "#22d3ee", 5.0, -0.8, 0.6, "right"),
        (121.4, 31.2, "上海", "o", "#7dd3fc", 4.8, 0.9, 0.3, "left"),
        (120.4, 36.1, "青岛", "o", "#7dd3fc", 4.8, 0.9, 0.2, "left"),
        (114.1, 22.5, "深圳/广州", "o", "#7dd3fc", 4.8, 0.9, -0.5, "left"),
        (125.7, 39.0, "平壤", "s", "#cbd5e1", 5.0, 0.9, 0.5, "left"),
        (82.9, 55.0, "新西伯利亚", "o", "#fde047", 5.0, 0.9, 0.5, "left"),
        (104.3, 52.3, "伊尔库茨克", "o", "#fde047", 4.8, 0.9, 0.5, "left"),
        (131.9, 43.1, "海参崴", "^", "#fde047", 5.4, 0.9, 0.4, "left"),
        (102.7, 25.0, "昆明", "o", "#fde047", 4.6, -0.9, -0.4, "right"),
        (100.5, 13.8, "曼谷", "o", "#fde047", 4.8, 0.9, -0.3, "left"),
        (121.4, 20.2, "巴士海峡", "X", "#22d3ee", 6.0, 1.0, -0.3, "left"),
    ]
    for x, y, txt, mk, col, ms, dx, dy, ha in hubs:
        pt_lbl(ax, f_bold, x, y, txt, marker=mk, mcol=col, ms=ms, tcol="#f8fafc", fs=7.5, dx=dx, dy=dy, ha=ha)

    ax.set_xlim(lon0, lon1)
    ax.set_ylim(lat0, lat1)
    xticks = np.arange(70, 141, 10)
    yticks = np.arange(15, 56, 10)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xticklabels([f"{x}°E" for x in xticks], fontproperties=f_sans, fontsize=8.2, color="#cbd5e1")
    ax.set_yticklabels([f"{y}°N" for y in yticks], fontproperties=f_sans, fontsize=8.2, color="#cbd5e1")
    ax.grid(True, linestyle=":", linewidth=0.55, alpha=0.35, color="#cbd5e1")
    for sp in ax.spines.values():
        sp.set_edgecolor("#94a3b8")
        sp.set_linewidth(1.1)

    ax.set_title("中国与内陆欧亚战略纵深图：“新三线”深潜集群、2059战略西迁、“燧人”押运网与陆海防线", fontproperties=f_serif, fontsize=13.8, color="#f8fafc", pad=10)

    legs = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#facc15", alpha=0.65, markersize=8, lw=0, label="“新三线”深潜算力与地下重工腹地"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#38bdf8", alpha=0.55, markersize=8, lw=0, label="沿海自动化留守工业带"),
        Line2D([0], [0], marker="h", color="w", markerfacecolor="#facc15", markeredgecolor="#111", markersize=8, lw=0, label="深层算力枢纽 / “建木”与皖南深隧"),
        Line2D([0], [0], color="#fb923c", lw=3.0, label="2059年后人口、母机与白盒档案西迁方向"),
        Line2D([0], [0], color="#ef4444", lw=2.0, ls=":", label="“燧人”碎形子晶体密钥押运干线"),
        Line2D([0], [0], color="#fde047", lw=1.8, label="内陆欧亚宽轨 / 泛亚重载铁路与深埋陆缆"),
        Line2D([0], [0], color="#f97316", lw=2.3, label="浙闽花岗岩海岸地下反舰导弹筑垒带"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#22d3ee", markeredgecolor="#111", markersize=7, lw=0, label="南海深海盆潜航器洞库与巴士突破口"),
    ]
    lg = ax.legend(handles=legs, loc="lower left", ncol=2, prop=f_sans, fontsize=7.9,
                   framealpha=0.92, facecolor="#0b111b", edgecolor="#475569", labelcolor="#f1f5f9")
    lg.set_zorder(25)
    fig.tight_layout()

    out_path = os.path.join(OUT_DIR, "中国与内陆欧亚新三线纵深、能源走廊与战略西迁图.png")
    tmp = out_path + ".tmp.png"
    fig.savefig(tmp, facecolor=fig.get_facecolor())
    plt.close(fig)
    im = Image.open(tmp).convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
    im.save(out_path, format="PNG", optimize=True)
    os.remove(tmp)
    print("东方战略纵深图（Round 2）绘制完成。")


if __name__ == "__main__":
    main()
