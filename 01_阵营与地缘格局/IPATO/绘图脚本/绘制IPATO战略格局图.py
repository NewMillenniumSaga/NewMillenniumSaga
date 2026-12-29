#!/usr/bin/env python3
"""
绘制《01_阵营与地缘格局/IPATO》附图（以北美为中心的跨太平洋—跨大西洋连续投影视图）：
- 地图/IPATO三大核心板块、跨洋防线与北美战略中枢图.png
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
from matplotlib.patches import Polygon, Rectangle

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


def load_shifted_composite(lon_start=110.0, lon_end=394.0, lat_min=-48.0, lat_max=79.5):
    npy_cache = os.path.join(CACHE_DIR, "museum_comp_50m.npy")
    if os.path.exists(npy_cache):
        comp = np.load(npy_cache, mmap_mode="r")
    else:
        hyp = np.array(Image.open(os.path.join(CACHE_DIR, "HYP_50M_SR_W.tif"))).astype(np.float32)
        ob = np.array(Image.open(os.path.join(CACHE_DIR, "OB_50M", "OB_50M.tif"))).astype(np.float32)
        water_mask = ((hyp[:, :, 2] - hyp[:, :, 0]) > 35) & (hyp[:, :, 1] > 175)
        comp = hyp.copy()
        comp[~water_mask] = np.clip(comp[~water_mask] * 0.78 + np.array([18.0, 20.0, 22.0]), 0, 232)
        comp[water_mask] = np.clip((0.18 * hyp[water_mask] + 0.82 * ob[water_mask]) * np.array([0.58, 0.68, 0.82]) + np.array([8.0, 14.0, 26.0]), 0, 255)
        comp = comp.astype(np.uint8)
        np.save(npy_cache, comp)

    comp2 = np.concatenate([comp, comp], axis=1)
    h, w2, _ = comp2.shape
    x0 = int((lon_start + 180.0) / 720.0 * w2)
    x1 = int((lon_end + 180.0) / 720.0 * w2)
    y0 = int((90.0 - lat_max) / 180.0 * h)
    y1 = int((90.0 - lat_min) / 180.0 * h)
    return comp2[y0:y1, x0:x1], [lon_start, lon_end, lat_min, lat_max]


def slon(lon):
    arr = np.asarray(lon, dtype=float)
    return np.where(arr < 105.0, arr + 360.0, arr)


def plot_shifted_geojson(ax, fc, x_min, x_max, lat_min, lat_max, color, lw, alpha=0.7, zorder=3):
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
            pts = np.asarray(line, dtype=float)
            if pts.ndim != 2 or len(pts) < 2:
                continue
            xs = slon(pts[:, 0])
            ys = pts[:, 1]
            if xs.max() < x_min or xs.min() > x_max or ys.max() < lat_min or ys.min() > lat_max:
                continue
            jumps = np.where(np.abs(np.diff(xs)) > 60)[0]
            if len(jumps) == 0:
                ax.plot(xs, ys, color=color, lw=lw, alpha=alpha, zorder=zorder)
            else:
                st = 0
                for j in jumps:
                    ax.plot(xs[st:j + 1], ys[st:j + 1], color=color, lw=lw, alpha=alpha, zorder=zorder)
                    st = j + 1
                ax.plot(xs[st:], ys[st:], color=color, lw=lw, alpha=alpha, zorder=zorder)


def lbl(ax, font, x, y, text, color="#f8fafc", fs=7.7, dx=0.0, dy=0.0, ha="left", va="center", lw=2.3, alpha=1.0, zorder=16):
    t = ax.text(x + dx, y + dy, text, fontproperties=font, fontsize=fs, color=color, ha=ha, va=va, alpha=alpha, zorder=zorder)
    t.set_path_effects([pe.withStroke(linewidth=lw, foreground="#090e16")])
    return t


def pt_lbl(ax, font, lon, lat, text, marker="o", mcol="#e879f9", ms=5.4, tcol="#f8fafc", fs=7.5, dx=1.5, dy=0.0, ha="left", zorder=15):
    x = float(slon(lon))
    ax.plot(x, lat, marker=marker, color=mcol, markersize=ms, markeredgecolor="#111827", markeredgewidth=0.85, zorder=zorder)
    if text:
        lbl(ax, font, x, lat, text, color=tcol, fs=fs, dx=dx, dy=dy, ha=ha, zorder=zorder + 1)


def draw_zone(ax, lons_lats, fc, ec, alpha_f=0.20, lw=1.3, ls="-", hatch=None, zorder=5):
    pts = np.array([(float(slon(lo)), la) for lo, la in lons_lats])
    p = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, lw=lw, ls=ls, hatch=hatch, zorder=zorder)
    p.set_alpha(alpha_f)
    ax.add_patch(p)
    ring = np.vstack([pts, pts[0]])
    ax.plot(ring[:, 0], ring[:, 1], color=ec, lw=lw, ls=ls, alpha=0.88, zorder=zorder + 0.2)


def draw_railway(ax, lons_lats, color="#cbd5e1", lw=1.4, step=2.5, tlen=0.6, zorder=7):
    arr = np.array([(float(slon(lo)), la) for lo, la in lons_lats])
    ax.plot(arr[:, 0], arr[:, 1], color="#0f172a", lw=lw + 1.0, zorder=zorder)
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
            ax.plot([c[0] - n[0], c[0] + n[0]], [c[1] - n[1], c[1] + n[1]], color=color, lw=0.8, zorder=zorder + 0.2)


def draw_barbed(ax, lons_lats, color="#f43f5e", lw=2.0, spacing=2.2, barb=1.0, zorder=10):
    arr = np.array([(float(slon(lo)), la) for lo, la in lons_lats])
    ax.plot(arr[:, 0], arr[:, 1], color=color, lw=lw, zorder=zorder)
    for i in range(len(arr) - 1):
        p0, p1 = arr[i], arr[i + 1]
        v = p1 - p0
        d = np.hypot(v[0], v[1])
        if d < 1e-6:
            continue
        u = v / d
        n = np.array([-u[1], u[0]]) * barb
        for s in np.arange(spacing * 0.5, d, spacing):
            c = p0 + u * s
            ax.add_patch(Polygon([c - u * 0.45, c + u * 0.45, c + n], closed=True, fc=color, ec=color, lw=0.4, zorder=zorder + 0.1))


def draw_fleet_box(ax, font, lon, lat, title, col="#60a5fa"):
    x = float(slon(lon))
    w, h = 5.8, 3.1
    rect = Rectangle((x - w / 2, lat - h / 2), w, h, fc="#0f172ae8", ec=col, lw=1.2, zorder=14)
    ax.add_patch(rect)
    ax.plot([x - w / 2, x + w / 2], [lat - h / 2, lat + h / 2], color=col, lw=0.75, alpha=0.85, zorder=14.1)
    ax.plot([x - w / 2, x + w / 2], [lat + h / 2, lat - h / 2], color=col, lw=0.75, alpha=0.85, zorder=14.1)
    lbl(ax, font, x, lat + h / 2 + 1.1, title, color=col, fs=7.2, ha="center", lw=2.0, zorder=15)


def main():
    ensure_data()
    f_sans, f_bold, f_serif = get_fonts()
    plt.rcParams["axes.unicode_minus"] = False

    x0, x1, y0, y1 = 110.0, 393.0, -47.0, 79.5
    img, ext = load_shifted_composite(x0, x1, y0, y1)

    with open(os.path.join(CACHE_DIR, "coastline.geojson"), "r", encoding="utf-8") as f:
        coast = json.load(f)
    with open(os.path.join(CACHE_DIR, "rivers.geojson"), "r", encoding="utf-8") as f:
        rivers = json.load(f)
    with open(os.path.join(CACHE_DIR, "submarine_cables.json"), "r", encoding="utf-8") as f:
        cables = json.load(f)

    fig, ax = plt.subplots(figsize=(18.2, 9.6), dpi=160)
    fig.patch.set_facecolor("#0b111b")
    ax.set_facecolor("#0b111b")
    ax.imshow(img, extent=ext, origin="upper", aspect="auto")
    plot_shifted_geojson(ax, rivers, x0, x1, y0, y1, color="#3b82f6", lw=0.45, alpha=0.6)
    plot_shifted_geojson(ax, coast, x0, x1, y0, y1, color="#111923", lw=0.48, alpha=0.82)
    plot_shifted_geojson(ax, cables, x0, x1, y0, y1, color="#22d3ee", lw=0.55, alpha=0.38, zorder=3.5)

    lbl(ax, f_serif, 188, 8, "太   平   洋", color="#93c5fd", fs=12.0, ha="center", alpha=0.55)
    lbl(ax, f_serif, 322, 24, "北  大  西  洋", color="#93c5fd", fs=11.0, ha="center", alpha=0.55)
    lbl(ax, f_serif, 330, -18, "南  大  西  洋", color="#93c5fd", fs=10.5, ha="center", alpha=0.5)

    # 1. 北美大陆安全核心（贴合真实海岸轮廓）
    na_poly = [
        (-166, 68), (-140, 70), (-95, 72), (-64, 64), (-55, 48), (-68, 43), (-76, 35),
        (-81, 25.5), (-97, 26), (-106, 31.5), (-117, 32.5), (-124, 42), (-128, 51), (-142, 60), (-162, 58)
    ]
    draw_zone(ax, na_poly, "#a855f7", "#d8b4fe", 0.17, 1.4)
    # 劳伦琴克拉通战略地盾
    draw_zone(ax, [(-94, 48), (-87, 46.8), (-78, 47.2), (-71.5, 50.5), (-73.5, 55.2), (-84, 56.2), (-93, 54)], "#e879f9", "#f5d0fe", 0.30, 1.4, hatch="//")
    lbl(ax, f_serif, float(slon(-92)), 62.5, "北 美 大 陆 核 心", color="#f3e8ff", fs=10.0, ha="center")

    # 2. 西欧核心（自然海岸轮廓，字标移至比斯开湾/法国西部避开布鲁塞尔）
    eu_poly = [(-9.5, 37.5), (3, 37.5), (15, 38), (18, 45), (22, 54), (19, 66), (8, 63), (-6, 59), (-10, 51)]
    draw_zone(ax, eu_poly, "#38bdf8", "#7dd3fc", 0.21, 1.4)
    lbl(ax, f_serif, float(slon(8.5)), 58.8, "西 欧 核 心", color="#e0f2fe", fs=9.4, ha="center")

    # 3. 西太岛链与澳新资源造船核心
    draw_zone(ax, [(126.5, 33), (131, 31), (141, 34.5), (145.5, 44.5), (140, 44), (135, 36), (128, 37.5)], "#2dd4bf", "#5eead4", 0.25, 1.3)
    au_poly = [(114, -22), (122, -17), (131, -12), (142, -11.5), (153, -26), (150, -37.5), (138, -35.5), (128, -32), (115, -34.5)]
    draw_zone(ax, au_poly, "#2dd4bf", "#5eead4", 0.20, 1.4)
    lbl(ax, f_serif, 134.5, -24.0, "澳 新 后 方 核 心", color="#ccfbf1", fs=9.5, ha="center")

    # 外围缓冲与飞地
    draw_zone(ax, [(-116, 32), (-105, 31.2), (-97.5, 25.8), (-101, 23.5), (-111, 24.5)], "#fbbf24", "#fde047", 0.18, 1.0, ls="--")
    lbl(ax, f_sans, float(slon(-106)), 27.5, "墨北缓冲带", color="#fef08a", fs=7.4, ha="center")

    draw_zone(ax, [(-69.5, -25.8), (-66.2, -26.5), (-65.2, -22.5), (-66.8, -19.5), (-69.2, -20.8)], "#34d399", "#6ee7b7", 0.35, 1.3)
    lbl(ax, f_bold, float(slon(-63.8)), -22.8, "安第斯锂三角 [Li]", color="#6ee7b7", fs=7.7, ha="left")

    # 北美与澳洲横贯重载铁路
    draw_railway(ax, [(-122.3, 47.6), (-104.0, 48.0), (-87.6, 41.8), (-74.0, 40.7)], color="#e9d5ff")
    draw_railway(ax, [(-118.2, 34.0), (-104.8, 38.7), (-90.0, 38.6), (-76.3, 36.9)], color="#e9d5ff")
    draw_railway(ax, [(115.8, -32.0), (136.9, -30.4), (151.2, -33.8)], color="#99f6e4")

    # 岛链、反潜锁链与跨洋航线
    chains = [
        [(142, 44), (152, 47), (165, 52), (-172, 52.5), (-155, 57)],
        [(131, 32), (127.8, 26.5), (122.0, 21.5), (121.0, 14.5)],
        [(140, 34), (142, 27), (144.8, 13.4), (146, -2), (152, -18)],
        [(-50, 65), (-23, 64), (-6, 58.5)],
        [(-162, 68.5), (-115, 69.5), (-72, 75), (-23, 64.5)],
    ]
    for ch in chains:
        pts = np.array([(float(slon(lo)), la) for lo, la in ch])
        ax.plot(pts[:, 0], pts[:, 1], color="#c084fc", lw=2.0, ls="--", zorder=8)

    sea_lanes = [
        [(152, -33), (175, -15), (-157.8, 21.3), (-122.5, 37.5)],
        [(115.7, -32), (130.8, -12.4), (144.8, 13.4), (139.7, 35.3)],
        [(-70.4, -23.6), (-80.0, 8.5), (-76.3, 36.9)],
        [(-74.0, 40.5), (-35.0, 48.0), (-5.0, 50.0)],
    ]
    for sl in sea_lanes:
        pts = np.array([(float(slon(lo)), la) for lo, la in sl])
        ax.plot(pts[:, 0], pts[:, 1], color="#60a5fa", lw=1.4, ls=":", alpha=0.88, zorder=7)

    # 军事化隔离防线
    draw_barbed(ax, [(-81.0, 8.4), (-75.5, 7.8)], color="#f43f5e", lw=2.2, spacing=1.6, barb=1.2)
    lbl(ax, f_bold, float(slon(-82.5)), 8.2, "达连隘口", color="#fda4af", fs=7.8, ha="right")

    draw_barbed(ax, [(-7.0, 35.8), (5.0, 37.5), (15.0, 36.8), (24.5, 35.5)], color="#f43f5e", lw=2.0, spacing=2.8, barb=1.1)
    lbl(ax, f_bold, float(slon(8.0)), 33.5, "直布罗陀—地中海防线", color="#fda4af", fs=7.6, ha="center")

    draw_barbed(ax, [(21.5, 55.0), (24.0, 51.0), (26.0, 45.5)], color="#f43f5e", lw=2.0, spacing=2.2, barb=-1.1)
    lbl(ax, f_bold, float(slon(24.5)), 55.8, "东欧防线", color="#fda4af", fs=7.6, ha="left")

    # 舰队部署牌号框
    draw_fleet_box(ax, f_bold, 135.5, 22.5, "西太联合舰队", "#2dd4bf")
    draw_fleet_box(ax, f_bold, -158.0, 26.5, "太平洋第三舰队", "#60a5fa")
    draw_fleet_box(ax, f_bold, -38.0, 53.0, "北大西洋护航群", "#60a5fa")

    # 极简城市、矿山与基地标点（彻底杜绝出界与遮挡）
    nodes = [
        (-82.5, 50.0, "苏必利尔深井", "h", "#f0abfc", 7.8, 0.0, 2.8, "center"),
        (-104.8, 38.7, "夏延山", "D", "#f0abfc", 6.0, -1.6, -2.0, "right"),
        (-101.3, 48.4, "迈诺特核井群", "v", "#fb7185", 6.0, -1.8, 1.8, "right"),
        (-106.5, 58.2, "阿萨巴斯卡 [U]", "s", "#f59e0b", 5.6, -1.8, 1.8, "right"),
        (-87.6, 41.8, "芝加哥", "o", "#e9d5ff", 4.4, -1.6, 1.3, "right"),
        (-77.0, 38.9, "华盛顿", "o", "#e9d5ff", 4.6, 2.0, 0.4, "left"),
        (-122.1, 37.4, "硅谷", "o", "#e879f9", 4.8, -1.8, -1.0, "right"),
        (-122.6, 47.7, "基萨普", "^", "#60a5fa", 5.6, -1.8, 1.2, "right"),
        (-76.3, 36.9, "诺福克", "^", "#60a5fa", 5.6, 1.8, -1.4, "left"),
        (-73.9, 40.5, "长岛", "X", "#fb923c", 6.0, 1.8, 1.2, "left"),
        (-124.0, 43.5, "俄勒冈", "X", "#fb923c", 5.8, -1.8, -0.4, "right"),
        (-157.8, 21.3, "珍珠港", "^", "#60a5fa", 5.4, 1.8, -1.0, "left"),
        (-68.7, 76.5, "图勒", "^", "#e879f9", 5.4, 1.8, -1.6, "left"),
        (-22.6, 64.0, "凯夫拉维克", "^", "#60a5fa", 5.2, -1.8, -1.8, "right"),
        (-5.6, 50.1, "康沃尔", "X", "#fb923c", 6.0, -1.8, -1.4, "right"),
        (-4.8, 56.0, "法斯兰", "^", "#60a5fa", 5.2, -1.8, 1.6, "right"),
        (-0.1, 51.5, "伦敦", "o", "#bae6fd", 4.4, -1.4, 1.4, "right"),
        (4.3, 50.8, "布鲁塞尔", "D", "#7dd3fc", 5.2, 1.8, 1.0, "left"),
        (8.5, 47.4, "苏黎世", "D", "#7dd3fc", 5.0, 1.8, -1.2, "left"),
        (139.7, 35.3, "横须贺/千仓", "^", "#2dd4bf", 5.6, 2.0, 1.0, "left"),
        (129.7, 33.1, "佐世保", "^", "#2dd4bf", 5.0, -1.6, -1.4, "right"),
        (129.0, 35.1, "釜山", "o", "#5eead4", 4.5, -1.5, 1.6, "right"),
        (127.8, 26.5, "冲绳", "^", "#2dd4bf", 5.4, -1.8, -1.2, "right"),
        (144.8, 13.4, "关岛", "^", "#2dd4bf", 5.8, 2.0, -0.4, "left"),
        (130.8, -12.4, "达尔文", "^", "#2dd4bf", 5.2, 1.8, 1.2, "left"),
        (118.5, -21.5, "皮尔巴拉 [Fe/Li]", "s", "#f59e0b", 5.6, 1.8, 1.4, "left"),
        (136.9, -30.4, "奥林匹克坝 [U]", "s", "#f59e0b", 5.6, 0.0, 2.4, "center"),
        (115.7, -32.2, "科克本湾", "^", "#2dd4bf", 5.6, 1.8, -1.0, "left"),
        (151.2, -33.8, "悉尼", "o", "#5eead4", 4.8, 1.8, -0.5, "left"),
        (-70.4, -23.6, "安托法加斯塔", "o", "#34d399", 4.8, -1.8, -1.0, "right"),
    ]
    for lo, la, txt, mk, col, ms, dx, dy, ha in nodes:
        pt_lbl(ax, f_bold, lo, la, txt, marker=mk, mcol=col, ms=ms, tcol="#f8fafc", fs=7.4, dx=dx, dy=dy, ha=ha)

    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    xticks = [120, 150, 180, 210, 240, 270, 300, 330, 360, 390]
    xtlabels = ["120°E", "150°E", "180°", "150°W", "120°W", "90°W", "60°W", "30°W", "0°", "30°E"]
    yticks = [-45, -30, -15, 0, 15, 30, 45, 60, 75]
    ax.set_xticks(xticks)
    ax.set_xticklabels(xtlabels, fontproperties=f_sans, fontsize=8.2, color="#cbd5e1")
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{abs(y)}°{'N' if y > 0 else ('S' if y < 0 else '')}" for y in yticks], fontproperties=f_sans, fontsize=8.2, color="#cbd5e1")
    ax.grid(True, linestyle=":", linewidth=0.55, alpha=0.35, color="#cbd5e1")
    for sp in ax.spines.values():
        sp.set_edgecolor("#94a3b8")
        sp.set_linewidth(1.1)

    ax.set_title("IPATO 三大核心板块（北美—西欧—西太澳新）、两洋防线与劳伦琴地盾战略中枢图", fontproperties=f_serif, fontsize=14.2, color="#f8fafc", pad=10)

    legs = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#a855f7", alpha=0.65, markersize=8, lw=0, label="北美安全核心及劳伦琴地盾"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#38bdf8", alpha=0.65, markersize=8, lw=0, label="西欧核心（老龄化/前沿防务）"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#2dd4bf", alpha=0.65, markersize=8, lw=0, label="西太岛链与澳新资源造船后方"),
        Line2D([0], [0], marker="h", color="w", markerfacecolor="#f0abfc", markeredgecolor="#111", markersize=8, lw=0, label="战略级“预示机”深井群"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#60a5fa", markeredgecolor="#111", markersize=7, lw=0, label="主力海空基地与极地雷达站"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor="#fb923c", markeredgecolor="#111", markersize=7, lw=0, label="2058.10 遭爆破海缆登陆站簇"),
        Line2D([0], [0], color="#c084fc", lw=2.0, ls="--", label="岛链、环北极与GIUK反潜防线"),
        Line2D([0], [0], color="#f43f5e", lw=2.0, label="达连隘口/地中海/东欧隔离防线"),
        Line2D([0], [0], color="#60a5fa", lw=1.5, ls=":", label="跨两洋矿石与军工补给航路"),
        Line2D([0], [0], color="#e9d5ff", lw=1.6, label="大陆横贯重载铁路"),
    ]
    # 图例置于南太平洋中部空白海域（下居中偏左），彻底避开澳洲科克本湾与南美
    lg = ax.legend(handles=legs, loc="lower center", bbox_to_anchor=(0.35, 0.015), ncol=2, prop=f_sans, fontsize=7.9,
                   framealpha=0.93, facecolor="#0b111b", edgecolor="#475569", labelcolor="#f1f5f9")
    lg.set_zorder(25)
    fig.tight_layout()

    out_path = os.path.join(OUT_DIR, "IPATO三大核心板块、跨洋防线与北美战略中枢图.png")
    tmp = out_path + ".tmp.png"
    fig.savefig(tmp, facecolor=fig.get_facecolor())
    plt.close(fig)
    im = Image.open(tmp).convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
    im.save(out_path, format="PNG", optimize=True)
    os.remove(tmp)
    print("IPATO战略格局图（Round 2）绘制完成。")


if __name__ == "__main__":
    main()
