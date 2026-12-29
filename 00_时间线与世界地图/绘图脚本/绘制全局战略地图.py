#!/usr/bin/env python3
"""
绘制《00_时间线与世界地图》目录下的三幅博物馆/历史教科书级全局战略地图：
1. 1_全球海底光缆咽喉与2058大断网态势图.png
2. 2_全球关键战略资源、飞地与核心算力掩体分布图.png
3. 3_北极大圆战略几何与无卫星预警对峙图.png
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
from matplotlib.patches import Polygon, Wedge, Circle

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
    sans_reg = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    sans_bold = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
    serif_bold = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"
    return (
        font_manager.FontProperties(fname=sans_reg),
        font_manager.FontProperties(fname=sans_bold),
        font_manager.FontProperties(fname=serif_bold),
    )


def load_museum_composite():
    npy_cache = os.path.join(CACHE_DIR, "museum_comp_50m.npy")
    if os.path.exists(npy_cache):
        return np.load(npy_cache, mmap_mode="r")
    hyp = np.array(Image.open(os.path.join(CACHE_DIR, "HYP_50M_SR_W.tif"))).astype(np.float32)
    ob = np.array(Image.open(os.path.join(CACHE_DIR, "OB_50M", "OB_50M.tif"))).astype(np.float32)
    water_mask = ((hyp[:, :, 2] - hyp[:, :, 0]) > 35) & (hyp[:, :, 1] > 175)
    comp = hyp.copy()
    land = ~water_mask
    comp[land] = np.clip(comp[land] * 0.78 + np.array([18.0, 20.0, 22.0]), 0, 232)
    sea = 0.18 * hyp[water_mask] + 0.82 * ob[water_mask]
    comp[water_mask] = np.clip(sea * np.array([0.58, 0.68, 0.82]) + np.array([8.0, 14.0, 26.0]), 0, 255)
    out = comp.astype(np.uint8)
    np.save(npy_cache, out)
    return out


def crop_basemap(comp, lon_min, lon_max, lat_min, lat_max):
    h, w, _ = comp.shape
    x0 = max(0, int((lon_min + 180.0) / 360.0 * w))
    x1 = min(w, int((lon_max + 180.0) / 360.0 * w))
    y0 = max(0, int((90.0 - lat_max) / 180.0 * h))
    y1 = min(h, int((90.0 - lat_min) / 180.0 * h))
    return comp[y0:y1, x0:x1], [lon_min, lon_max, lat_min, lat_max]


def plot_geojson_lines(ax, fc, lon_min, lon_max, lat_min, lat_max, color, lw, alpha=0.8, ls="-", zorder=3):
    for feat in fc["features"]:
        geom = feat.get("geometry")
        if not geom:
            continue
        gtype = geom["type"]
        coords_list = []
        if gtype == "LineString":
            coords_list = [geom["coordinates"]]
        elif gtype == "MultiLineString":
            coords_list = geom["coordinates"]
        elif gtype == "Polygon":
            coords_list = geom["coordinates"]
        elif gtype == "MultiPolygon":
            for poly in geom["coordinates"]:
                coords_list.extend(poly)
        for line in coords_list:
            pts = np.asarray(line)
            if pts.ndim != 2 or len(pts) < 2:
                continue
            lons, lats = pts[:, 0], pts[:, 1]
            if lons.max() < lon_min or lons.min() > lon_max or lats.max() < lat_min or lats.min() > lat_max:
                continue
            jumps = np.where(np.abs(np.diff(lons)) > 90)[0]
            if len(jumps) > 0:
                start = 0
                for j in jumps:
                    ax.plot(lons[start:j + 1], lats[start:j + 1], color=color, lw=lw, alpha=alpha, ls=ls, zorder=zorder)
                    start = j + 1
                ax.plot(lons[start:], lats[start:], color=color, lw=lw, alpha=alpha, ls=ls, zorder=zorder)
            else:
                ax.plot(lons, lats, color=color, lw=lw, alpha=alpha, ls=ls, zorder=zorder)


def lbl(ax, font, x, y, text, color="#f8fafc", fs=7.8, dx=0.0, dy=0.0, ha="left", va="center", halo="#090e16", lw=2.3, alpha=1.0, zorder=16):
    t = ax.text(x + dx, y + dy, text, fontproperties=font, fontsize=fs, color=color,
                ha=ha, va=va, alpha=alpha, zorder=zorder)
    t.set_path_effects([pe.withStroke(linewidth=lw, foreground=halo)])
    return t


def pt_lbl(ax, font, x, y, text, marker="o", mcol="#ffd84d", ecol="#111827", ms=5.3,
           tcol="#f8fafc", fs=7.6, dx=1.4, dy=0.0, ha="left", va="center", leader=False, zorder=15):
    ax.plot(x, y, marker=marker, color=mcol, markersize=ms, markeredgecolor=ecol, markeredgewidth=0.85, zorder=zorder)
    if leader:
        ax.plot([x, x + dx * 0.86], [y, y + dy * 0.86], color=mcol, lw=0.75, alpha=0.85, zorder=zorder - 1)
    if text:
        lbl(ax, font, x, y, text, color=tcol, fs=fs, dx=dx, dy=dy, ha=ha, va=va, zorder=zorder + 1)


def draw_railway(ax, pts, color="#fde047", bg="#1e293b", lw=1.6, tick_step=2.3, tick_len=0.72, zorder=8):
    arr = np.asarray(pts, dtype=float)
    ax.plot(arr[:, 0], arr[:, 1], color=bg, lw=lw + 1.1, solid_capstyle="round", zorder=zorder)
    ax.plot(arr[:, 0], arr[:, 1], color=color, lw=lw, solid_capstyle="round", zorder=zorder + 0.1)
    for i in range(len(arr) - 1):
        p0, p1 = arr[i], arr[i + 1]
        vec = p1 - p0
        dist = np.hypot(vec[0], vec[1])
        if dist < 1e-6:
            continue
        u = vec / dist
        n = np.array([-u[1], u[0]]) * tick_len
        for s in np.arange(tick_step * 0.5, dist, tick_step):
            c = p0 + u * s
            ax.plot([c[0] - n[0], c[0] + n[0]], [c[1] - n[1], c[1] + n[1]],
                    color=color, lw=0.85, zorder=zorder + 0.2)


def draw_poly_zone(ax, coords, fc, ec, alpha_f=0.24, lw=1.2, ls="-", hatch=None, zorder=5):
    pts = np.asarray(coords, dtype=float)
    poly = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, lw=lw, ls=ls, hatch=hatch, zorder=zorder)
    poly.set_alpha(alpha_f)
    ax.add_patch(poly)
    ring = np.vstack([pts, pts[0]])
    ax.plot(ring[:, 0], ring[:, 1], color=ec, lw=lw, ls=ls, alpha=0.88, zorder=zorder + 0.2)


def draw_barbed_line(ax, pts, color="#fb7185", lw=1.8, spacing=2.0, barb_len=0.9, side=1.0, zorder=10):
    arr = np.asarray(pts, dtype=float)
    ax.plot(arr[:, 0], arr[:, 1], color=color, lw=lw, zorder=zorder)
    for i in range(len(arr) - 1):
        p0, p1 = arr[i], arr[i + 1]
        v = p1 - p0
        d = np.hypot(v[0], v[1])
        if d < 1e-6:
            continue
        u = v / d
        n = np.array([-u[1], u[0]]) * barb_len * side
        for s in np.arange(spacing * 0.5, d, spacing):
            c = p0 + u * s
            ax.add_patch(Polygon([c - u * (barb_len * 0.45), c + u * (barb_len * 0.45), c + n],
                                 closed=True, fc=color, ec=color, lw=0.4, zorder=zorder + 0.1))


def save_png(fig, out_path):
    tmp_path = out_path + ".tmp.png"
    fig.savefig(tmp_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    im = Image.open(tmp_path).convert("RGB")
    q = im.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
    q.save(out_path, format="PNG", optimize=True)
    os.remove(tmp_path)


def style_axes(ax, font, lon0, lon1, lat0, lat1, step_lon=30, step_lat=15):
    ax.set_xlim(lon0, lon1)
    ax.set_ylim(lat0, lat1)
    xticks = np.arange(int(np.ceil(lon0 / step_lon) * step_lon), lon1 + 0.1, step_lon)
    yticks = np.arange(int(np.ceil(lat0 / step_lat) * step_lat), lat1 + 0.1, step_lat)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xticklabels([f"{int(abs(x))}°{'E' if x > 0 else ('W' if x < 0 else '')}" for x in xticks], fontproperties=font, fontsize=8.2, color="#cbd5e1")
    ax.set_yticklabels([f"{int(abs(y))}°{'N' if y > 0 else ('S' if y < 0 else '')}" for y in yticks], fontproperties=font, fontsize=8.2, color="#cbd5e1")
    ax.grid(True, linestyle=":", linewidth=0.55, alpha=0.35, color="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_edgecolor("#94a3b8")
        spine.set_linewidth(1.1)
    ax.set_facecolor("#0b111b")


def main():
    ensure_data()
    f_sans, f_bold, f_serif = get_fonts()
    plt.rcParams["axes.unicode_minus"] = False
    comp = load_museum_composite()

    with open(os.path.join(CACHE_DIR, "coastline.geojson"), "r", encoding="utf-8") as f:
        coast = json.load(f)
    with open(os.path.join(CACHE_DIR, "rivers.geojson"), "r", encoding="utf-8") as f:
        rivers = json.load(f)
    with open(os.path.join(CACHE_DIR, "submarine_cables.json"), "r", encoding="utf-8") as f:
        cables = json.load(f)

    # =========================================================================
    # 图一：全球海底光缆咽喉、亚欧深埋陆缆网与 2058 年十月大断网态势图
    # =========================================================================
    fig, ax = plt.subplots(figsize=(18.0, 9.5), dpi=160)
    fig.patch.set_facecolor("#0b111b")
    img, ext = crop_basemap(comp, -170, 178, -56, 80)
    ax.imshow(img, extent=ext, origin="upper", aspect="auto")
    plot_geojson_lines(ax, coast, -170, 178, -56, 80, color="#111923", lw=0.45, alpha=0.82)
    plot_geojson_lines(ax, cables, -170, 178, -56, 80, color="#22d3ee", lw=0.65, alpha=0.56, zorder=4)

    for ox, oy, otxt in [(-142, 4, "太  平  洋"), (-36, 18, "大  西  洋"), (78, -22, "印  度  洋"), (88, 75, "北  冰  洋")]:
        lbl(ax, f_serif, ox, oy, otxt, color="#93c5fd", fs=11.0, ha="center", alpha=0.55, lw=2.0)

    # 亚欧深埋陆缆存续覆盖区（淡金轮廓涂色）
    eurasia_land_net = [
        (56, 40), (63, 55), (82, 69), (112, 62), (134, 49), (132, 41),
        (126, 38), (122, 31), (114, 22), (104, 12), (98, 15), (96, 26), (76, 36), (64, 37)
    ]
    draw_poly_zone(ax, eurasia_land_net, "#facc15", "#fde047", 0.11, 0.9, ls="--", zorder=4.5)

    land_cables = [
        [(121.4, 31.2), (114.3, 30.6), (108.9, 34.3), (98.5, 39.7), (87.6, 43.8), (82.6, 45.2), (76.9, 43.2), (71.4, 51.2), (82.9, 55.0), (104.3, 52.3), (127.5, 50.2), (131.9, 43.1)],
        [(116.4, 39.9), (108.9, 34.3), (104.1, 30.6), (106.6, 26.6), (102.7, 25.0), (100.5, 13.8), (101.7, 3.1)],
        [(87.6, 43.8), (76.0, 39.5), (69.2, 41.3), (58.4, 38.0)],
        [(82.9, 55.0), (88.2, 69.3)],
        [(116.4, 39.9), (123.4, 41.8), (125.7, 39.0)],
    ]
    for trk in land_cables:
        xs, ys = zip(*trk)
        ax.plot(xs, ys, color="#111827", lw=2.9, zorder=8)
        ax.plot(xs, ys, color="#facc15", lw=1.75, ls="-", zorder=8.2)

    west_land = [
        [(-122.4, 37.7), (-111.9, 40.7), (-104.9, 39.7), (-87.6, 41.8), (-74.0, 40.7)],
        [(-122.3, 47.6), (-93.2, 44.9), (-79.4, 43.7), (-74.0, 40.7)],
        [(-5.5, 50.1), (-0.1, 51.5), (2.3, 48.8), (8.7, 50.1), (5.4, 43.3)],
    ]
    for trk in west_land:
        xs, ys = zip(*trk)
        ax.plot(xs, ys, color="#c084fc", lw=1.2, ls="--", alpha=0.8, zorder=7)

    # 深海切缆咽喉（极简地名）
    chokepoints = [
        (32.6, 29.8, "苏伊士", 4.2, 5.2, "left"),
        (43.3, 12.6, "曼德海峡", 4.5, -4.0, "left"),
        (11.2, -6.0, "刚果海沟", -5.2, -4.5, "right"),
        (102.2, 2.5, "马六甲海峡", -5.0, -5.2, "right"),
        (121.4, 20.2, "巴士海峡", 4.8, -1.2, "left"),
    ]
    for cx, cy, ctxt, dx, dy, ha in chokepoints:
        ax.add_patch(Circle((cx, cy), 3.1, fc="#ef444438", ec="#ef4444", lw=1.3, ls="--", zorder=11))
        pt_lbl(ax, f_bold, cx, cy, ctxt, marker="X", mcol="#ef4444", ms=7.2, tcol="#fca5a5", fs=8.1, dx=dx, dy=dy, ha=ha, leader=True)

    # 遭爆破岸上登陆站簇（极简地名）
    landings_bombed = [
        (-73.9, 40.4, "长岛—沃尔镇", -4.8, 4.5, "right"),
        (-124.0, 43.5, "俄勒冈—加州", -4.8, 2.2, "right"),
        (-5.6, 50.1, "康沃尔", -4.8, 3.8, "right"),
        (139.9, 34.9, "千仓/志摩", 4.5, 2.2, "left"),
    ]
    for lx, ly, ltxt, dx, dy, ha in landings_bombed:
        ax.add_patch(Circle((lx, ly), 2.4, fc="#f9731635", ec="#fb923c", lw=1.1, zorder=11))
        pt_lbl(ax, f_bold, lx, ly, ltxt, marker="^", mcol="#fb923c", ms=7.0, tcol="#fdba74", fs=8.0, dx=dx, dy=dy, ha=ha, leader=True)

    cable_ports = [
        (5.4, 43.3, "马赛", 1.8, -2.2, "left"),
        (-9.1, 38.7, "里斯本", -2.2, 1.8, "right"),
        (-5.4, 36.0, "直布罗陀", -1.8, -2.2, "right"),
        (-80.2, 25.8, "迈阿密", -2.0, -1.5, "right"),
        (-122.3, 47.6, "西雅图", 1.8, 1.5, "left"),
        (-38.5, -3.7, "福塔莱萨", 2.0, 1.2, "left"),
        (-46.3, -23.9, "桑托斯", 2.0, -1.2, "left"),
        (18.4, -33.9, "开普敦", 2.0, -1.5, "left"),
        (56.3, 25.1, "富查伊拉", 2.2, 1.5, "left"),
        (103.8, 1.3, "新加坡", 2.2, 0.8, "left"),
        (144.8, 13.4, "关岛", 2.0, -0.5, "left"),
        (-157.8, 21.3, "瓦胡岛", 2.0, 1.2, "left"),
        (151.2, -33.8, "悉尼", 2.0, -0.5, "left"),
        (115.8, -32.0, "珀斯", -2.0, -0.5, "right"),
    ]
    for px, py, ptxt, dx, dy, ha in cable_ports:
        pt_lbl(ax, f_sans, px, py, ptxt, marker="o", mcol="#38bdf8", ms=4.0, tcol="#bae6fd", fs=7.2, dx=dx, dy=dy, ha=ha)

    lockout_ports = [
        (-79.5, 9.0, "巴拿马", -2.0, -2.0, "right"),
        (-70.4, -23.6, "安托法加斯塔", -2.2, -1.0, "right"),
        (3.4, 6.4, "拉各斯", -2.0, 1.6, "right"),
        (13.5, -12.3, "洛比托", -2.0, -1.6, "right"),
        (39.7, -4.0, "蒙巴萨", 2.0, -1.0, "left"),
        (72.8, 19.0, "孟买", 2.0, -0.8, "left"),
    ]
    for px, py, ptxt, dx, dy, ha in lockout_ports:
        pt_lbl(ax, f_sans, px, py, ptxt, marker="s", mcol="#e879f9", ms=4.6, tcol="#f5d0fe", fs=7.3, dx=dx, dy=dy, ha=ha)

    land_hubs = [
        (116.4, 39.9, "北京", 1.8, 1.2, "left"),
        (121.4, 31.2, "上海", 2.0, 0.2, "left"),
        (98.5, 39.7, "祁连", -1.6, -2.4, "center"),
        (82.6, 45.2, "阿拉山口", -1.8, 2.4, "right"),
        (71.4, 51.2, "阿斯塔纳", -1.8, 1.8, "right"),
        (82.9, 55.0, "新西伯利亚", 0.0, 2.4, "center"),
        (88.2, 69.3, "诺里尔斯克", 2.0, 0.5, "left"),
        (104.1, 30.6, "成都", -1.8, -1.2, "right"),
        (100.5, 13.8, "曼谷", -1.8, -1.0, "right"),
        (131.9, 43.1, "海参崴", 2.0, 0.6, "left"),
    ]
    for hx, hy, htxt, dx, dy, ha in land_hubs:
        pt_lbl(ax, f_bold, hx, hy, htxt, marker="D", mcol="#facc15", ms=4.8, tcol="#fef08a", fs=7.4, dx=dx, dy=dy, ha=ha)

    style_axes(ax, f_sans, -170, 178, -56, 80)
    ax.set_title("全球海底光缆咽喉、亚欧深埋陆缆网与 2058 年十月大断网态势图", fontproperties=f_serif, fontsize=14.5, color="#f8fafc", pad=10)

    leg_items = [
        Line2D([0], [0], color="#22d3ee", lw=1.6, label="跨洋海底光缆网"),
        Line2D([0], [0], color="#facc15", lw=2.0, label="亚欧深埋防爆陆缆干线与存续区"),
        Line2D([0], [0], color="#c084fc", lw=1.3, ls="--", label="欧美陆上光交换主干"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor="#ef4444", markeredgecolor="#111", markersize=7.5, lw=0, label="2058.10 深海切缆咽喉"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#fb923c", markeredgecolor="#111", markersize=7.5, lw=0, label="2058.10 遭爆破岸上登陆站簇"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#e879f9", markeredgecolor="#111", markersize=6.0, lw=0, label="云端鉴权锁死托管港"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#38bdf8", markeredgecolor="#111", markersize=5.5, lw=0, label="主要跨洋海缆中继港"),
    ]
    leg = ax.legend(handles=leg_items, loc="lower left", ncol=2, prop=f_sans, fontsize=8.1,
                    framealpha=0.92, facecolor="#0b111b", edgecolor="#475569", labelcolor="#f1f5f9")
    leg.set_zorder(25)
    fig.tight_layout()
    save_png(fig, os.path.join(OUT_DIR, "1_全球海底光缆咽喉与2058大断网态势图.png"))

    # =========================================================================
    # 图二：全球关键战略资源区、高墙飞地、隔离防线与深潜中枢分布图
    # =========================================================================
    fig, ax = plt.subplots(figsize=(18.0, 9.5), dpi=160)
    fig.patch.set_facecolor("#0b111b")
    img, ext = crop_basemap(comp, -170, 178, -56, 80)
    ax.imshow(img, extent=ext, origin="upper", aspect="auto")
    plot_geojson_lines(ax, rivers, -170, 178, -56, 80, color="#3b82f6", lw=0.45, alpha=0.65)
    plot_geojson_lines(ax, coast, -170, 178, -56, 80, color="#111923", lw=0.45, alpha=0.82)

    # 自然地质轮廓多边形（摒弃生硬矩形）
    # 1. 北美劳伦琴地盾深潜区
    draw_poly_zone(ax, [(-95, 48), (-88, 46.8), (-78, 47.2), (-71, 50.5), (-73, 55.5), (-83, 56.8), (-93, 54.5)], "#c084fc", "#e879f9", 0.24, 1.3)
    # 2. 中国新三线核心深潜腹地
    draw_poly_zone(ax, [(94, 40.5), (103, 38.5), (110, 35.2), (110.2, 28.5), (107.5, 24.5), (101.0, 24.2), (98.5, 31.0), (93.2, 38.5)], "#facc15", "#fde047", 0.24, 1.3)
    # 3. 西俄去军事化缓冲带
    draw_poly_zone(ax, [(28, 51), (42, 48.5), (50.5, 49.5), (56.5, 56), (57.5, 64), (32, 64), (27.5, 58)], "#94a3b8", "#cbd5e1", 0.14, 1.0, ls="--")
    lbl(ax, f_serif, 40.5, 58.2, "西俄缓冲带", color="#e2e8f0", fs=8.3, ha="center")

    # 4. 关键战略铀矿与金属矿集区（自然椭圆/地质多边形）
    minerals = [
        ([(63.5, 43.8), (66.5, 42.3), (71.2, 43.0), (72.0, 45.5), (68.5, 46.8), (64.2, 46.0)], "#f59e0b", "楚-萨雷苏 [U]", 67.5, 48.4),
        ([(-111.5, 57.5), (-107.5, 56.5), (-103.0, 57.5), (-103.5, 59.8), (-108.5, 60.2)], "#f59e0b", "阿萨巴斯卡 [U]", -107.0, 62.0),
        ([(134.5, -31.8), (138.2, -32.4), (139.8, -30.2), (137.8, -28.4), (134.8, -29.2)], "#f59e0b", "奥林匹克坝 [U/Cu]", 137.2, -34.6),
        ([(116.2, -23.5), (120.5, -24.2), (122.8, -21.8), (120.8, -19.8), (116.8, -20.6)], "#38bdf8", "皮尔巴拉 [Fe/Li]", 114.5, -18.5),
        ([(-69.5, -25.8), (-66.2, -26.5), (-65.2, -22.5), (-66.8, -19.5), (-69.2, -20.8)], "#34d399", "安第斯锂三角 [Li]", -58.2, -23.2),
        ([(23.8, -12.6), (27.5, -13.5), (30.2, -12.2), (29.5, -9.6), (25.5, -9.3)], "#34d399", "加丹加矿带 [Cu/Co/U]", 27.5, -15.6),
        ([(119.8, -4.5), (124.5, -5.2), (129.2, -1.8), (128.0, 2.0), (121.5, 1.5)], "#34d399", "苏拉威西 [Ni/Co]", 131.5, -2.0),
        ([(85.5, 68.2), (89.5, 67.5), (93.2, 68.8), (91.5, 70.6), (86.5, 70.3)], "#facc15", "诺里尔斯克 [Ni/Pd]", 89.2, 65.6),
    ]
    for coords, col, mtxt, lx, ly in minerals:
        draw_poly_zone(ax, coords, col, col, 0.33, 1.2)
        lbl(ax, f_bold, lx, ly, mtxt, color=col, fs=7.5, ha="center")

    # 离岸托管飞地走廊涂色
    draw_poly_zone(ax, [(50.2, 24.0), (54.5, 23.4), (56.4, 25.2), (54.8, 26.5), (50.8, 26.0)], "#38bdf8", "#7dd3fc", 0.30, 1.0)
    draw_poly_zone(ax, [(72.4, 19.8), (75.2, 18.5), (78.5, 13.0), (80.4, 13.0), (77.5, 10.5), (73.5, 14.5)], "#38bdf8", "#7dd3fc", 0.28, 1.0)
    draw_poly_zone(ax, [(-116.2, 32.0), (-105.0, 31.2), (-97.5, 25.8), (-101.0, 24.5), (-111.0, 25.5)], "#38bdf8", "#7dd3fc", 0.18, 0.9, ls="--")

    # 战略重载铁路
    draw_railway(ax, [(108.9, 34.3), (98.5, 39.7), (87.6, 43.8), (82.6, 45.2), (67.5, 44.8)], color="#fde047", tick_step=3.2, tick_len=0.7)
    draw_railway(ax, [(82.9, 55.0), (104.3, 52.3), (127.5, 50.2), (131.9, 43.1)], color="#fde047", tick_step=3.5, tick_len=0.7)
    draw_railway(ax, [(102.7, 25.0), (100.5, 13.8), (101.7, 3.1)], color="#fde047", tick_step=3.0, tick_len=0.65)
    draw_railway(ax, [(26.8, -11.0), (19.5, -11.8), (13.5, -12.3)], color="#fbbf24", tick_step=2.5, tick_len=0.65)
    draw_railway(ax, [(26.8, -11.0), (33.2, -9.0), (39.2, -6.8)], color="#fbbf24", tick_step=2.5, tick_len=0.65)
    draw_railway(ax, [(-67.5, -23.0), (-70.4, -23.6)], color="#34d399", tick_step=1.5, tick_len=0.55)

    # 乌拉尔—伏尔加东西裂解线
    ax.plot([59.2, 58.6, 55.2, 51.2, 50.0], [66.5, 56.0, 51.5, 49.0, 46.2], color="#fef08a", lw=2.3, ls="-.", zorder=9)
    lbl(ax, f_bold, 57.5, 61.2, "乌拉尔—伏尔加线", color="#fef08a", fs=7.7, ha="left", dx=1.0)

    # 隔离防线与反潜锁链（严格在日界线处分段，杜绝横穿全图直线！）
    draw_barbed_line(ax, [(-80.2, 8.3), (-75.5, 7.8)], color="#f43f5e", lw=2.0, spacing=1.8, barb_len=1.2)
    lbl(ax, f_bold, -81.5, 8.2, "达连隘口", color="#fda4af", fs=7.6, ha="right")

    draw_barbed_line(ax, [(-6.5, 35.8), (4.0, 37.5), (13.5, 37.2), (24.5, 35.5)], color="#f43f5e", lw=1.8, spacing=3.2, barb_len=1.1)
    lbl(ax, f_bold, 8.0, 33.8, "直布罗陀—西西里防线", color="#fda4af", fs=7.6, ha="center")

    # 千岛—阿留申分段绘制（不跨 ±180°）
    ax.plot([142.0, 148.5, 156.5, 168.0, 177.8], [43.5, 45.5, 50.5, 52.4, 52.1], color="#c084fc", lw=1.8, ls="--", zorder=8)
    ax.plot([-169.8, -162.0, -153.0], [52.6, 54.5, 57.2], color="#c084fc", lw=1.8, ls="--", zorder=8)
    ax.plot([130.0, 127.8, 122.0, 121.0], [32.5, 26.5, 21.0, 15.0], color="#c084fc", lw=1.8, ls="--", zorder=8)
    ax.plot([-42.0, -22.0, -6.0], [65.0, 64.0, 58.5], color="#c084fc", lw=1.8, ls="--", zorder=8)
    lbl(ax, f_sans, -24.0, 61.2, "GIUK防线", color="#e9d5ff", fs=7.3, ha="center")
    lbl(ax, f_sans, 151.0, 44.2, "千岛锁链", color="#e9d5ff", fs=7.3, ha="left")

    # 核心中枢与基地（极简博物馆标点）
    ipato_hubs = [
        (-82.5, 49.5, "苏必利尔深井", "h", 7.2, 0.0, 3.0, "center"),
        (-104.8, 38.7, "夏延山", "D", 5.8, -1.8, -2.2, "right"),
        (-122.1, 37.4, "硅谷", "o", 4.6, -2.0, -0.8, "right"),
        (-76.3, 36.9, "诺福克", "^", 5.4, 2.0, -1.0, "left"),
        (-4.8, 56.0, "法斯兰", "^", 5.0, -1.8, 2.0, "right"),
        (4.3, 50.8, "布鲁塞尔", "D", 5.0, 2.0, 1.0, "left"),
        (139.7, 35.3, "横须贺", "^", 5.4, 2.2, 0.8, "left"),
        (144.8, 13.4, "关岛", "^", 5.4, 2.2, -0.5, "left"),
        (115.7, -32.2, "科克本湾", "^", 5.4, -2.0, -1.5, "right"),
        (72.4, -7.3, "迪戈加西亚", "^", 5.4, 2.2, -0.5, "left"),
    ]
    for x, y, txt, mk, ms, dx, dy, ha in ipato_hubs:
        pt_lbl(ax, f_bold, x, y, txt, marker=mk, mcol="#e879f9", ms=ms, tcol="#f5d0fe", fs=7.5, dx=dx, dy=dy, ha=ha)

    east_hubs = [
        (98.5, 39.7, "祁连枢纽", "h", 7.2, -1.5, 2.6, "center"),
        (107.8, 33.9, "秦岭", "h", 6.2, 2.0, 1.2, "left"),
        (104.5, 30.8, "川渝新三线", "D", 6.0, -2.0, -2.0, "right"),
        (106.6, 26.6, "贵安", "D", 5.4, 2.0, -1.2, "left"),
        (113.5, 37.8, "太行", "D", 5.6, 2.0, 1.4, "left"),
        (109.5, 18.2, "三亚/榆林", "^", 5.8, 2.2, -1.2, "left"),
        (158.6, 53.0, "彼得罗巴甫洛夫斯克", "^", 5.8, -2.2, 2.4, "right"),
    ]
    for x, y, txt, mk, ms, dx, dy, ha in east_hubs:
        pt_lbl(ax, f_bold, x, y, txt, marker=mk, mcol="#facc15", ms=ms, tcol="#fef08a", fs=7.5, dx=dx, dy=dy, ha=ha)

    other_pts = [
        (37.6, 55.7, "莫斯科", "#cbd5e1", -1.8, -2.0, "right"),
        (54.4, 24.5, "海湾光储城邦", "#7dd3fc", -2.0, -2.2, "right"),
        (72.8, 19.0, "孟买—班加罗尔", "#7dd3fc", -2.0, -1.2, "right"),
        (25.8, -10.7, "科卢韦齐", "#bbf7d0", 0.0, 2.8, "center"),
        (13.5, -12.3, "洛比托", "#fde047", -2.0, -1.2, "right"),
        (39.2, -6.8, "达累斯萨拉姆", "#fde047", 2.0, -0.5, "left"),
        (-70.4, -23.6, "安托法加斯塔", "#bbf7d0", -2.2, -1.2, "right"),
    ]
    for x, y, txt, col, dx, dy, ha in other_pts:
        pt_lbl(ax, f_sans, x, y, txt, marker="o", mcol=col, ms=4.3, tcol=col, fs=7.3, dx=dx, dy=dy, ha=ha)

    style_axes(ax, f_sans, -170, 178, -56, 80)
    ax.set_title("后石油时代全球关键战略资源区、高墙飞地、隔离防线与深潜中枢分布图", fontproperties=f_serif, fontsize=14.5, color="#f8fafc", pad=10)

    leg2 = [
        Line2D([0], [0], marker="h", color="w", markerfacecolor="#e879f9", markeredgecolor="#111", markersize=8.0, lw=0, label="IPATO深潜算力地盾/指挥所"),
        Line2D([0], [0], marker="h", color="w", markerfacecolor="#facc15", markeredgecolor="#111", markersize=8.0, lw=0, label="中国新三线深潜算力/重工核心"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#e879f9", markeredgecolor="#111", markersize=6.8, lw=0, label="IPATO主力海空基地"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#facc15", markeredgecolor="#111", markersize=6.8, lw=0, label="东方深水潜航器/极北前哨"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#f59e0b", alpha=0.75, markersize=7.5, lw=0, label="战略天然铀矿集区 [U]"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#34d399", alpha=0.75, markersize=7.5, lw=0, label="锂/铜钴/红土镍飞地矿区"),
        Line2D([0], [0], color="#fde047", lw=2.0, label="战略资源与内陆重载铁路"),
        Line2D([0], [0], color="#f43f5e", lw=2.0, label="南北人口军事化隔离防线"),
        Line2D([0], [0], color="#c084fc", lw=1.8, ls="--", label="IPATO岛链与大洋反潜锁链"),
        Line2D([0], [0], color="#fef08a", lw=2.0, ls="-.", label="乌拉尔—伏尔加事实裂解线"),
    ]
    l2 = ax.legend(handles=leg2, loc="lower left", ncol=2, prop=f_sans, fontsize=8.0,
                   framealpha=0.92, facecolor="#0b111b", edgecolor="#475569", labelcolor="#f1f5f9")
    l2.set_zorder(25)
    fig.tight_layout()
    save_png(fig, os.path.join(OUT_DIR, "2_全球关键战略资源、飞地与核心算力掩体分布图.png"))

    # =========================================================================
    # 图三：北极大圆战略几何、极地雷达扇区与北太反潜锁链
    # =========================================================================
    fig, ax = plt.subplots(figsize=(12.6, 12.6), dpi=160)
    fig.patch.set_facecolor("#0b111b")
    ax.set_facecolor("#0b111b")
    h, w, _ = comp.shape
    grid_n = 1500
    xs = np.linspace(-72, 72, grid_n)
    ys = np.linspace(-72, 72, grid_n)
    xx, yy = np.meshgrid(xs, ys)
    rr = np.sqrt(xx ** 2 + yy ** 2)
    lat = 90.0 - rr
    ang_deg = np.degrees(np.arctan2(xx, -yy))
    lon = ((ang_deg - 95.0 + 180.0) % 360.0) - 180.0

    px = np.clip(((lon + 180.0) / 360.0 * w).astype(int), 0, w - 1)
    py = np.clip(((90.0 - lat) / 180.0 * h).astype(int), 0, h - 1)
    polar_img = np.array(comp[py, px], copy=True)
    polar_img[rr > 72] = np.array([11, 17, 27], dtype=np.uint8)
    ax.imshow(polar_img, extent=[-72, 72, -72, 72], origin="upper")

    def ll2p(lo, la):
        r = 90.0 - np.asarray(la)
        ang = np.radians(np.asarray(lo) + 95.0)
        return r * np.sin(ang), -r * np.cos(ang)

    def gc_xy(lo1, la1, lo2, la2, n=140):
        p1, l1 = np.radians(la1), np.radians(lo1)
        p2, l2 = np.radians(la2), np.radians(lo2)
        v1 = np.array([np.cos(p1) * np.cos(l1), np.cos(p1) * np.sin(l1), np.sin(p1)])
        v2 = np.array([np.cos(p2) * np.cos(l2), np.cos(p2) * np.sin(l2), np.sin(p2)])
        ts = np.linspace(0, 1, n)[:, None]
        vs = (1 - ts) * v1 + ts * v2
        vs /= np.linalg.norm(vs, axis=1, keepdims=True)
        las = np.degrees(np.arcsin(vs[:, 2]))
        los = np.degrees(np.arctan2(vs[:, 1], vs[:, 0]))
        return ll2p(los, las)

    for lat_ring in [80, 70, 60, 45, 30]:
        r = 90 - lat_ring
        ang = np.linspace(0, 2 * np.pi, 360)
        ax.plot(r * np.cos(ang), r * np.sin(ang), color="#cbd5e1", ls=":", lw=0.55, alpha=0.35)
        lbl(ax, f_sans, 0.8, r - 0.6, f"{lat_ring}°N", color="#94a3b8", fs=6.8, alpha=0.7)
    ax.add_patch(Circle((0, 0), 72, fc="none", ec="#94a3b8", lw=1.4, zorder=14))

    # 极地球面上的新三线腹地与劳伦琴地盾涂色
    s3_polar = [ll2p(lo, la) for lo, la in [(94, 40.5), (108, 36), (109, 27), (100, 26), (94, 36)]]
    draw_poly_zone(ax, s3_polar, "#facc15", "#fde047", 0.22, 1.1, zorder=4)
    lr_polar = [ll2p(lo, la) for lo, la in [(-95, 48), (-76, 47.5), (-72, 55), (-93, 55.5)]]
    draw_poly_zone(ax, lr_polar, "#c084fc", "#e879f9", 0.24, 1.1, zorder=4)

    # 北冰洋4000m冰下深海核潜艇巡航区
    ice_ring = [ll2p(lo, 80.5) for lo in np.linspace(-180, 180, 120)]
    draw_poly_zone(ax, ice_ring, "#38bdf8", "#7dd3fc", 0.16, 1.1, ls="--", zorder=4)
    lbl(ax, f_serif, 0, 2.2, "北 冰 洋 冰 下 深 海 盆", color="#bae6fd", fs=9.5, ha="center", alpha=0.88)
    lbl(ax, f_sans, 0, -1.8, "核潜艇静默巡航区", color="#7dd3fc", fs=7.4, ha="center", alpha=0.85)

    # 超视距雷达扇区
    east_radars = [(64.0, 67.5, "沃尔库塔", 1.4, 1.2, "left"), (102.0, 74.5, "泰梅尔", 1.2, 1.4, "left"),
                   (128.8, 71.6, "蒂克西", -1.4, 1.4, "right"), (170.3, 69.7, "佩韦克", -1.4, 1.4, "right")]
    for rlo, rla, rname, dx, dy, ha in east_radars:
        rx, ry = ll2p(rlo, rla)
        theta_center = np.degrees(np.arctan2(-ry, -rx))
        ax.add_patch(Wedge((rx, ry), 22.0, theta_center - 28, theta_center + 28, fc="#facc15", ec="#fde047", alpha=0.14, lw=0.8, ls=":", zorder=5))
        pt_lbl(ax, f_sans, rx, ry, rname, marker="^", mcol="#facc15", ms=5.4, tcol="#fef08a", fs=7.3, dx=dx, dy=dy, ha=ha)

    west_radars = [(-149.2, 64.3, "克利尔", -1.5, -1.4, "right"), (-115.0, 68.5, "维多利亚岛", -1.2, -1.6, "center"),
                   (-85.9, 80.0, "埃尔斯米尔", 1.5, 0.8, "left"), (-68.7, 76.5, "图勒", 1.6, -1.2, "left"),
                   (-22.6, 64.0, "凯夫拉维克", -1.8, 1.8, "right")]
    for rlo, rla, rname, dx, dy, ha in west_radars:
        rx, ry = ll2p(rlo, rla)
        theta_center = np.degrees(np.arctan2(-ry, -rx))
        ax.add_patch(Wedge((rx, ry), 22.0, theta_center - 26, theta_center + 26, fc="#e879f9", ec="#f0abfc", alpha=0.14, lw=0.8, ls=":", zorder=5))
        pt_lbl(ax, f_sans, rx, ry, rname, marker="^", mcol="#e879f9", ms=5.4, tcol="#f5d0fe", fs=7.3, dx=dx, dy=dy, ha=ha)

    sx, sy = ll2p(np.linspace(58, 175, 90), np.full(90, 71.5))
    ax.plot(sx, sy, color="#facc15", lw=2.0, alpha=0.88, zorder=7)
    nx, ny = ll2p(np.linspace(-162, -18, 90), np.full(90, 68.5))
    ax.plot(nx, ny, color="#e879f9", lw=2.0, alpha=0.88, zorder=7)

    # 千岛—阿留申与 GIUK 反潜锁链（清晰高亮，零重叠）
    kx, ky = ll2p([143, 149, 156, 172, -175, -163], [44, 46, 50.5, 52.8, 52.2, 54.5])
    ax.plot(kx, ky, color="#d8b4fe", lw=2.2, ls="--", zorder=8)
    lbl(ax, f_bold, kx[1] - 2.0, ky[1] + 2.5, "千岛—阿留申反潜链", color="#f3e8ff", fs=7.6, ha="right")

    gx, gy = ll2p([-44, -23, -6], [65.5, 64.0, 58.5])
    ax.plot(gx, gy, color="#d8b4fe", lw=2.2, ls="--", zorder=8)
    lbl(ax, f_bold, gx[2] + 0.5, gy[2] - 2.6, "GIUK反潜链", color="#f3e8ff", fs=7.6, ha="center")

    bx, by = ll2p(-169.0, 65.8)
    ax.add_patch(Circle((bx, by), 2.8, fc="#22d3ee38", ec="#22d3ee", lw=1.2, hatch="..", zorder=9))
    pt_lbl(ax, f_bold, bx, by, "白令海峡", marker="X", mcol="#22d3ee", ms=6.0, tcol="#a5f3fc", fs=7.6, dx=-2.6, dy=-2.2, ha="right")

    trajectories = [
        (98.5, 39.7, -82.5, 49.2, "#ef4444"),
        (113.5, 37.8, -77.0, 38.9, "#ef4444"),
        (95.0, 40.5, -104.8, 38.7, "#fb923c"),
        (-101.3, 48.4, 104.5, 30.8, "#f472b6"),
        (-111.2, 47.5, 107.8, 33.9, "#f472b6"),
    ]
    for lo1, la1, lo2, la2, col in trajectories:
        tx, ty = gc_xy(lo1, la1, lo2, la2)
        ax.plot(tx, ty, color=col, lw=1.55, ls="--", alpha=0.86, zorder=8)
        mid = len(tx) // 2
        ax.annotate("", xy=(tx[mid + 2], ty[mid + 2]), xytext=(tx[mid - 2], ty[mid - 2]),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.6), zorder=9)

    p_nodes = [
        (98.5, 39.7, "祁连枢纽", "h", "#facc15", 7.0, 1.4, 2.0, "left"),
        (107.8, 33.9, "秦岭", "h", "#facc15", 6.0, -1.6, 1.8, "right"),
        (104.5, 30.8, "川渝新三线", "D", "#facc15", 5.8, -1.8, 1.8, "right"),
        (113.5, 37.8, "太行", "D", "#facc15", 5.8, -1.8, -1.0, "right"),
        (93.5, 42.8, "西北核井群", "v", "#fb923c", 5.8, 1.8, 1.0, "left"),
        (67.5, 44.8, "楚-萨雷苏 [U]", "s", "#f59e0b", 5.6, 1.8, 1.2, "left"),
        (88.2, 69.3, "诺里尔斯克", "s", "#fde047", 5.0, 1.6, -1.2, "left"),
        (158.6, 53.0, "彼得罗巴甫洛夫斯克", "p", "#34d399", 6.8, -2.0, -1.6, "right"),
        (33.1, 69.0, "摩尔曼斯克", "p", "#cbd5e1", 5.2, 1.8, 1.2, "left"),
        (-82.5, 49.2, "苏必利尔深井", "h", "#e879f9", 7.2, 1.8, -1.6, "left"),
        (-104.8, 38.7, "夏延山", "D", "#e879f9", 6.0, -1.8, -1.6, "right"),
        (-101.3, 48.4, "迈诺特核井群", "v", "#f472b6", 6.0, -2.0, 1.4, "right"),
        (-107.0, 58.5, "阿萨巴斯卡 [U]", "s", "#f59e0b", 5.2, -1.8, 1.2, "right"),
        (-122.6, 47.7, "基萨普", "p", "#c084fc", 5.6, -2.0, -1.0, "right"),
        (-76.3, 36.9, "诺福克", "p", "#c084fc", 5.6, 1.8, -1.4, "left"),
        (-4.8, 56.0, "法斯兰", "p", "#c084fc", 5.2, 1.8, 0.8, "left"),
    ]
    for lo, la, txt, mk, col, ms, dx, dy, ha in p_nodes:
        x, y = ll2p(lo, la)
        pt_lbl(ax, f_bold, x, y, txt, marker=mk, mcol=col, ms=ms, tcol="#f8fafc", fs=7.5, dx=dx, dy=dy, ha=ha)

    ax.set_xlim(-74.5, 74.5)
    ax.set_ylim(-74.5, 74.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("北极方位等距大圆战略几何图：最短投送走廊、极地雷达扇区与北太反潜锁链", fontproperties=f_serif, fontsize=14.0, color="#f8fafc", pad=8)

    leg3 = [
        Line2D([0], [0], color="#ef4444", lw=1.8, ls="--", label="东方跨北极大圆反击走廊"),
        Line2D([0], [0], color="#f472b6", lw=1.8, ls="--", label="IPATO跨北极大圆打击走廊"),
        Line2D([0], [0], color="#facc15", lw=2.2, label="东方北冰洋超视距雷达前沿及扇区"),
        Line2D([0], [0], color="#e879f9", lw=2.2, label="IPATO环北极雷达链及探测扇区"),
        Line2D([0], [0], color="#d8b4fe", lw=2.0, ls="--", label="千岛—阿留申 / GIUK反潜封锁链"),
        Line2D([0], [0], marker="h", color="w", markerfacecolor="#e879f9", markeredgecolor="#111", markersize=7.5, lw=0, label="深层算力/预示机地堡"),
        Line2D([0], [0], marker="v", color="w", markerfacecolor="#fb923c", markeredgecolor="#111", markersize=7.0, lw=0, label="洲际战略导弹井群"),
        Line2D([0], [0], marker="p", color="w", markerfacecolor="#34d399", markeredgecolor="#111", markersize=7.0, lw=0, label="深水战略潜艇母港"),
    ]
    l3 = ax.legend(handles=leg3, loc="lower right", ncol=1, prop=f_sans, fontsize=7.9,
                   framealpha=0.92, facecolor="#0b111b", edgecolor="#475569", labelcolor="#f1f5f9")
    l3.set_zorder(25)
    fig.tight_layout()
    save_png(fig, os.path.join(OUT_DIR, "3_北极大圆战略几何与无卫星预警对峙图.png"))
    print("全局战略地图集（Round 2，共3幅）绘制完成。")


if __name__ == "__main__":
    main()
