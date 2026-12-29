#!/usr/bin/env python3
"""
绘制《03_战争史/第三次世界大战.md》嵌入的两幅西点军校/历史博物馆级战役态势图：
1. 地图/1_东亚沿海地形水深与西太战役态势图.png
2. 地图/2_第三次世界大战亚欧大陆与边缘海全局战役态势图.png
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
from matplotlib.patches import Polygon, FancyArrowPatch, Rectangle, Circle, Ellipse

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
        comp[~water] = np.clip(comp[~water] * 0.77 + np.array([18.0, 20.0, 22.0]), 0, 230)
        comp[water] = np.clip((0.15 * hyp[water] + 0.85 * ob[water]) * np.array([0.56, 0.68, 0.84]) + np.array([6.0, 12.0, 24.0]), 0, 255)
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


def lbl(ax, font, x, y, text, color="#f8fafc", fs=7.8, dx=0.0, dy=0.0, ha="left", va="center", lw=2.3, alpha=1.0, zorder=18):
    t = ax.text(x + dx, y + dy, text, fontproperties=font, fontsize=fs, color=color, ha=ha, va=va, alpha=alpha, zorder=zorder)
    t.set_path_effects([pe.withStroke(linewidth=lw, foreground="#080d14")])
    return t


def pt_lbl(ax, font, x, y, text, marker="o", mcol="#facc15", ms=5.3, tcol="#f8fafc", fs=7.4, dx=0.55, dy=0.0, ha="left", zorder=16):
    ax.plot(x, y, marker=marker, color=mcol, markersize=ms, markeredgecolor="#0f172a", markeredgewidth=0.85, zorder=zorder)
    if text:
        lbl(ax, font, x, y, text, color=tcol, fs=fs, dx=dx, dy=dy, ha=ha, zorder=zorder + 1)


def draw_poly(ax, coords, fc, ec, alpha_f=0.25, lw=1.2, ls="-", hatch=None, zorder=5):
    pts = np.asarray(coords, dtype=float)
    p = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, lw=lw, ls=ls, hatch=hatch, zorder=zorder)
    p.set_alpha(alpha_f)
    ax.add_patch(p)
    ring = np.vstack([pts, pts[0]])
    ax.plot(ring[:, 0], ring[:, 1], color=ec, lw=lw, ls=ls, alpha=0.88, zorder=zorder + 0.2)


def draw_railway(ax, pts, color="#fde047", lw=1.5, step=1.5, tlen=0.38, zorder=7):
    arr = np.asarray(pts, dtype=float)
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


def draw_barbed(ax, pts, color="#fb7185", lw=2.1, spacing=0.9, barb=0.45, side=1.0, zorder=12):
    arr = np.asarray(pts, dtype=float)
    ax.plot(arr[:, 0], arr[:, 1], color=color, lw=lw, zorder=zorder)
    for i in range(len(arr) - 1):
        p0, p1 = arr[i], arr[i + 1]
        v = p1 - p0
        d = np.hypot(v[0], v[1])
        if d < 1e-6:
            continue
        u = v / d
        n = np.array([-u[1], u[0]]) * barb * side
        for s in np.arange(spacing * 0.5, d, spacing):
            c = p0 + u * s
            ax.add_patch(Polygon([c - u * 0.22, c + u * 0.22, c + n], closed=True, fc=color, ec=color, lw=0.35, zorder=zorder + 0.1))


def draw_crenellated(ax, pts, col="#f97316", lw=2.2, step=0.85, depth=0.35, zorder=11):
    arr = np.asarray(pts, dtype=float)
    ax.plot(arr[:, 0], arr[:, 1], color=col, lw=lw, zorder=zorder)
    for i in range(len(arr) - 1):
        p0, p1 = arr[i], arr[i + 1]
        v = p1 - p0
        d = np.hypot(v[0], v[1])
        u = v / d
        n = np.array([-u[1], u[0]]) * depth
        for s in np.arange(step * 0.5, d, step):
            c = p0 + u * s
            ax.add_patch(Polygon([c - u * 0.22, c + u * 0.22, c + u * 0.22 + n, c - u * 0.22 + n],
                                 closed=True, fc=col, ec="#111", lw=0.35, zorder=zorder + 0.1))


def draw_arrow(ax, p0, p1, col="#f43f5e", rad=0.14, tw=2.4, hw=7.2, zorder=13):
    arr = FancyArrowPatch(
        p0, p1, connectionstyle=f"arc3,rad={rad}",
        arrowstyle=f"Simple,tail_width={tw},head_width={hw},head_length=7.0",
        facecolor=col, edgecolor="#090e16", linewidth=0.85, alpha=0.9, zorder=zorder,
    )
    ax.add_patch(arr)


def draw_nato_unit(ax, font, x, y, name, side="ipato", utype="armor", w=1.5, h=0.85, echelon="XXX", dy_lbl=0.78):
    col = "#60a5fa" if side == "ipato" else "#facc15"
    fc = "#172554e8" if side == "ipato" else "#422006e8"
    rect = Rectangle((x - w / 2, y - h / 2), w, h, facecolor=fc, edgecolor=col, lw=1.25, zorder=15)
    ax.add_patch(rect)
    if utype in ("mech", "inf"):
        ax.plot([x - w / 2, x + w / 2], [y - h / 2, y + h / 2], color=col, lw=0.85, zorder=15.1)
        ax.plot([x - w / 2, x + w / 2], [y + h / 2, y - h / 2], color=col, lw=0.85, zorder=15.1)
    if utype in ("armor", "mech"):
        ax.add_patch(Ellipse((x, y), w * 0.62, h * 0.52, facecolor="none", edgecolor=col, lw=0.95, zorder=15.2))
    if utype == "fleet":
        ax.plot([x - w * 0.3, x + w * 0.3], [y, y], color=col, lw=1.0, zorder=15.1)
        ax.plot([x, x], [y - h * 0.3, y + h * 0.3], color=col, lw=1.0, zorder=15.1)
    lbl(ax, font, x, y + h / 2 + 0.18, echelon, color=col, fs=5.8, ha="center", lw=1.8, zorder=16)
    va = "bottom" if dy_lbl >= 0 else "top"
    lbl(ax, font, x, y + dy_lbl, name, color=col, fs=7.0, ha="center", va=va, lw=2.1, zorder=17)


def draw_nuke_burst(ax, font, x, y, name, r=0.55, dx=0.7, dy=0.0, ha="left"):
    ax.add_patch(Circle((x, y), r, fc="#d946ef40", ec="#f0abfc", lw=1.0, ls="--", hatch="xx", zorder=11))
    ax.plot(x, y, marker="*", color="#f0abfc", markersize=9.2, markeredgecolor="#111", markeredgewidth=0.8, zorder=16)
    if name:
        lbl(ax, font, x, y, name, color="#f5d0fe", fs=7.5, dx=dx, dy=dy, ha=ha, zorder=17)


def save_png(fig, out_path):
    tmp = out_path + ".tmp.png"
    fig.savefig(tmp, facecolor=fig.get_facecolor())
    plt.close(fig)
    im = Image.open(tmp).convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
    im.save(out_path, format="PNG", optimize=True)
    os.remove(tmp)


def main():
    ensure_data()
    f_sans, f_bold, f_serif = get_fonts()
    plt.rcParams["axes.unicode_minus"] = False

    with open(os.path.join(CACHE_DIR, "coastline.geojson"), "r", encoding="utf-8") as f:
        coast = json.load(f)
    with open(os.path.join(CACHE_DIR, "rivers.geojson"), "r", encoding="utf-8") as f:
        rivers = json.load(f)

    # =========================================================================
    # 图一：第三次世界大战东亚与西太战区态势图 (2075 - 2084)
    # =========================================================================
    lon0, lon1, lat0, lat1 = 102.0, 142.0, 14.0, 42.5
    img1 = load_crop(lon0, lon1, lat0, lat1)

    fig, ax = plt.subplots(figsize=(16.0, 12.0), dpi=160)
    fig.patch.set_facecolor("#0b111b")
    ax.set_facecolor("#0b111b")
    ax.imshow(img1, extent=[lon0, lon1, lat0, lat1], origin="upper", aspect="auto")
    plot_geojson(ax, rivers, lon0, lon1, lat0, lat1, color="#3b82f6", lw=0.9, alpha=0.82)
    plot_geojson(ax, coast, lon0, lon1, lat0, lat1, color="#111923", lw=0.58, alpha=0.85)

    lbl(ax, f_serif, 123.3, 35.0, "黄 海 浅 滩", color="#a5f3fc", fs=8.8, ha="center", alpha=0.82)
    lbl(ax, f_serif, 124.2, 28.6, "东 海 陆 架", color="#a5f3fc", fs=8.8, ha="center", alpha=0.8)
    lbl(ax, f_serif, 115.2, 15.6, "南 海 深 海 盆", color="#67e8f9", fs=9.4, ha="center", alpha=0.85)
    lbl(ax, f_serif, 134.5, 21.5, "菲  律  宾  海", color="#93c5fd", fs=11.0, ha="center", alpha=0.55)
    lbl(ax, f_serif, 108.6, 32.8, "秦 巴 山 脉", color="#e2e8f0", fs=8.6, ha="center", alpha=0.7)
    lbl(ax, f_serif, 110.2, 25.0, "南  岭", color="#e2e8f0", fs=8.6, ha="center", alpha=0.7)

    # 1. 浅海智能水雷禁航区（30-70m陆架）
    shelf_poly = [(118.0, 39.8), (124.8, 39.2), (125.6, 33.0), (124.2, 27.5), (120.5, 25.2), (119.5, 26.8), (121.8, 31.2), (120.2, 35.8)]
    draw_poly(ax, shelf_poly, "#06b6d4", "#22d3ee", 0.16, 1.0, ls=":", hatch="..")

    # 2. 南海深海盆潜航器堡垒海区（自然轮廓）
    scs_poly = [(110.4, 14.5), (116.5, 14.2), (119.5, 16.0), (119.4, 20.0), (114.2, 19.8), (110.6, 18.2)]
    draw_poly(ax, scs_poly, "#0284c7", "#38bdf8", 0.21, 1.2, ls="--")

    # 3. 川渝—云贵“新三线”完好重工总后方（自然盆地高原轮廓）
    s3_rear = [(102.5, 31.8), (105.2, 33.2), (108.5, 32.0), (109.2, 28.5), (108.0, 25.0), (103.5, 24.6), (102.2, 28.0)]
    draw_poly(ax, s3_rear, "#22c55e", "#4ade80", 0.21, 1.4, hatch="//")
    lbl(ax, f_serif, 105.4, 28.6, "新三线重工总后方", color="#bbf7d0", fs=8.9, ha="center")

    # 内陆后勤重载铁路线
    draw_railway(ax, [(104.1, 30.6), (106.5, 29.5), (114.3, 30.6), (117.3, 31.8)], color="#fde047", lw=1.4, step=1.2)
    draw_railway(ax, [(107.8, 33.9), (113.6, 34.7), (117.0, 36.6)], color="#fde047", lw=1.4, step=1.2)
    draw_railway(ax, [(106.6, 26.6), (113.0, 28.2), (115.9, 28.7)], color="#fde047", lw=1.4, step=1.2)

    # 4. IPATO 三处河口登陆桥头堡口袋
    yz_pocket = [(121.9, 32.0), (119.8, 31.7), (119.6, 30.2), (120.6, 29.7), (122.1, 29.9), (122.2, 31.3)]
    draw_poly(ax, yz_pocket, "#f43f5e", "#fb7185", 0.35, 1.2)
    draw_barbed(ax, [(121.8, 32.0), (119.8, 31.7), (119.6, 30.2), (120.6, 29.7), (122.0, 29.9)], color="#fda4af", lw=2.0, spacing=0.75, barb=0.35, side=-1.0)

    prd_pocket = [(114.5, 22.4), (113.2, 23.1), (112.9, 22.1), (114.2, 21.9)]
    draw_poly(ax, prd_pocket, "#f43f5e", "#fb7185", 0.35, 1.2)
    draw_barbed(ax, [(114.5, 22.4), (113.2, 23.1), (112.9, 22.1)], color="#fda4af", lw=2.0, spacing=0.65, barb=0.32, side=1.0)

    jd_pocket = [(120.5, 36.1), (120.3, 37.5), (122.6, 37.4), (122.4, 36.7)]
    draw_poly(ax, jd_pocket, "#f43f5e", "#fb7185", 0.35, 1.2)
    draw_barbed(ax, [(120.5, 36.1), (120.3, 37.5)], color="#fda4af", lw=2.0, spacing=0.6, barb=0.32, side=-1.0)

    draw_barbed(ax, [(126.1, 37.9), (128.9, 38.5)], color="#fb7185", lw=2.4, spacing=0.7, barb=0.38, side=1.0)

    # 5. 浙闽地下反舰筑垒海岸与第一岛链
    draw_crenellated(ax, [(121.3, 29.0), (120.3, 27.1), (119.1, 25.1), (117.1, 23.5)], col="#f97316", lw=2.3, step=0.75, depth=0.34)
    lbl(ax, f_bold, 121.0, 26.2, "浙闽反舰筑垒带", color="#fdba74", fs=7.6, ha="left")

    ax.plot([130.2, 128.5, 127.5, 125.0, 122.0, 121.2], [32.2, 28.5, 26.2, 24.5, 21.2, 18.0], color="#c084fc", lw=2.0, ls="--", zorder=8)

    # 6. 皖南深隧战术预示机与隐蔽光纤
    ax.plot([118.2, 119.7], [30.1, 30.9], color="#fde047", lw=2.5, ls="-", zorder=13)
    pt_lbl(ax, f_bold, 118.2, 30.1, "皖南深隧", marker="h", mcol="#fde047", ms=8.5, tcol="#fef08a", fs=7.9, dx=-0.6, dy=-0.6, ha="right")

    # 7. 战术核爆点（极简地名）
    draw_nuke_burst(ax, f_bold, 127.8, 26.5, "冲绳", r=0.65, dx=0.8, dy=0.1)
    draw_nuke_burst(ax, f_bold, 129.7, 33.1, "佐世保", r=0.65, dx=0.8, dy=-0.2)
    draw_nuke_burst(ax, f_sans, 120.1, 27.4, "", r=0.5)
    draw_nuke_burst(ax, f_sans, 120.2, 36.6, "", r=0.5)

    # 8. 战役机动宽箭头
    draw_arrow(ax, (127.2, 27.2), (122.2, 30.8), col="#60a5fa", rad=0.12, tw=2.2, hw=6.5)
    draw_arrow(ax, (129.0, 33.5), (122.6, 36.9), col="#60a5fa", rad=-0.12, tw=2.0, hw=6.2)
    draw_arrow(ax, (120.5, 17.5), (114.6, 22.0), col="#60a5fa", rad=-0.15, tw=2.0, hw=6.2)

    draw_arrow(ax, (112.5, 17.8), (124.8, 20.4), col="#22d3ee", rad=-0.08, tw=2.3, hw=6.8)
    draw_arrow(ax, (116.5, 18.5), (127.2, 25.0), col="#22d3ee", rad=0.12, tw=1.8, hw=5.8)

    draw_arrow(ax, (115.4, 31.2), (120.6, 31.1), col="#facc15", rad=0.05, tw=2.5, hw=7.2)
    draw_arrow(ax, (117.5, 36.5), (121.2, 37.0), col="#facc15", rad=0.05, tw=2.1, hw=6.4)
    draw_arrow(ax, (113.0, 25.4), (113.7, 22.8), col="#facc15", rad=0.05, tw=2.1, hw=6.4)

    # 9. 北约式部队番号框（彻底错开地形字标）
    draw_nato_unit(ax, f_bold, 128.0, 36.3, "美韩第8集群", side="ipato", utype="mech", w=1.55, h=0.82, dy_lbl=-1.0)
    draw_nato_unit(ax, f_bold, 123.6, 31.9, "第3无人军", side="ipato", utype="armor", w=1.45, h=0.80, dy_lbl=0.82)
    draw_nato_unit(ax, f_bold, 132.5, 27.8, "第7特混舰队", side="ipato", utype="fleet", w=1.6, h=0.82, dy_lbl=0.82)
    draw_nato_unit(ax, f_bold, 116.2, 21.0, "两栖登陆群", side="ipato", utype="fleet", w=1.5, h=0.80, dy_lbl=-1.0)

    draw_nato_unit(ax, f_bold, 126.8, 39.7, "北方坑道兵团", side="east", utype="inf", w=1.55, h=0.82, dy_lbl=0.82)
    draw_nato_unit(ax, f_bold, 116.2, 32.4, "皖鄂反击集群", side="east", utype="armor", w=1.6, h=0.82, dy_lbl=0.82)
    draw_nato_unit(ax, f_bold, 117.2, 36.8, "鲁中守备军", side="east", utype="mech", w=1.5, h=0.80, dy_lbl=0.82)
    draw_nato_unit(ax, f_bold, 113.2, 26.3, "南岭集群", side="east", utype="mech", w=1.45, h=0.80, dy_lbl=0.82)

    # 10. 密集而克制的战役城市、海峡与基地点位
    pts1 = [
        (109.5, 18.2, "三亚/榆林", "^", "#22d3ee", 6.5, -0.6, -0.7, "right"),
        (110.4, 21.2, "湛江", "^", "#22d3ee", 4.8, -0.6, 0.3, "right"),
        (121.4, 20.1, "巴士海峡", "P", "#22d3ee", 6.2, 0.7, -0.9, "left"),
        (126.6, 25.4, "宫古海峡", "o", "#22d3ee", 4.8, 0.7, -0.7, "left"),
        (121.5, 31.2, "上海", "o", "#fda4af", 4.4, 0.6, 0.2, "left"),
        (120.2, 30.3, "杭州", "o", "#fda4af", 4.2, 0.6, -0.4, "left"),
        (118.8, 32.1, "南京", "o", "#fde047", 4.4, -0.5, 0.5, "right"),
        (114.3, 30.6, "武汉", "o", "#fde047", 4.8, -0.6, -0.5, "right"),
        (119.3, 26.1, "福州", "o", "#fdba74", 4.2, -0.5, 0.3, "right"),
        (118.1, 24.5, "厦门", "o", "#fdba74", 4.2, -0.5, 0.3, "right"),
        (113.3, 23.1, "广州", "o", "#fda4af", 4.4, -0.6, 0.4, "right"),
        (114.1, 22.3, "深圳/香港", "o", "#fda4af", 4.2, 0.7, -0.2, "left"),
        (120.4, 36.1, "青岛", "o", "#fda4af", 4.4, -0.6, -0.5, "right"),
        (121.4, 37.5, "烟台", "o", "#fda4af", 4.2, 0.6, 0.5, "left"),
        (121.2, 38.8, "旅顺", "^", "#fde047", 5.0, -0.6, 0.4, "right"),
        (104.1, 30.6, "成都", "D", "#4ade80", 5.6, -0.6, 0.5, "right"),
        (106.5, 29.5, "重庆", "D", "#4ade80", 5.4, 0.6, 0.3, "left"),
        (106.6, 26.6, "贵安", "D", "#4ade80", 5.4, 0.6, -0.3, "left"),
        (107.8, 33.9, "秦岭", "h", "#facc15", 6.0, -0.6, 0.6, "right"),
        (113.5, 37.8, "太行", "D", "#facc15", 5.8, -0.6, 0.5, "right"),
        (125.7, 39.0, "平壤", "o", "#fde047", 4.4, -0.6, 0.2, "right"),
        (127.0, 37.5, "首尔", "o", "#93c5fd", 4.4, -0.6, -0.4, "right"),
        (129.0, 35.1, "釜山", "^", "#60a5fa", 4.8, 0.6, -0.3, "left"),
        (132.5, 34.2, "吴港", "^", "#60a5fa", 4.8, -0.4, 0.7, "center"),
        (139.7, 35.3, "横须贺", "^", "#60a5fa", 5.6, -0.6, 0.7, "right"),
        (121.0, 14.6, "马尼拉", "^", "#60a5fa", 4.8, 0.7, 0.2, "left"),
    ]
    for x, y, txt, mk, col, ms, dx, dy, ha in pts1:
        pt_lbl(ax, f_bold, x, y, txt, marker=mk, mcol=col, ms=ms, tcol="#f8fafc", fs=7.3, dx=dx, dy=dy, ha=ha)

    ax.set_xlim(lon0, lon1)
    ax.set_ylim(lat0, lat1)
    xticks = np.arange(105, 143, 5)
    yticks = np.arange(15, 43, 5)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xticklabels([f"{x}°E" for x in xticks], fontproperties=f_sans, fontsize=8.2, color="#cbd5e1")
    ax.set_yticklabels([f"{y}°N" for y in yticks], fontproperties=f_sans, fontsize=8.2, color="#cbd5e1")
    ax.grid(True, linestyle=":", linewidth=0.55, alpha=0.35, color="#cbd5e1")
    for sp in ax.spines.values():
        sp.set_edgecolor("#94a3b8")
        sp.set_linewidth(1.1)

    ax.set_title("第三次世界大战东亚与西太战区态势图 (2075–2084)：浅海雷场、百公里桥头堡、巴士突围与皖南反击", fontproperties=f_serif, fontsize=13.4, color="#f8fafc", pad=10)

    legs1 = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#f43f5e", alpha=0.7, markersize=8, lw=0, label="IPATO河口桥头堡占领区及前线"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#06b6d4", alpha=0.5, markersize=8, lw=0, label="30–70m浅海智能水雷禁航区"),
        Line2D([0], [0], color="#f97316", lw=2.3, label="浙闽花岗岩地下反舰筑垒海岸"),
        Line2D([0], [0], marker="h", color="w", markerfacecolor="#fde047", markeredgecolor="#111", markersize=8.5, lw=0, label="皖南深隧战术预示机及隐蔽光纤"),
        Line2D([0], [0], color="#60a5fa", lw=2.8, label="IPATO两栖登陆方向及合成军/舰队"),
        Line2D([0], [0], color="#facc15", lw=2.8, label="2083–2084中方战略反攻方向及兵团"),
        Line2D([0], [0], color="#22d3ee", lw=2.4, label="南海深盆猎杀潜航器（XLUUV）突围线"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#f0abfc", markeredgecolor="#111", markersize=9, lw=0, label="2077–2079战术核爆与辐射隔离带"),
    ]
    l1 = ax.legend(handles=legs1, loc="lower right", ncol=1, prop=f_sans, fontsize=7.8,
                   framealpha=0.93, facecolor="#0b111b", edgecolor="#475569", labelcolor="#f1f5f9")
    l1.set_zorder(25)
    fig.tight_layout()
    save_png(fig, os.path.join(OUT_DIR, "1_东亚沿海地形水深与西太战役态势图.png"))

    # =========================================================================
    # 图二：第三次世界大战亚欧大陆与印太全局战役态势图 (2075 - 2084)
    # =========================================================================
    lon0, lon1, lat0, lat1 = 12.0, 168.0, -5.0, 70.0
    img2 = load_crop(lon0, lon1, lat0, lat1)

    fig, ax = plt.subplots(figsize=(18.0, 10.4), dpi=160)
    fig.patch.set_facecolor("#0b111b")
    ax.set_facecolor("#0b111b")
    ax.imshow(img2, extent=[lon0, lon1, lat0, lat1], origin="upper", aspect="auto")
    plot_geojson(ax, rivers, lon0, lon1, lat0, lat1, color="#3b82f6", lw=0.65, alpha=0.75)
    plot_geojson(ax, coast, lon0, lon1, lat0, lat1, color="#111923", lw=0.5, alpha=0.82)

    # 自然地形轮廓（有机多边形，杜绝生硬方框）
    draw_poly(ax, [(61.5, 58.5), (67.0, 57.2), (78.0, 57.0), (88.0, 58.2), (89.5, 62.5), (84.0, 64.8), (68.0, 64.8), (61.0, 62.0)],
              "#38bdf8", "#7dd3fc", 0.14, 0.9, ls=":", hatch="..")
    lbl(ax, f_serif, 75.5, 61.2, "西 西 伯 利 亚 泥 沼", color="#bae6fd", fs=8.8, ha="center")

    draw_poly(ax, [(70.0, 35.2), (76.0, 32.5), (83.5, 28.2), (92.5, 27.8), (95.5, 30.2), (93.5, 33.2), (83.0, 34.5), (74.5, 37.0)],
              "#94a3b8", "#cbd5e1", 0.21, 1.0, hatch="//")
    lbl(ax, f_serif, 83.5, 31.6, "喜 马 拉 雅 屏 障", color="#e2e8f0", fs=8.6, ha="center")

    # 新三线完好总后方与哈萨克楚-萨雷苏铀矿决战区
    draw_poly(ax, [(94.5, 40.5), (103.5, 38.2), (110.0, 34.8), (109.5, 25.2), (101.0, 24.5), (98.0, 31.5), (93.8, 38.5)],
              "#22c55e", "#4ade80", 0.22, 1.3, hatch="//")
    draw_poly(ax, [(63.8, 43.8), (66.8, 42.4), (71.5, 43.0), (72.0, 45.8), (68.5, 46.8), (64.2, 46.0)],
              "#f59e0b", "#fbbf24", 0.37, 1.4)
    lbl(ax, f_bold, 67.8, 40.8, "楚-萨雷苏铀矿区 [U]", color="#fde047", fs=7.8, ha="center")

    # 战略补给铁路线（支撑草原铀矿会战）
    draw_railway(ax, [(108.9, 34.3), (98.5, 39.7), (87.6, 43.8), (82.6, 45.2), (69.0, 45.0)], color="#fde047", lw=1.6, step=2.4, tlen=0.55)
    draw_railway(ax, [(82.9, 55.0), (104.3, 52.3), (127.5, 50.2), (131.9, 43.1)], color="#fde047", lw=1.4, step=2.8, tlen=0.5)

    for pk in [
        [(122.0, 32.0), (119.5, 31.6), (119.6, 30.0), (122.1, 29.9)],
        [(114.5, 22.4), (113.0, 23.1), (112.9, 22.0)],
        [(120.4, 36.1), (120.3, 37.5), (122.5, 37.4)],
    ]:
        draw_poly(ax, pk, "#f43f5e", "#fb7185", 0.38, 1.1)

    draw_barbed(ax, [(21.0, 55.5), (24.5, 50.5), (27.5, 45.5)], color="#fb7185", lw=2.2, spacing=2.2, barb=0.95, side=1.0)
    draw_barbed(ax, [(126.0, 37.9), (129.0, 38.5)], color="#fb7185", lw=2.2, spacing=1.4, barb=0.8, side=1.0)

    ax.plot([142, 150, 157, 167], [44, 46.5, 50.8, 53.5], color="#c084fc", lw=1.9, ls="--", zorder=8)
    ax.plot([130, 127.8, 122, 121], [32.5, 26.5, 21, 14.5], color="#c084fc", lw=1.9, ls="--", zorder=8)
    ax.plot([140, 142, 144.8, 145], [34.5, 26, 13.4, 2], color="#c084fc", lw=1.5, ls=":", zorder=8)

    for zx, zy, zt in [(88.5, 11.8, "孟加拉湾破交区"), (62.5, 15.0, "阿拉伯海破交区"), (135.0, 18.0, "西太深水破交区")]:
        ax.add_patch(Ellipse((zx, zy), 12.5, 6.8, fc="#06b6d422", ec="#22d3ee", lw=1.0, ls="--", zorder=5))
        lbl(ax, f_sans, zx, zy, zt, color="#67e8f9", fs=7.4, ha="center")

    # 战役机动宽箭头
    draw_arrow(ax, (39.0, 50.2), (63.2, 46.2), col="#60a5fa", rad=-0.08, tw=3.0, hw=8.2)
    draw_arrow(ax, (147.5, 45.5), (157.8, 52.2), col="#60a5fa", rad=-0.15, tw=2.0, hw=6.2)
    draw_arrow(ax, (166.5, 55.5), (159.8, 53.4), col="#60a5fa", rad=0.15, tw=2.0, hw=6.2)
    draw_arrow(ax, (132.0, 28.5), (122.4, 30.8), col="#60a5fa", rad=0.12, tw=2.3, hw=6.8)

    draw_arrow(ax, (84.0, 45.0), (71.8, 45.2), col="#facc15", rad=0.06, tw=3.0, hw=8.2)
    draw_arrow(ax, (66.0, 48.0), (48.0, 50.2), col="#fde047", rad=-0.12, tw=2.2, hw=6.8)
    draw_arrow(ax, (108.0, 31.0), (121.0, 31.0), col="#facc15", rad=0.06, tw=2.6, hw=7.4)
    draw_arrow(ax, (107.5, 26.5), (113.8, 22.6), col="#facc15", rad=-0.08, tw=2.1, hw=6.4)

    draw_arrow(ax, (113.0, 17.5), (129.0, 19.5), col="#22d3ee", rad=-0.08, tw=2.1, hw=6.2)
    draw_arrow(ax, (96.0, 15.5), (89.5, 12.5), col="#22d3ee", rad=0.1, tw=1.7, hw=5.4)

    # 北约式集团军/舰队番号框
    draw_nato_unit(ax, f_bold, 19.5, 52.2, "欧洲东线集群", side="ipato", utype="mech", w=4.6, h=2.2, echelon="XXXX", dy_lbl=-2.5)
    draw_nato_unit(ax, f_bold, 46.5, 52.2, "伏尔加无人军群", side="ipato", utype="armor", w=5.0, h=2.2, echelon="XXXX", dy_lbl=2.2)
    draw_nato_unit(ax, f_bold, 138.0, 25.5, "西太联合舰队", side="ipato", utype="fleet", w=4.8, h=2.2, echelon="XXXX", dy_lbl=-2.5)
    draw_nato_unit(ax, f_bold, 153.0, 44.0, "北太特混群", side="ipato", utype="fleet", w=4.5, h=2.1, echelon="XXX", dy_lbl=-2.4)

    draw_nato_unit(ax, f_bold, 77.5, 49.0, "中亚草原方面军", side="east", utype="armor", w=5.0, h=2.2, echelon="XXXX", dy_lbl=2.2)
    draw_nato_unit(ax, f_bold, 114.2, 34.2, "中原预备方面军", side="east", utype="armor", w=5.0, h=2.2, echelon="XXXX", dy_lbl=2.2)
    draw_nato_unit(ax, f_bold, 126.5, 41.4, "东北—半岛集群", side="east", utype="mech", w=4.8, h=2.1, echelon="XXXX", dy_lbl=2.1)

    # 战术核爆区与沉船淤塞海峡（极简地名！）
    for nx, ny, ntxt, dx, dy, ha in [
        (23.0, 54.1, "苏瓦乌基", 1.5, 2.0, "left"),
        (55.0, 51.5, "奥伦堡", 1.2, -2.4, "center"),
        (82.6, 45.2, "阿拉山口", 1.6, 2.2, "left"),
        (128.5, 29.5, "九州—冲绳", 1.8, 1.4, "left"),
        (144.8, 13.4, "关岛", 1.8, -0.4, "left"),
    ]:
        draw_nuke_burst(ax, f_bold, nx, ny, ntxt, r=1.8, dx=dx, dy=dy, ha=ha)

    for sx, sy, stxt, dx, dy, ha in [
        (32.5, 29.9, "苏伊士", -1.6, 1.5, "right"),
        (43.3, 12.6, "曼德海峡", -1.6, -1.6, "right"),
        (102.2, 2.5, "马六甲海峡", -1.8, -1.5, "right"),
    ]:
        ax.add_patch(Circle((sx, sy), 2.0, fc="#ef444445", ec="#ef4444", lw=1.3, zorder=12))
        pt_lbl(ax, f_bold, sx, sy, stxt, marker="X", mcol="#ef4444", ms=7.0, tcol="#fca5a5", fs=7.5, dx=dx, dy=dy, ha=ha)

    pts2 = [
        (98.5, 39.7, "祁连统帅部", "h", "#facc15", 7.0, -1.2, 1.8, "center"),
        (104.5, 30.6, "川渝新三线", "D", "#4ade80", 6.2, -1.4, -1.5, "right"),
        (118.2, 30.1, "皖南深隧", "h", "#fde047", 6.6, -1.4, -1.2, "right"),
        (109.5, 18.2, "三亚", "^", "#22d3ee", 6.0, -1.2, -1.0, "right"),
        (158.6, 53.0, "彼得罗巴甫洛夫斯克", "X", "#34d399", 6.6, -1.8, 2.2, "right"),
        (131.9, 43.1, "海参崴", "^", "#fde047", 5.2, 1.4, -0.4, "left"),
        (82.9, 55.0, "新西伯利亚", "o", "#fde047", 4.8, 1.4, 0.8, "left"),
        (71.4, 51.2, "阿斯塔纳", "o", "#fde047", 4.6, -1.4, 0.8, "right"),
        (44.5, 48.7, "伏尔加格勒", "o", "#fda4af", 4.6, -1.4, -1.0, "right"),
        (37.6, 55.7, "莫斯科", "o", "#cbd5e1", 4.8, -1.2, 1.3, "right"),
        (33.1, 68.8, "摩尔曼斯克", "^", "#cbd5e1", 5.0, 1.4, -0.5, "left"),
        (102.0, 68.5, "泰梅尔雷达站", "^", "#facc15", 5.6, 1.4, -0.4, "left"),
        (139.7, 35.3, "横须贺", "^", "#60a5fa", 5.2, 1.4, 0.5, "left"),
        (72.8, 19.0, "孟买", "s", "#38bdf8", 4.8, 1.3, 0.3, "left"),
        (72.4, -3.6, "迪戈加西亚", "^", "#60a5fa", 5.4, 1.4, 0.3, "left"),
    ]
    for x, y, txt, mk, col, ms, dx, dy, ha in pts2:
        pt_lbl(ax, f_bold, x, y, txt, marker=mk, mcol=col, ms=ms, tcol="#f8fafc", fs=7.4, dx=dx, dy=dy, ha=ha)

    ax.set_xlim(lon0, lon1)
    ax.set_ylim(lat0, lat1)
    xticks = np.arange(20, 165, 20)
    yticks = np.arange(0, 70, 15)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xticklabels([f"{x}°E" for x in xticks], fontproperties=f_sans, fontsize=8.2, color="#cbd5e1")
    ax.set_yticklabels([f"{y}°N" for y in yticks], fontproperties=f_sans, fontsize=8.2, color="#cbd5e1")
    ax.grid(True, linestyle=":", linewidth=0.55, alpha=0.35, color="#cbd5e1")
    for sp in ax.spines.values():
        sp.set_edgecolor("#94a3b8")
        sp.set_linewidth(1.1)

    ax.set_title("第三次世界大战亚欧大陆与印太全局战役态势图 (2075–2084)：北纬50度草原会战、盲海破交与海峡锁死", fontproperties=f_serif, fontsize=14.0, color="#f8fafc", pad=10)

    legs2 = [
        Line2D([0], [0], color="#60a5fa", lw=3.0, label="IPATO主攻方向及集团军/舰队部署"),
        Line2D([0], [0], color="#facc15", lw=3.0, label="东方西援及2083–2084全线战略反攻方向"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#22c55e", alpha=0.65, markersize=8, lw=0, label="全程完好“新三线”地下重工总后方"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#f59e0b", alpha=0.8, markersize=8, lw=0, label="哈萨克楚-萨雷苏天然铀矿决战区 [U]"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#f0abfc", markeredgecolor="#111", markersize=9, lw=0, label="2077–2079战术核爆与强辐射隔离带"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor="#ef4444", markeredgecolor="#111", markersize=7.5, lw=0, label="沉船与水雷物理淤塞的国际海峡"),
        Line2D([0], [0], color="#22d3ee", lw=2.0, ls="--", label="无卫星大洋自主猎杀潜航器破交海区"),
        Line2D([0], [0], color="#fde047", lw=1.6, label="内陆欧亚战略后勤重载铁路"),
    ]
    l2 = ax.legend(handles=legs2, loc="lower left", ncol=2, prop=f_sans, fontsize=7.9,
                   framealpha=0.93, facecolor="#0b111b", edgecolor="#475569", labelcolor="#f1f5f9")
    l2.set_zorder(25)
    fig.tight_layout()
    save_png(fig, os.path.join(OUT_DIR, "2_第三次世界大战亚欧大陆与边缘海全局战役态势图.png"))
    print("三战两幅战役态势图（Round 2）绘制完成。")


if __name__ == "__main__":
    main()
