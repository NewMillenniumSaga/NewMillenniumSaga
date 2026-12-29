#!/usr/bin/env python3
"""
绘制《01_阵营与地缘格局/全球南方与资源飞地》博物馆级战略地图：
- 地图/美洲与非洲资源飞地、铁路命脉与地理阀门图.png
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


def pt_lbl(ax, font, x, y, text, marker="o", mcol="#facc15", ms=5.4, tcol="#f8fafc", fs=7.5, dx=1.3, dy=0.0, ha="left", leader=False, zorder=15):
    ax.plot(x, y, marker=marker, color=mcol, markersize=ms, markeredgecolor="#111827", markeredgewidth=0.85, zorder=zorder)
    if leader:
        ax.plot([x, x + dx * 0.85], [y, y + dy * 0.85], color=mcol, lw=0.75, alpha=0.85, zorder=zorder - 1)
    if text:
        lbl(ax, font, x, y, text, color=tcol, fs=fs, dx=dx, dy=dy, ha=ha, zorder=zorder + 1)


def draw_poly(ax, coords, fc, ec, alpha_f=0.25, lw=1.2, ls="-", hatch=None, zorder=5):
    pts = np.asarray(coords, dtype=float)
    p = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, lw=lw, ls=ls, hatch=hatch, zorder=zorder)
    p.set_alpha(alpha_f)
    ax.add_patch(p)
    ring = np.vstack([pts, pts[0]])
    ax.plot(ring[:, 0], ring[:, 1], color=ec, lw=lw, ls=ls, alpha=0.88, zorder=zorder + 0.2)


def draw_railway(ax, pts, color="#fde047", lw=1.8, step=1.8, tlen=0.55, zorder=8):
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
            ax.plot([c[0] - n[0], c[0] + n[0]], [c[1] - n[1], c[1] + n[1]], color=color, lw=0.9, zorder=zorder + 0.2)


def draw_barbed(ax, pts, color="#f43f5e", lw=2.1, spacing=2.0, barb=1.0, zorder=10):
    arr = np.asarray(pts, dtype=float)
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


def main():
    ensure_data()
    f_sans, f_bold, f_serif = get_fonts()
    plt.rcParams["axes.unicode_minus"] = False

    lon0, lon1, lat0, lat1 = -122.0, 52.0, -45.0, 44.0
    img = load_crop(lon0, lon1, lat0, lat1)

    with open(os.path.join(CACHE_DIR, "coastline.geojson"), "r", encoding="utf-8") as f:
        coast = json.load(f)
    with open(os.path.join(CACHE_DIR, "rivers.geojson"), "r", encoding="utf-8") as f:
        rivers = json.load(f)
    with open(os.path.join(CACHE_DIR, "submarine_cables.json"), "r", encoding="utf-8") as f:
        cables = json.load(f)

    fig, ax = plt.subplots(figsize=(16.8, 10.6), dpi=160)
    fig.patch.set_facecolor("#0b111b")
    ax.set_facecolor("#0b111b")
    ax.imshow(img, extent=[lon0, lon1, lat0, lat1], origin="upper", aspect="auto")
    plot_geojson(ax, rivers, lon0, lon1, lat0, lat1, color="#3b82f6", lw=0.7, alpha=0.78)
    plot_geojson(ax, coast, lon0, lon1, lat0, lat1, color="#111923", lw=0.5, alpha=0.82)
    plot_geojson(ax, cables, lon0, lon1, lat0, lat1, color="#22d3ee", lw=0.72, alpha=0.56, zorder=4)

    lbl(ax, f_serif, -34.0, 14.0, "北  大  西  洋", color="#93c5fd", fs=11.0, ha="center", alpha=0.55)
    lbl(ax, f_serif, -20.0, -24.0, "南  大  西  洋", color="#93c5fd", fs=11.0, ha="center", alpha=0.55)
    lbl(ax, f_serif, -100.0, -14.0, "东  太  平  洋", color="#93c5fd", fs=10.5, ha="center", alpha=0.55)
    lbl(ax, f_serif, -60.0, -4.0, "亚 马 孙 盆 地", color="#cbd5e1", fs=9.2, ha="center", alpha=0.6)
    lbl(ax, f_serif, 22.0, 20.0, "撒 哈 拉 沙 漠", color="#cbd5e1", fs=9.8, ha="center", alpha=0.6)
    lbl(ax, f_serif, 22.5, -1.5, "刚果雨林盆地", color="#cbd5e1", fs=8.8, ha="center", alpha=0.65)

    # 1. 有机自然轮廓多边形（摒弃方框）
    # 墨西哥北境缓冲带
    draw_poly(ax, [(-116.5, 32.2), (-106.0, 31.5), (-97.5, 25.8), (-100.5, 23.8), (-109.5, 24.5), (-115.0, 28.5)], "#38bdf8", "#7dd3fc", 0.20, 1.1, ls="--")
    lbl(ax, f_sans, -106.5, 28.0, "墨北缓冲带", color="#bae6fd", fs=7.7, ha="center")

    # 安第斯锂三角飞地
    draw_poly(ax, [(-69.5, -25.8), (-66.2, -26.8), (-65.0, -22.5), (-66.8, -19.2), (-69.3, -20.5)], "#34d399", "#6ee7b7", 0.36, 1.4)
    lbl(ax, f_bold, -63.8, -21.6, "安第斯锂三角 [Li]", color="#6ee7b7", fs=7.8, ha="left")

    # 加丹加—赞比亚铜钴铀矿带
    draw_poly(ax, [(23.6, -12.6), (27.2, -13.6), (30.4, -12.4), (29.8, -9.5), (25.5, -9.2)], "#f59e0b", "#fbbf24", 0.36, 1.4)
    lbl(ax, f_bold, 27.2, -15.5, "加丹加—赞比亚矿带 [Cu/Co/U]", color="#fde047", fs=7.9, ha="center")

    # 西非—尼日尔三角洲后石油违约动荡区（自然轮廓）
    draw_poly(ax, [(2.5, 6.2), (6.5, 4.3), (11.5, 5.5), (14.5, 11.5), (10.5, 13.8), (4.0, 13.2)], "#ef4444", "#f87171", 0.16, 0.9, ls=":")
    lbl(ax, f_sans, 8.5, 9.6, "西非违约动荡区", color="#fca5a5", fs=7.5, ha="center")

    # 委内瑞拉—奥里诺科后石油违约区
    draw_poly(ax, [(-71.5, 8.5), (-62.0, 8.0), (-61.5, 10.6), (-68.5, 11.2)], "#ef4444", "#f87171", 0.15, 0.9, ls=":")

    # 2. 军事化人口隔离防线
    draw_barbed(ax, [(-81.2, 8.4), (-75.2, 7.8)], color="#f43f5e", lw=2.3, spacing=1.6, barb=1.1)
    lbl(ax, f_bold, -82.5, 8.1, "达连隘口防线", color="#fda4af", fs=8.0, ha="right")

    draw_barbed(ax, [(-7.5, 35.8), (4.5, 37.5), (14.5, 37.0), (23.5, 35.5)], color="#f43f5e", lw=2.1, spacing=2.6, barb=1.0)
    lbl(ax, f_bold, 7.5, 39.2, "直布罗陀—西西里隔离线", color="#fda4af", fs=7.9, ha="center")

    # 3. 战略单线铁路（带枕木刻度）
    draw_railway(ax, [(26.6, -10.9), (22.2, -11.5), (17.5, -12.2), (13.5, -12.3)], color="#fde047", lw=1.9, step=1.8, tlen=0.55)
    lbl(ax, f_bold, 19.5, -13.8, "洛比托铁路", color="#fef08a", fs=7.5, ha="center")

    draw_railway(ax, [(27.5, -11.6), (31.5, -10.0), (35.5, -8.3), (39.2, -6.8)], color="#fde047", lw=1.9, step=1.8, tlen=0.55)
    lbl(ax, f_bold, 34.8, -10.3, "坦赞铁路", color="#fef08a", fs=7.5, ha="left")

    draw_railway(ax, [(-67.5, -20.8), (-68.5, -22.8), (-70.4, -23.6)], color="#34d399", lw=2.0, step=1.2, tlen=0.45)

    for cx, cy in [(11.2, -6.0), (32.5, 29.9), (43.3, 12.6)]:
        ax.add_patch(Circle((cx, cy), 2.4, fc="#ef444438", ec="#ef4444", lw=1.3, ls="--", zorder=11))

    # 4. 极简术语标点（零遮挡、布宜诺斯艾利斯彻底避开南太平洋图例框）
    pts = [
        (11.2, -6.0, "刚果海沟", "X", "#ef4444", 7.2, -4.2, -2.8, "right", True),
        (13.6, -5.5, "大英加水坝", "^", "#fb923c", 6.5, -4.0, 2.2, "right", True),
        (15.3, -4.3, "金沙萨", "o", "#cbd5e1", 4.4, 1.4, 0.8, "left", False),
        (25.5, -10.7, "科卢韦齐", "D", "#facc15", 6.0, -1.2, 2.0, "right", False),
        (27.5, -11.7, "卢本巴希", "D", "#facc15", 6.0, 1.5, 1.5, "left", False),
        (13.5, -12.3, "洛比托", "s", "#e879f9", 5.2, -1.6, -1.4, "right", False),
        (39.2, -6.8, "达累斯萨拉姆", "s", "#fde047", 5.2, 1.6, -0.5, "left", False),
        (39.7, -4.0, "蒙巴萨", "s", "#e879f9", 5.0, 1.6, 0.8, "left", False),
        (3.4, 6.4, "拉各斯", "s", "#e879f9", 5.0, -1.5, -1.6, "right", False),
        (18.4, -33.9, "开普敦", "o", "#38bdf8", 4.8, 1.6, -0.6, "left", False),
        (32.5, 29.9, "苏伊士", "X", "#ef4444", 6.5, 1.6, 1.0, "left", False),
        (43.3, 12.6, "曼德海峡", "X", "#ef4444", 6.5, 1.6, -0.5, "left", False),
        (-79.5, 9.0, "巴拿马", "s", "#e879f9", 5.2, 1.8, 1.5, "left", False),
        (-74.1, 4.7, "波哥大", "o", "#cbd5e1", 4.4, 1.5, -0.5, "left", False),
        (-66.9, 10.5, "加拉加斯", "o", "#fca5a5", 4.5, 1.5, 1.0, "left", False),
        (-67.5, -20.3, "乌尤尼盐湖", "o", "#34d399", 4.8, 1.6, 1.0, "left", False),
        (-68.2, -23.8, "阿塔卡马", "o", "#34d399", 4.8, 1.6, -1.4, "left", False),
        (-70.4, -23.6, "安托法加斯塔", "s", "#34d399", 5.4, -1.8, -1.0, "right", False),
        (-70.1, -20.2, "伊基克", "s", "#34d399", 4.8, -1.8, 0.5, "right", False),
        (-77.0, -12.0, "利马", "o", "#cbd5e1", 4.5, -1.6, -0.3, "right", False),
        (-43.2, -22.9, "里约热内卢", "o", "#cbd5e1", 4.5, 1.6, 0.5, "left", False),
        (-46.6, -23.5, "圣保罗", "o", "#cbd5e1", 4.8, 1.6, -1.2, "left", False),
        (-58.4, -34.6, "布宜诺斯艾利斯", "o", "#cbd5e1", 4.8, 1.8, 0.6, "left", False),
    ]
    for x, y, txt, mk, col, ms, dx, dy, ha, ldr in pts:
        pt_lbl(ax, f_bold, x, y, txt, marker=mk, mcol=col, ms=ms, tcol="#f8fafc", fs=7.5, dx=dx, dy=dy, ha=ha, leader=ldr)

    ax.set_xlim(lon0, lon1)
    ax.set_ylim(lat0, lat1)
    xticks = np.arange(-120, 50, 15)
    yticks = np.arange(-45, 45, 15)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xticklabels([f"{abs(x)}°{'E' if x > 0 else ('W' if x < 0 else '')}" for x in xticks], fontproperties=f_sans, fontsize=8.2, color="#cbd5e1")
    ax.set_yticklabels([f"{abs(y)}°{'N' if y > 0 else ('S' if y < 0 else '')}" for y in yticks], fontproperties=f_sans, fontsize=8.2, color="#cbd5e1")
    ax.grid(True, linestyle=":", linewidth=0.55, alpha=0.35, color="#cbd5e1")
    for sp in ax.spines.values():
        sp.set_edgecolor("#94a3b8")
        sp.set_linewidth(1.1)

    ax.set_title("拉美与非洲飞地地缘图：达连隘口防线、安第斯高原锂飞地、中非单线铁路与刚果海沟", fontproperties=f_serif, fontsize=13.8, color="#f8fafc", pad=10)

    legs = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#34d399", alpha=0.75, markersize=8, lw=0, label="安第斯高海拔锂飞地及窄轨"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#f59e0b", alpha=0.75, markersize=8, lw=0, label="中非加丹加—赞比亚铜钴铀带"),
        Line2D([0], [0], color="#fde047", lw=2.0, label="中非单线出海铁路(洛比托/坦赞)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#facc15", markeredgecolor="#111", markersize=7, lw=0, label="科卢韦齐/卢本巴希内陆绿洲"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#fb923c", markeredgecolor="#111", markersize=7, lw=0, label="大英加水电枢纽(2051遇袭)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#e879f9", markeredgecolor="#111", markersize=6.5, lw=0, label="IPATO沿海云端托管港"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor="#ef4444", markeredgecolor="#111", markersize=7.5, lw=0, label="2058.10 刚果海沟/红海切缆点"),
        Line2D([0], [0], color="#f43f5e", lw=2.2, label="达连隘口/地中海军事隔离线"),
    ]
    # 单列置于左下角南太平洋纯空白海区（-122°W ~ -82°W），与南美大陆完全错开！
    lg = ax.legend(handles=legs, loc="lower left", ncol=1, prop=f_sans, fontsize=7.8,
                   framealpha=0.92, facecolor="#0b111b", edgecolor="#475569", labelcolor="#f1f5f9")
    lg.set_zorder(25)
    fig.tight_layout()

    out_path = os.path.join(OUT_DIR, "美洲与非洲资源飞地、铁路命脉与地理阀门图.png")
    tmp = out_path + ".tmp.png"
    fig.savefig(tmp, facecolor=fig.get_facecolor())
    plt.close(fig)
    im = Image.open(tmp).convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
    im.save(out_path, format="PNG", optimize=True)
    os.remove(tmp)
    print("全球南方飞地战略图（Round 2）绘制完成。")


if __name__ == "__main__":
    main()
