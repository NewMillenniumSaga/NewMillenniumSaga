#!/usr/bin/env python3
"""
绘制《01_阵营与地缘格局/全球南方与资源飞地》附图：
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
from matplotlib.lines import Line2D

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


def get_cjk_font():
    for p in [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
    ]:
        if os.path.exists(p):
            return font_manager.FontProperties(fname=p)
    return font_manager.FontProperties()


def plot_geojson_lines(ax, fc, lon_min, lon_max, lat_min, lat_max, color, lw, alpha=0.8):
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
            if lons.max() < lon_min or lons.min() > lon_max or lats.max() < lat_min or lats.min() > lat_max:
                continue
            jumps = np.where(np.abs(np.diff(lons)) > 90)[0]
            if len(jumps) == 0:
                ax.plot(lons, lats, color=color, lw=lw, alpha=alpha)


def callout(ax, prop, lon, lat, tlon, tlat, text, color="#ffee66", marker="o", ms=6.0, fs=8.8):
    ax.plot(lon, lat, marker=marker, color=color, markersize=ms,
            markeredgecolor="#111111", markeredgewidth=0.8, zorder=12)
    ax.annotate(
        text, xy=(lon, lat), xytext=(tlon, tlat), fontproperties=prop, fontsize=fs, color=color,
        bbox=dict(boxstyle="round,pad=0.25", fc="#10151ee2", ec=color, lw=0.8),
        arrowprops=dict(arrowstyle="-", color=color, lw=0.9, shrinkA=0, shrinkB=3), zorder=13,
    )


def main():
    ensure_data()
    prop = get_cjk_font()
    plt.rcParams["axes.unicode_minus"] = False

    hyp = np.array(Image.open(os.path.join(CACHE_DIR, "HYP_50M_SR_W.tif")))
    ob = np.array(Image.open(os.path.join(CACHE_DIR, "OB_50M", "OB_50M.tif")))
    water_mask = (hyp[:, :, 2].astype(int) - hyp[:, :, 0].astype(int) > 35) & (hyp[:, :, 1].astype(int) > 175)
    comp = hyp.copy()
    comp[water_mask] = (0.22 * hyp[water_mask] + 0.78 * ob[water_mask]).astype(np.uint8)
    h, w, _ = comp.shape

    lon0, lon1, lat0, lat1 = -118, 52, -42, 45
    x0, x1 = int((lon0 + 180) / 360 * w), int((lon1 + 180) / 360 * w)
    y0, y1 = int((90 - lat1) / 180 * h), int((90 - lat0) / 180 * h)

    with open(os.path.join(CACHE_DIR, "coastline.geojson"), "r", encoding="utf-8") as f:
        coast = json.load(f)
    with open(os.path.join(CACHE_DIR, "rivers.geojson"), "r", encoding="utf-8") as f:
        rivers = json.load(f)
    with open(os.path.join(CACHE_DIR, "submarine_cables.json"), "r", encoding="utf-8") as f:
        cables = json.load(f)

    fig, ax = plt.subplots(figsize=(15.5, 10.2), dpi=145)
    ax.imshow(comp[y0:y1, x0:x1], extent=[lon0, lon1, lat0, lat1], origin="upper", aspect="auto")
    plot_geojson_lines(ax, rivers, lon0, lon1, lat0, lat1, color="#1a58b8", lw=0.75, alpha=0.8)
    plot_geojson_lines(ax, coast, lon0, lon1, lat0, lat1, color="#1b2631", lw=0.5, alpha=0.75)
    plot_geojson_lines(ax, cables, lon0, lon1, lat0, lat1, color="#00eaff", lw=0.75, alpha=0.6)

    # 中非内陆单线出海铁路（洛比托走廊与坦赞走廊）与安第斯下山窄轨
    ax.plot([26.8, 20.0, 13.5], [-11.0, -11.8, -12.3], color="#ffd84d", lw=2.3, ls="--", zorder=9)
    ax.plot([26.8, 33.0, 39.2], [-11.0, -9.2, -6.8], color="#ffd84d", lw=2.3, ls="--", zorder=9)
    ax.plot([-67.5, -70.4], [-23.0, -23.6], color="#66ff88", lw=2.4, ls="-", zorder=9)

    callout(ax, prop, -101.0, 26.0, -115.0, 34.0, "墨西哥近岸缓冲带\n（承接自动化边缘代工与边境纵深）", "#ffbb66", "o")
    callout(ax, prop, -77.3, 8.1, -115.0, 8.0, "达连隘口雨林天险与巴拿马咽喉\n（宽仅百公里无公路：北美阻断南美难民潮终极阀门）", "#ff6666", "P", 7.2)
    callout(ax, prop, -67.5, -23.0, -56.0, -34.0, "安第斯4000米高原锂三角飞地\n（高寒荒漠天然隔绝城市，窄轨直连安托法加斯塔港）", "#66ff88", "s", 6.8)

    callout(ax, prop, -5.5, 36.0, -36.0, 37.5, "直布罗陀—西西里军事化海上防波堤", "#ff6666", "P", 7.0)
    callout(ax, prop, 11.5, -6.0, -32.0, -12.0, "西非刚果河口海底大峡谷\n（环非备份海缆束天然深沟死穴：2058切缆触发热停机）", "#ff5555", "X", 7.5)
    callout(ax, prop, 15.3, -4.3, -24.0, 4.0, "刚果盆地“金沙萨绿洲”\n（2051遭暗网转包无人机夜袭；2065铁路断绝后陷落）", "#ffd84d", "D", 6.5)
    callout(ax, prop, 26.8, -11.0, 14.0, -33.0, "中非加丹加—赞比亚铜钴与铀矿带\n（深居内陆1500km，命脉系于洛比托与坦赞两条脆弱单线铁路）", "#ffbb33", "s", 6.8)

    legend_elems = [
        Line2D([0], [0], color="#66ff88", lw=2.4, label="安第斯高海拔盐湖至太平洋深水港封闭窄轨走廊"),
        Line2D([0], [0], color="#ffd84d", lw=2.2, ls="--", label="中非矿带1500公里脆弱单线出海铁路（洛比托/坦赞线）"),
        Line2D([0], [0], color="#00eaff", lw=1.6, label="环大西洋与西非绕好望角海底光缆束"),
        Line2D([0], [0], marker="P", color="w", markerfacecolor="#ff6666", markersize=8.0, lw=0, label="北方阵营封堵人口北上的军事化地理阀门"),
    ]
    leg = ax.legend(handles=legend_elems, loc="lower left", prop=prop, framealpha=0.9, facecolor="#10151e", edgecolor="#8899aa", labelcolor="white")
    leg.set_zorder(20)

    ax.set_xlim(lon0, lon1)
    ax.set_ylim(lat0, lat1)
    ax.grid(True, linestyle=":", alpha=0.42, color="white")
    ax.set_xlabel("经度 (°)", fontproperties=prop, fontsize=10)
    ax.set_ylabel("纬度 (°)", fontproperties=prop, fontsize=10)
    ax.set_title("拉美与非洲战略地理约束图：达连隘口阀门、安第斯铁桶锂飞地、中非内陆铁路死穴与刚果海沟", fontproperties=prop, fontsize=13.0)
    fig.tight_layout()

    out_path = os.path.join(OUT_DIR, "美洲与非洲资源飞地、铁路命脉与地理阀门图.png")
    tmp = out_path + ".tmp.png"
    fig.savefig(tmp)
    plt.close(fig)
    im = Image.open(tmp).convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
    im.save(out_path, format="PNG", optimize=True)
    os.remove(tmp)
    print("美洲与非洲飞地战略图绘制完成。")


if __name__ == "__main__":
    main()
