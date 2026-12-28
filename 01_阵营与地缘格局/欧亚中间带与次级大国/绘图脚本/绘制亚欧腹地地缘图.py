#!/usr/bin/env python3
"""
绘制《01_阵营与地缘格局/欧亚中间带与次级大国》附图：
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

    lon0, lon1, lat0, lat1 = 18, 98, 10, 65
    x0, x1 = int((lon0 + 180) / 360 * w), int((lon1 + 180) / 360 * w)
    y0, y1 = int((90 - lat1) / 180 * h), int((90 - lat0) / 180 * h)

    with open(os.path.join(CACHE_DIR, "coastline.geojson"), "r", encoding="utf-8") as f:
        coast = json.load(f)
    with open(os.path.join(CACHE_DIR, "rivers.geojson"), "r", encoding="utf-8") as f:
        rivers = json.load(f)
    with open(os.path.join(CACHE_DIR, "submarine_cables.json"), "r", encoding="utf-8") as f:
        cables = json.load(f)

    fig, ax = plt.subplots(figsize=(15.5, 11.0), dpi=145)
    ax.imshow(comp[y0:y1, x0:x1], extent=[lon0, lon1, lat0, lat1], origin="upper", aspect="auto")
    plot_geojson_lines(ax, rivers, lon0, lon1, lat0, lat1, color="#1a58b8", lw=0.85, alpha=0.82)
    plot_geojson_lines(ax, coast, lon0, lon1, lat0, lat1, color="#1b2631", lw=0.55, alpha=0.75)
    plot_geojson_lines(ax, cables, lon0, lon1, lat0, lat1, color="#00eaff", lw=0.85, alpha=0.62)

    # 乌拉尔—伏尔加事实裂解断层线
    ax.plot([59.2, 58.6, 55.2, 51.2, 50.0], [64.5, 56.0, 51.5, 49.2, 46.2], color="#ffee55", lw=2.6, ls="-.", zorder=9)

    # 北纬46-52度平坦草原走廊与阿拉山口陆路干线
    ax.plot([38.0, 44.5, 55.0, 67.5], [50.0, 48.7, 50.8, 45.2], color="#ff6688", lw=2.3, ls="--", zorder=9)
    ax.plot([67.5, 82.5, 96.0], [45.2, 45.2, 40.2], color="#ffd84d", lw=2.4, ls="-", zorder=9)

    callout(ax, prop, 37.6, 55.7, 21.0, 59.5, "乌拉尔以西“西俄缓冲带”\n（受2028数字军控约束与债务重组依附）", "#ff99ff", "o")
    callout(ax, prop, 56.0, 52.0, 39.0, 54.0, "南乌拉尔奥伦堡—伏尔加下游草原缺口\n（东西俄裂解边界与平坦机动门户）", "#ffee55", "D")
    callout(ax, prop, 72.0, 60.5, 65.0, 62.2, "西西伯利亚大泥沼与冻土带（天然北翼重装禁区）", "#88eeff", "^")
    callout(ax, prop, 67.5, 44.5, 55.0, 40.2, "哈萨克楚-萨雷苏巨型天然铀矿盆地\n（四代快堆闭式核燃料循环战略后院）", "#ffbb33", "s", 6.8)
    callout(ax, prop, 82.5, 45.2, 75.5, 52.5, "阿拉山口（准噶尔门户）与伊犁河谷\n（东方连接中亚铁路、特高压与陆缆唯一咽喉）", "#ffd84d", "P", 7.0)

    callout(ax, prop, 53.0, 32.5, 47.0, 34.5, "伊朗高原与扎格罗斯山墙\n（阻隔波斯湾向中亚的陆路投送）", "#ffaa66", "^")
    callout(ax, prop, 54.5, 24.4, 56.0, 17.5, "海湾高墙“光储海水淡化算力城邦”", "#66ddff", "s")
    callout(ax, prop, 38.0, 21.5, 20.5, 22.0, "苏伊士—红海—曼德海峡海沟\n（亚欧海缆束与航运头号火药桶）", "#ff5555", "X", 7.5)

    callout(ax, prop, 81.5, 31.0, 77.0, 34.5, "青藏高原—喜马拉雅山脉绝壁\n（物理锁死中印大规模重装陆战可能）", "#ffffff", "^")
    callout(ax, prop, 80.5, 26.2, 79.5, 23.0, "恒河平原（湿球热浪与枯萎病重创的内陆割据带）", "#88ff88", "o")
    callout(ax, prop, 72.8, 19.0, 62.0, 12.5, "孟买—班加罗尔—钦奈沿海离岸算法托管飞地", "#66ddff", "o")

    legend_elems = [
        Line2D([0], [0], color="#ffee55", lw=2.4, ls="-.", label="2040s俄罗斯“乌拉尔—伏尔加”事实东西裂解断层"),
        Line2D([0], [0], color="#ffd84d", lw=2.4, label="东方—阿拉山口—哈萨克铀矿陆路能源与光缆干线"),
        Line2D([0], [0], color="#ff6688", lw=2.2, ls="--", label="北纬46°–52°伏尔加至中亚平坦草原机动走廊"),
        Line2D([0], [0], color="#00eaff", lw=1.6, label="红海—印度洋跨洲主干海底光缆束"),
    ]
    leg = ax.legend(handles=legend_elems, loc="lower left", prop=prop, framealpha=0.9, facecolor="#10151e", edgecolor="#8899aa", labelcolor="white")
    leg.set_zorder(20)

    ax.set_xlim(lon0, lon1)
    ax.set_ylim(lat0, lat1)
    ax.grid(True, linestyle=":", alpha=0.42, color="white")
    ax.set_xlabel("经度 (°E)", fontproperties=prop, fontsize=10)
    ax.set_ylabel("纬度 (°N)", fontproperties=prop, fontsize=10)
    ax.set_title("欧亚中间带与次级大国战略地形图：乌拉尔裂解线、北纬50度草原走廊、红海海沟与喜马拉雅屏障", fontproperties=prop, fontsize=13.2)
    fig.tight_layout()

    out_path = os.path.join(OUT_DIR, "亚欧腹地裂解、草原走廊与咽喉地形图.png")
    tmp = out_path + ".tmp.png"
    fig.savefig(tmp)
    plt.close(fig)
    im = Image.open(tmp).convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
    im.save(out_path, format="PNG", optimize=True)
    os.remove(tmp)
    print("欧亚腹地地缘战略图绘制完成。")


if __name__ == "__main__":
    main()
