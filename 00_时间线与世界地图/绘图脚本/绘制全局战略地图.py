#!/usr/bin/env python3
"""
绘制《00_时间线与世界地图》目录下的三幅全局战略地图：
1. 1_全球海底光缆咽喉与2058大断网态势图.png
2. 2_全球关键战略资源、飞地与核心算力掩体分布图.png
3. 3_北极大圆战略几何与无卫星预警对峙图.png

底图使用 Natural Earth 50m 陆地高程渲染图（HYP_50M_SR_W）、海底水深渲染图（OB_50M）、
海岸线/河流矢量以及 TeleGeography 全球海底光缆拓扑数据。若本地缓存不存在，将自动下载至临时缓存目录。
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
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
    ]
    for p in candidates:
        if os.path.exists(p):
            return font_manager.FontProperties(fname=p)
    return font_manager.FontProperties()


def load_composite():
    hyp = np.array(Image.open(os.path.join(CACHE_DIR, "HYP_50M_SR_W.tif")))
    ob = np.array(Image.open(os.path.join(CACHE_DIR, "OB_50M", "OB_50M.tif")))
    water_mask = (hyp[:, :, 2].astype(int) - hyp[:, :, 0].astype(int) > 35) & (hyp[:, :, 1].astype(int) > 175)
    comp = hyp.copy()
    comp[water_mask] = (0.22 * hyp[water_mask] + 0.78 * ob[water_mask]).astype(np.uint8)
    return comp


def crop_basemap(comp, lon_min, lon_max, lat_min, lat_max):
    h, w, _ = comp.shape
    x0 = max(0, int((lon_min + 180.0) / 360.0 * w))
    x1 = min(w, int((lon_max + 180.0) / 360.0 * w))
    y0 = max(0, int((90.0 - lat_max) / 180.0 * h))
    y1 = min(h, int((90.0 - lat_min) / 180.0 * h))
    return comp[y0:y1, x0:x1], [lon_min, lon_max, lat_min, lat_max]


def plot_geojson_lines(ax, fc, lon_min, lon_max, lat_min, lat_max, color, lw, alpha=0.8, ls="-"):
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
                    ax.plot(lons[start:j + 1], lats[start:j + 1], color=color, lw=lw, alpha=alpha, ls=ls)
                    start = j + 1
                ax.plot(lons[start:], lats[start:], color=color, lw=lw, alpha=alpha, ls=ls)
            else:
                ax.plot(lons, lats, color=color, lw=lw, alpha=alpha, ls=ls)


def callout(ax, prop, lon, lat, tlon, tlat, text, color="#ffee66", marker="o", ms=6.0, fs=8.8):
    ax.plot(lon, lat, marker=marker, color=color, markersize=ms,
            markeredgecolor="#111111", markeredgewidth=0.8, zorder=12)
    ax.annotate(
        text,
        xy=(lon, lat),
        xytext=(tlon, tlat),
        fontproperties=prop,
        fontsize=fs,
        color=color,
        bbox=dict(boxstyle="round,pad=0.25", fc="#10151ee0", ec=color, lw=0.8),
        arrowprops=dict(arrowstyle="-", color=color, lw=0.9, shrinkA=0, shrinkB=3),
        zorder=13,
    )


def save_optimized_png(fig, out_path):
    tmp_path = out_path + ".tmp.png"
    fig.savefig(tmp_path)
    plt.close(fig)
    im = Image.open(tmp_path).convert("RGB")
    q = im.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
    q.save(out_path, format="PNG", optimize=True)
    os.remove(tmp_path)


def main():
    ensure_data()
    prop = get_cjk_font()
    plt.rcParams["axes.unicode_minus"] = False
    comp = load_composite()

    with open(os.path.join(CACHE_DIR, "coastline.geojson"), "r", encoding="utf-8") as f:
        coast = json.load(f)
    with open(os.path.join(CACHE_DIR, "rivers.geojson"), "r", encoding="utf-8") as f:
        rivers = json.load(f)
    with open(os.path.join(CACHE_DIR, "submarine_cables.json"), "r", encoding="utf-8") as f:
        cables = json.load(f)

    # =========================================================================
    # 图一：全球海底光缆咽喉与 2058 大断网态势图
    # =========================================================================
    fig, ax = plt.subplots(figsize=(17.5, 9.2), dpi=145)
    img, ext = crop_basemap(comp, -170, 178, -56, 80)
    ax.imshow(img, extent=ext, origin="upper", aspect="auto")
    plot_geojson_lines(ax, coast, -170, 178, -56, 80, color="#1d2b3a", lw=0.45, alpha=0.7)
    plot_geojson_lines(ax, cables, -170, 178, -56, 80, color="#00eaff", lw=0.65, alpha=0.62)

    # 亚欧深埋陆路光缆内循环示意线
    land_trunks = [
        [(116.4, 39.9), (98.5, 38.8), (82.5, 45.2), (69.0, 48.0), (82.9, 55.0), (104.3, 52.3), (131.9, 43.1)],
        [(104.1, 30.6), (102.7, 25.0), (100.5, 13.8)],
    ]
    for trk in land_trunks:
        xs, ys = zip(*trk)
        ax.plot(xs, ys, color="#ffd84d", lw=2.0, ls="-", alpha=0.92, zorder=9)

    callout(ax, prop, 34.0, 27.5, 16.0, 41.0, "红海—苏伊士—曼德海峡海缆束\n（亚欧主干第一咽喉）", "#ff5555", "X", 7.5)
    callout(ax, prop, 11.5, -6.0, -34.0, -18.0, "西非刚果海底大峡谷海缆束\n（环非好望角备份环深沟死穴）", "#ff5555", "X", 7.5)
    callout(ax, prop, 121.3, 20.1, 134.0, 11.0, "吕宋—巴士海峡海缆咽喉", "#ff5555", "X", 7.5)
    callout(ax, prop, 102.5, 2.2, 82.0, -12.0, "马六甲—新加坡海缆汇束口", "#ff5555", "X", 7.5)

    callout(ax, prop, -73.8, 40.5, -112.0, 50.0, "北美东岸登陆站簇\n（长岛—新泽西—弗吉尼亚）", "#ff9944", "^", 7.0)
    callout(ax, prop, -122.5, 37.7, -162.0, 26.0, "北美西岸登陆站簇\n（加州—俄勒冈沿岸）", "#ff9944", "^", 7.0)
    callout(ax, prop, -5.2, 50.1, -46.0, 61.0, "英国康沃尔与西欧登陆站簇", "#ff9944", "^", 7.0)
    callout(ax, prop, 139.9, 35.0, 143.0, 43.0, "日本房总（千仓）/志摩登陆枢纽", "#ff9944", "^", 7.0)

    callout(ax, prop, 82.5, 45.2, 62.0, 62.0, "亚欧内陆深埋陆缆干线\n（2058大断网后仍保持区域连通）", "#ffd84d", "s", 5.8)

    legend_elems = [
        Line2D([0], [0], color="#00eaff", lw=1.6, label="跨洲与近海海底光缆网络"),
        Line2D([0], [0], color="#ffd84d", lw=2.0, label="东方与内陆欧亚深埋陆路光缆主干"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor="#ff5555", markersize=8, lw=0, label="2058“黑色七十二小时”深海切缆咽喉"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#ff9944", markersize=8, lw=0, label="2058遭爆破瘫痪的核心岸上登陆站簇"),
    ]
    leg = ax.legend(handles=legend_elems, loc="lower left", prop=prop, framealpha=0.88, facecolor="#10151e", edgecolor="#8899aa", labelcolor="white")
    leg.set_zorder(20)

    ax.set_xlim(-170, 178)
    ax.set_ylim(-56, 80)
    ax.grid(True, linestyle=":", alpha=0.38, color="white")
    ax.set_xlabel("经度 (°)", fontproperties=prop, fontsize=10)
    ax.set_ylabel("纬度 (°)", fontproperties=prop, fontsize=10)
    ax.set_title("全球海底光缆咽喉、内陆深埋陆缆与 2058 年“黑色七十二小时”大断网态势图", fontproperties=prop, fontsize=14)
    fig.tight_layout()
    save_optimized_png(fig, os.path.join(OUT_DIR, "1_全球海底光缆咽喉与2058大断网态势图.png"))

    # =========================================================================
    # 图二：全球关键战略资源、高墙飞地与核心算力掩体分布图
    # =========================================================================
    fig, ax = plt.subplots(figsize=(17.5, 9.2), dpi=145)
    img, ext = crop_basemap(comp, -170, 178, -56, 80)
    ax.imshow(img, extent=ext, origin="upper", aspect="auto")
    plot_geojson_lines(ax, rivers, -170, 178, -56, 80, color="#1e5cb8", lw=0.45, alpha=0.7)
    plot_geojson_lines(ax, coast, -170, 178, -56, 80, color="#1d2b3a", lw=0.45, alpha=0.7)

    # 乌拉尔—伏尔加前苏联空间东西裂解线
    ax.plot([59.0, 58.5, 55.0, 51.0, 50.2], [66.0, 56.0, 51.5, 49.0, 46.2], color="#ffee55", lw=2.2, ls="-.", zorder=9)

    callout(ax, prop, -82.0, 49.0, -132.0, 60.0, "劳伦琴克拉通（苏必利尔地盾）\nIPATO第一代战略级“预示机”深井群", "#ff88ff", "D", 6.8)
    callout(ax, prop, -104.8, 38.7, -148.0, 36.0, "夏延山指挥中枢与北美大平原核井带", "#ff88ff", "D", 6.2)
    callout(ax, prop, 98.5, 38.8, 92.0, 56.0, "祁连山深潜算力枢纽与河西走廊", "#ffd84d", "D", 6.8)
    callout(ax, prop, 104.5, 30.6, 114.0, 43.0, "四川盆地与云贵“新三线”地下重工群", "#ffd84d", "D", 6.8)

    callout(ax, prop, 67.5, 44.5, 44.0, 63.0, "哈萨克楚-萨雷苏天然铀矿盆地\n（东方四代快堆闭式循环燃料后院）", "#ffbb33", "s", 6.5)
    callout(ax, prop, -67.5, -23.0, -126.0, -28.0, "安第斯4000米高原锂三角\n（窄轨直连太平洋深水港的全自动飞地）", "#66ff88", "s", 6.5)
    callout(ax, prop, 26.5, -11.0, 42.0, -28.0, "中非加丹加—赞比亚铜钴带\n（深居内陆1500km，受制两条单线铁路）", "#66ff88", "s", 6.5)
    callout(ax, prop, 121.5, -2.2, 134.0, -9.0, "印尼苏拉威西/哈马黑拉红土镍钴群岛", "#66ff88", "s", 6.2)
    callout(ax, prop, 121.0, -23.5, 132.0, -43.0, "澳大利亚锂铁与奥林匹克坝铀矿大后方", "#66ddff", "s", 6.5)
    callout(ax, prop, 54.0, 24.5, 56.0, 8.0, "海湾高墙“光储海水淡化算力城邦”", "#66ddff", "o", 6.0)
    callout(ax, prop, 73.0, 19.0, 56.0, -5.0, "南亚西海岸离岸托管走廊（内陆撕裂）", "#66ddff", "o", 6.0)

    callout(ax, prop, -77.2, 8.0, -130.0, 6.0, "达连隘口雨林天险（北美阻断南美难民阀门）", "#ff6666", "P", 7.0)
    callout(ax, prop, -5.5, 36.0, -44.0, 34.0, "直布罗陀—地中海军事化防波堤", "#ff6666", "P", 7.0)

    legend_elems2 = [
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#ff88ff", markersize=7.5, lw=0, label="IPATO战略算力地盾与核心指挥掩体"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#ffd84d", markersize=7.5, lw=0, label="东方巨头“新三线”深潜算力与重工腹地"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#66ff88", markersize=7.5, lw=0, label="后石油时代关键矿物飞地与战略铀矿带"),
        Line2D([0], [0], marker="P", color="w", markerfacecolor="#ff6666", markersize=8.0, lw=0, label="南北人口流动军事化地理隔离阀门"),
        Line2D([0], [0], color="#ffee55", lw=2.0, ls="-.", label="2040s俄罗斯“乌拉尔—伏尔加”事实东西裂解线"),
    ]
    leg2 = ax.legend(handles=legend_elems2, loc="lower left", prop=prop, framealpha=0.88, facecolor="#10151e", edgecolor="#8899aa", labelcolor="white")
    leg2.set_zorder(20)

    ax.set_xlim(-170, 178)
    ax.set_ylim(-56, 80)
    ax.grid(True, linestyle=":", alpha=0.38, color="white")
    ax.set_xlabel("经度 (°)", fontproperties=prop, fontsize=10)
    ax.set_ylabel("纬度 (°)", fontproperties=prop, fontsize=10)
    ax.set_title("后石油时代全球关键战略资源、高墙自动化飞地、边境阀门与深潜算力中枢图", fontproperties=prop, fontsize=14)
    fig.tight_layout()
    save_optimized_png(fig, os.path.join(OUT_DIR, "2_全球关键战略资源、飞地与核心算力掩体分布图.png"))

    # =========================================================================
    # 图三：北极大圆战略几何与无卫星预警对峙图
    # =========================================================================
    fig, ax = plt.subplots(figsize=(12.2, 12.2), dpi=145)
    h, w, _ = comp.shape
    grid_n = 1400
    xs = np.linspace(-74, 74, grid_n)
    ys = np.linspace(-74, 74, grid_n)
    xx, yy = np.meshgrid(xs, ys)
    rr = np.sqrt(xx ** 2 + yy ** 2)
    lat = 90.0 - rr
    ang_deg = np.degrees(np.arctan2(xx, -yy))
    lon = ((ang_deg - 95.0 + 180.0) % 360.0) - 180.0

    px = np.clip(((lon + 180.0) / 360.0 * w).astype(int), 0, w - 1)
    py = np.clip(((90.0 - lat) / 180.0 * h).astype(int), 0, h - 1)
    polar_img = comp[py, px]
    polar_img[rr > 74] = 18
    ax.imshow(polar_img, extent=[-74, 74, -74, 74], origin="upper")

    def lonlat_to_polar(lo, la):
        r = 90.0 - np.asarray(la)
        ang = np.radians(np.asarray(lo) + 95.0)
        return r * np.sin(ang), -r * np.cos(ang)

    def great_circle_xy(lo1, la1, lo2, la2, n=120):
        p1, l1 = np.radians(la1), np.radians(lo1)
        p2, l2 = np.radians(la2), np.radians(lo2)
        v1 = np.array([np.cos(p1) * np.cos(l1), np.cos(p1) * np.sin(l1), np.sin(p1)])
        v2 = np.array([np.cos(p2) * np.cos(l2), np.cos(p2) * np.sin(l2), np.sin(p2)])
        ts = np.linspace(0, 1, n)[:, None]
        vs = (1 - ts) * v1 + ts * v2
        vs /= np.linalg.norm(vs, axis=1, keepdims=True)
        las = np.degrees(np.arcsin(vs[:, 2]))
        los = np.degrees(np.arctan2(vs[:, 1], vs[:, 0]))
        return lonlat_to_polar(los, las)

    for lat_ring in [75, 60, 45, 30]:
        r = 90 - lat_ring
        ang = np.linspace(0, 2 * np.pi, 360)
        ax.plot(r * np.cos(ang), r * np.sin(ang), color="white", ls=":", lw=0.6, alpha=0.45)

    for a_lo, a_la, b_lo, b_la, col in [
        (98.5, 38.8, -82.0, 49.0, "#ff4444"),
        (112.5, 37.8, -104.8, 38.7, "#ff9933"),
    ]:
        gx, gy = great_circle_xy(a_lo, a_la, b_lo, b_la)
        ax.plot(gx, gy, color=col, lw=2.0, ls="--", alpha=0.9, zorder=8)

    # 极地超视距预警弧线
    sib_lons = np.linspace(65, 165, 80)
    sx, sy = lonlat_to_polar(sib_lons, np.full_like(sib_lons, 72.5))
    ax.plot(sx, sy, color="#ffd84d", lw=2.6, alpha=0.92, zorder=9)

    na_lons = np.linspace(-162, -22, 90)
    nx, ny = lonlat_to_polar(na_lons, np.full_like(na_lons, 68.5))
    ax.plot(nx, ny, color="#ff66ff", lw=2.6, alpha=0.92, zorder=9)

    def p_callout(lo, la, tx, ty, txt, col, mk="o"):
        x, y = lonlat_to_polar(lo, la)
        callout(ax, prop, x, y, tx, ty, txt, col, mk, 6.2, 8.8)

    p_callout(98.5, 38.8, -12, 60, "祁连深潜枢纽", "#ffd84d", "D")
    p_callout(104.5, 30.6, -42, 64, "四川盆地“新三线”重工群", "#ffd84d", "D")
    p_callout(67.5, 44.5, 22, 54, "哈萨克楚-萨雷苏铀矿腹地", "#ffbb33", "s")
    p_callout(105.0, 73.0, 12, 32, "泰梅尔—西伯利亚北冰洋沿岸\n东方超视距（OTH）极地预警前沿", "#ffd84d", "^")
    p_callout(158.6, 53.0, -68, 22, "堪察加彼得罗巴甫洛夫斯克\n（无陆路连通大陆的极北飞地前哨）", "#55ff99", "o")
    p_callout(150.0, 46.5, -70, 40, "千岛—阿留申北太反潜封锁链", "#ff77ff", "X")
    p_callout(-169.0, 65.8, -68, -4, "白令海峡（宽85km、水深50m浅滩）", "#00eaff", "X")
    p_callout(-105.0, 69.0, -66, -24, "阿拉斯加—加拿大北极群岛\nIPATO环北极防空预警链", "#ff77ff", "^")
    p_callout(-82.0, 49.0, 14, -44, "苏必利尔克拉通花岗岩地盾\n（战略级“预示机”深井群）", "#ff88ff", "D")
    p_callout(-104.8, 38.7, -54, -56, "夏延山与北美中西部核井群", "#ff88ff", "D")
    p_callout(-22.0, 64.1, 24, -14, "格陵兰—冰岛—英国（GIUK）反潜锁", "#00eaff", "X")
    p_callout(0.0, 86.0, -22, 8, "北冰洋4000米冰下深海盆\n（无卫星时代核潜艇对峙“冷战屋脊”）", "#88eeff", "o")

    legend_elems3 = [
        Line2D([0], [0], color="#ff4444", lw=2.0, ls="--", label="跨北极大圆最短临近空间/弹道投送走廊"),
        Line2D([0], [0], color="#ffd84d", lw=2.6, label="东方北冰洋沿岸超视距（OTH）预警前沿"),
        Line2D([0], [0], color="#ff66ff", lw=2.6, label="IPATO阿拉斯加—北极群岛—格陵兰预警链"),
    ]
    leg3 = ax.legend(handles=legend_elems3, loc="lower right", prop=prop, framealpha=0.9, facecolor="#10151e", edgecolor="#8899aa", labelcolor="white")
    leg3.set_zorder(20)

    ax.set_xlim(-74, 74)
    ax.set_ylim(-74, 74)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("北极方位等距大圆战略几何图：跨北冰洋最短走廊、无卫星极地预警对峙与堪察加—白令锁链", fontproperties=prop, fontsize=13.2)
    fig.tight_layout()
    save_optimized_png(fig, os.path.join(OUT_DIR, "3_北极大圆战略几何与无卫星预警对峙图.png"))
    print("全局战略地图集（共3幅）绘制完成。")


if __name__ == "__main__":
    main()
