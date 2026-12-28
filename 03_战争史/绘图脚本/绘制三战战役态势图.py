#!/usr/bin/env python3
"""
绘制《03_战争史/第三次世界大战.md》嵌入的两幅战役态势地图：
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
        bbox=dict(boxstyle="round,pad=0.25", fc="#10151ee4", ec=color, lw=0.8),
        arrowprops=dict(arrowstyle="-", color=color, lw=0.9, shrinkA=0, shrinkB=3), zorder=13,
    )


def save_optimized_png(fig, out_path):
    tmp = out_path + ".tmp.png"
    fig.savefig(tmp)
    plt.close(fig)
    im = Image.open(tmp).convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
    im.save(out_path, format="PNG", optimize=True)
    os.remove(tmp)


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

    with open(os.path.join(CACHE_DIR, "coastline.geojson"), "r", encoding="utf-8") as f:
        coast = json.load(f)
    with open(os.path.join(CACHE_DIR, "rivers.geojson"), "r", encoding="utf-8") as f:
        rivers = json.load(f)

    # =========================================================================
    # 图一：东亚沿海地形水深与西太战役态势图 (2075 - 2084)
    # =========================================================================
    lon0, lon1, lat0, lat1 = 101, 141, 14, 43
    x0, x1 = int((lon0 + 180) / 360 * w), int((lon1 + 180) / 360 * w)
    y0, y1 = int((90 - lat1) / 180 * h), int((90 - lat0) / 180 * h)

    fig, ax = plt.subplots(figsize=(15.5, 11.8), dpi=145)
    ax.imshow(comp[y0:y1, x0:x1], extent=[lon0, lon1, lat0, lat1], origin="upper", aspect="auto")
    plot_geojson_lines(ax, rivers, lon0, lon1, lat0, lat1, color="#1855bb", lw=0.95, alpha=0.85)
    plot_geojson_lines(ax, coast, lon0, lon1, lat0, lat1, color="#1b2631", lw=0.55, alpha=0.78)

    # 三处沿海桥头堡极限推进弧线（卡在百余公里山地/水网边缘）
    ax.plot([122.1, 119.5, 119.3, 120.4, 122.0], [31.8, 31.6, 30.1, 29.6, 29.8], color="#ff3366", lw=2.3, ls="--", zorder=9)
    ax.plot([114.5, 113.1, 113.0, 114.3], [22.4, 23.1, 22.0, 22.1], color="#ff3366", lw=2.3, ls="--", zorder=9)
    ax.plot([120.3, 120.1, 122.5], [36.0, 37.5, 37.4], color="#ff3366", lw=2.3, ls="--", zorder=9)
    # 半岛三八线纠缠战线
    ax.plot([126.1, 128.8], [37.9, 38.4], color="#ff3366", lw=2.5, ls="-", zorder=9)

    # 皖南战术预示机至长三角前沿隐蔽光纤线
    ax.plot([118.2, 120.3], [30.1, 30.9], color="#ffd84d", lw=2.2, ls="-", zorder=10)
    # 南海潜航器狼群突围箭头
    ax.annotate("", xy=(124.5, 20.3), xytext=(111.0, 18.0),
                arrowprops=dict(arrowstyle="->", color="#00ffcc", lw=2.4, ls="--"), zorder=9)

    callout(ax, prop, 104.5, 30.6, 102.0, 34.8, "四川盆地与云贵“新三线”地下重工总后方\n（隔秦岭与巫山千公里群山屏障，全程完好）", "#77ff88", "D", 6.8)
    callout(ax, prop, 118.2, 30.1, 105.0, 29.2, "皖南—黄山—天目山深层花岗岩隧道\n（2080冬东方第一代战术预示机部署点：\n高山水库深水冷却+百公里光纤直通前沿）", "#ffd84d", "*", 9.0)
    callout(ax, prop, 120.8, 31.0, 123.5, 31.6, "长三角—杭州湾桥头堡泥潭\n（受阻于太湖水网与皖南山地，推进不超150km）", "#ff6688", "o")
    callout(ax, prop, 121.4, 36.8, 110.5, 39.8, "胶东半岛桥头堡（受阻于鲁中山地）", "#ff6688", "o")
    callout(ax, prop, 113.7, 22.5, 102.2, 22.2, "珠江口桥头堡（锁在南岭余脉百公里口袋内）", "#ff6688", "o")
    callout(ax, prop, 118.4, 26.8, 105.5, 25.4, "浙闽武夷—戴云花岗岩海岸要塞带\n（山体直插大海：地下机动反舰导弹与蜂群母巢）", "#ffaa33", "^", 6.8)

    callout(ax, prop, 127.4, 38.1, 129.8, 40.5, "朝鲜半岛三八线山地坑道战线\n（死死钉住IPATO东北亚主力地面兵团）", "#ff8866", "X", 7.0)
    callout(ax, prop, 123.2, 34.4, 124.2, 35.4, "黄海—东海极浅大陆架（水深30–70m）\n双方智能沉底水雷锁死的巨型舰艇禁区", "#88eeff", "s")
    callout(ax, prop, 109.6, 18.2, 102.2, 15.6, "海南深水潜艇洞库与南海3500m深海盆堡垒", "#00ffcc", "D", 6.5)
    callout(ax, prop, 121.3, 20.1, 124.8, 17.5, "巴士海峡深水喉道（水深>2500m）\n潜航器狼群突入大洋的水下决战门户", "#00ffcc", "P", 7.0)
    callout(ax, prop, 126.8, 25.5, 130.0, 23.2, "宫古海峡深水通道", "#00ffcc", "o")
    callout(ax, prop, 127.8, 26.5, 130.5, 27.5, "冲绳前置集结枢纽（2077–2079战术核打击区）", "#ff66ff", "X", 7.5)
    callout(ax, prop, 129.7, 33.1, 131.5, 32.2, "九州佐世保补给港（2077战术核报复目标）", "#ff66ff", "X", 7.5)

    legend_elems1 = [
        Line2D([0], [0], color="#ff3366", lw=2.3, ls="--", label="IPATO沿海净空桥头堡最大推进极限与三八线战线"),
        Line2D([0], [0], color="#ffd84d", lw=2.2, label="2080冬“引线人”特种兵铺设的皖南战术预示机隐蔽光纤"),
        Line2D([0], [0], color="#00ffcc", lw=2.2, ls="--", label="南海深盆超大型自主猎杀潜航器（XLUUV）突围方向"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor="#ff66ff", markersize=8.0, lw=0, label="2077–2079年战术核武器交火与强辐射“灰色隔离带”"),
    ]
    leg1 = ax.legend(handles=legend_elems1, loc="lower right", prop=prop, framealpha=0.9, facecolor="#10151e", edgecolor="#8899aa", labelcolor="white")
    leg1.set_zorder(20)

    ax.set_xlim(lon0, lon1)
    ax.set_ylim(lat0, lat1)
    ax.grid(True, linestyle=":", alpha=0.45, color="white")
    ax.set_xlabel("经度 (°E)", fontproperties=prop, fontsize=10)
    ax.set_ylabel("纬度 (°N)", fontproperties=prop, fontsize=10)
    ax.set_title("第三次世界大战东亚与西太战役地理图：浅海雷场、南海—巴士深海走廊、百公里桥头堡极限与皖南预示机反击", fontproperties=prop, fontsize=12.6)
    fig.tight_layout()
    save_optimized_png(fig, os.path.join(OUT_DIR, "1_东亚沿海地形水深与西太战役态势图.png"))

    # =========================================================================
    # 图二：第三次世界大战亚欧大陆与边缘海全局战役态势图 (2075 - 2084)
    # =========================================================================
    lon0, lon1, lat0, lat1 = 12, 168, -6, 70
    x0, x1 = int((lon0 + 180) / 360 * w), int((lon1 + 180) / 360 * w)
    y0, y1 = int((90 - lat1) / 180 * h), int((90 - lat0) / 180 * h)

    fig, ax = plt.subplots(figsize=(17.0, 10.2), dpi=145)
    ax.imshow(comp[y0:y1, x0:x1], extent=[lon0, lon1, lat0, lat1], origin="upper", aspect="auto")
    plot_geojson_lines(ax, rivers, lon0, lon1, lat0, lat1, color="#1a58b8", lw=0.65, alpha=0.78)
    plot_geojson_lines(ax, coast, lon0, lon1, lat0, lat1, color="#1b2631", lw=0.5, alpha=0.75)

    # 亚欧大草原双向进攻与反攻箭头
    ax.annotate("", xy=(66.0, 46.2), xytext=(44.0, 49.0),
                arrowprops=dict(arrowstyle="->", color="#ff4477", lw=2.8), zorder=10)
    ax.annotate("", xy=(69.0, 45.5), xytext=(83.0, 45.2),
                arrowprops=dict(arrowstyle="->", color="#ffd84d", lw=2.8), zorder=10)
    # 堪察加南北夹击箭头
    ax.annotate("", xy=(159.0, 52.8), xytext=(146.0, 44.5),
                arrowprops=dict(arrowstyle="->", color="#ff66ff", lw=2.2, ls="--"), zorder=10)
    ax.annotate("", xy=(159.5, 53.5), xytext=(167.0, 56.0),
                arrowprops=dict(arrowstyle="->", color="#ff66ff", lw=2.2, ls="--"), zorder=10)

    callout(ax, prop, 23.0, 54.1, 14.5, 61.5, "苏瓦乌基—东欧平原对峙线\n（战术核灰色隔离带）", "#ff66ff", "X", 7.2)
    callout(ax, prop, 55.0, 51.5, 36.0, 57.5, "伏尔加下游—南乌拉尔草原大道\n（北纬46°–52°最大规模无人装甲机动轴线）", "#ff6688", "D", 6.5)
    callout(ax, prop, 67.5, 44.8, 53.0, 37.0, "哈萨克楚-萨雷苏天然铀矿决战区", "#ffbb33", "s", 6.8)
    callout(ax, prop, 82.5, 45.2, 75.0, 56.0, "阿拉山口与霍尔果斯咽喉\n（2077钻地战术核打击与抢修焦点）", "#ffd84d", "X", 7.5)
    callout(ax, prop, 98.5, 38.8, 92.0, 48.0, "祁连山最高统帅部与阿尔金山微震网", "#ffd84d", "D", 6.8)
    callout(ax, prop, 104.5, 30.6, 98.0, 24.5, "四川盆地“新三线”地下兵工厂（2083反攻基地）", "#77ff88", "D", 6.8)

    callout(ax, prop, 38.5, 20.0, 16.0, 14.0, "苏伊士—红海—曼德海峡\n（七年混战沉船与水雷彻底焊死航道）", "#ff5555", "X", 7.5)
    callout(ax, prop, 102.5, 2.5, 76.0, 2.5, "马六甲海峡淤塞锁死区", "#ff5555", "X", 7.5)
    callout(ax, prop, 82.0, 29.5, 68.0, 22.0, "喜马拉雅高寒无人对峙带（无大规模陆战）", "#dddddd", "^")

    callout(ax, prop, 120.8, 31.0, 134.0, 39.0, "东亚沿海三处河口桥头堡与皖南战术预示机反击区", "#ffd84d", "*", 8.5)
    callout(ax, prop, 128.5, 29.5, 137.0, 27.0, "九州—冲绳前置集结群（战术核灰色隔离带）", "#ff66ff", "X", 7.5)
    callout(ax, prop, 144.8, 13.4, 138.0, 8.0, "马里亚纳/关岛第二岛链枢纽", "#ff66ff", "o")
    callout(ax, prop, 158.6, 53.0, 133.0, 61.5, "堪察加彼得罗巴甫洛夫斯克极北飞地\n（无陆路补给，2075开战首周遭北太舰队拔除）", "#55ff99", "X", 7.2)

    legend_elems2 = [
        Line2D([0], [0], color="#ff4477", lw=2.6, label="IPATO联军主攻方向（草原铀矿突击 / 北太拔点 / 沿海桥头堡）"),
        Line2D([0], [0], color="#ffd84d", lw=2.6, label="东方与内陆同盟支援及2083–2084年全线战略反攻方向"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor="#ff66ff", markersize=8.0, lw=0, label="2077–2079战术核交火带与彻底淤塞锁死的国际海峡"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#77ff88", markersize=7.5, lw=0, label="全程完好支撑战略反攻的“新三线”内陆深山重工腹地"),
    ]
    leg2 = ax.legend(handles=legend_elems2, loc="lower left", prop=prop, framealpha=0.9, facecolor="#10151e", edgecolor="#8899aa", labelcolor="white")
    leg2.set_zorder(20)

    ax.set_xlim(lon0, lon1)
    ax.set_ylim(lat0, lat1)
    ax.grid(True, linestyle=":", alpha=0.42, color="white")
    ax.set_xlabel("经度 (°E)", fontproperties=prop, fontsize=10)
    ax.set_ylabel("纬度 (°)", fontproperties=prop, fontsize=10)
    ax.set_title("第三次世界大战（2075–2084）亚欧大陆与边缘海全局战役态势图", fontproperties=prop, fontsize=13.8)
    fig.tight_layout()
    save_optimized_png(fig, os.path.join(OUT_DIR, "2_第三次世界大战亚欧大陆与边缘海全局战役态势图.png"))
    print("三战战役态势地图（共2幅）绘制完成。")


if __name__ == "__main__":
    main()
