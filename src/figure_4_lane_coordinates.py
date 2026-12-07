"""
figure_4_lane_coordinates.py
-------------------------------------------
Representative examples of the lane coordinate transformation.

One two-row figure (18 cm wide), one row per example trajectory:
  (a, d) map view over a faded swisstopo orthophoto: validity polygons and
         centerlines of the matched segments, trajectory colored by matched
         segment (dashed where traversed against the registered direction),
         and the selected run boundaries.
  (b, e) cumulative longitudinal coordinate over time, same coloring.
  (c, f) lateral offset in the direction of travel over time, same coloring.
A single legend below both rows covers the union of segments.
"""

# #############################################################################
# IMPORTS
# #############################################################################
import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import contextily as ctx

from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from pyproj import Transformer
from shapely.geometry import MultiPolygon

from _constants import BikeZ_Config
from tools_utils import _spline_xy
import tools_lane_coords_V5 as lc

# #############################################################################
# CONFIGURATION
# #############################################################################
EXAMPLES = [
    dict(tag='registered', date='2025-09-30', timeslot='PM1', loc_num=13, veh_id=48),   # registered movement
    dict(tag='anomalous',  date='2025-09-30', timeslot='PM2', loc_num=13, veh_id=349),  # U-turn
]
MODE = 'bike'

# 'cumulative_s' = s stitched continuously across segments (readable over time)
# 's'            = directed s of the current segment (restarts at handoffs)
S_COL = 'cumulative_s'
D_COL = 'd'                 # travel-direction lateral offset

# --- figure geometry: two rows, max 18 cm wide --------------------------------
CM = 1 / 2.54
FIG_W, FIG_H = 18.0 * CM, 12.5 * CM
BOTTOM_FRAC = 0.22          # space reserved at the bottom for the shared legend

# --- map ----------------------------------------------------------------------
MAP_MARGIN_M = 15.0
BASEMAP_ZOOM = 19
BASEMAP_ALPHA = 0.45        # 1 = full orthophoto, lower = more faded towards white
SWISSTOPO_URL = ('https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.swissimage/'
                 'default/current/3857/{z}/{x}/{y}.jpeg')
OUT_DIR = '../figures/'
OUT_NAME = 'LaneCoords_examples'

# ── global font sizes (small: the figure is only 18 cm wide) ─────────────────
FS_TITLE, FS_LABEL, FS_TICK, FS_LEGEND, FS_NOTE = 9, 8, 7, 7, 6
plt.rcParams.update({
    'axes.labelsize': FS_LABEL, 'axes.titlesize': FS_TITLE,
    'legend.fontsize': FS_LEGEND, 'xtick.labelsize': FS_TICK, 'ytick.labelsize': FS_TICK,
})

PALETTE = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#D55E00', '#56B4E9', '#F0E442']
UNMATCHED_COLOR = '#999999'
HALO = [pe.withStroke(linewidth=4.2, foreground='white', alpha=0.9)]   # keeps the trajectory visible

BikeZ_Config = BikeZ_Config()
_PROJ_2056_TO_3857 = Transformer.from_crs("EPSG:2056", "EPSG:3857", always_xy=True)


# #############################################################################
# HELPERS
# #############################################################################
def to_3857(x_local, y_local, x_off, y_off):
    return _PROJ_2056_TO_3857.transform(np.asarray(x_local, float) + x_off,
                                        np.asarray(y_local, float) + y_off)


def load_example(cfg):
    """Load trajectory (released lane file) + registry for one example."""
    loc_num = cfg['loc_num']
    fn = f"location_{loc_num}/{loc_num}_{MODE}s_{cfg['date']}_{cfg['timeslot']}_lane.csv"
    df = pd.read_csv(BikeZ_Config.subsampled_data_root + fn)
    df = df[df['veh_id'] == cfg['veh_id']].sort_values('time').reset_index(drop=True)

    reg = pickle.load(open(f'../data/registry_location{loc_num}.pkl', 'rb'))
    return df, reg['geometry_store'], reg['segment_registry'], reg['movement_registry']


def extract_runs(df):
    """Runs = maximal blocks of identical (segment_id, is_reverse)."""
    n = len(df)
    isnull = lambda v: v is None or v != v
    seg = [None if isnull(v) else v for v in df['segment_id'].to_numpy(dtype=object)]
    rev = df['is_reverse'].astype(str).str.lower().eq('true').to_numpy()
    key = [None if s is None else (s, bool(r)) for s, r in zip(seg, rev)]

    runs, start = [], 0
    for i in range(1, n + 1):
        if i == n or key[i] != key[start]:
            matched = key[start] is not None
            runs.append(dict(a=start, b=i, seg=seg[start],
                             reverse=bool(rev[start]) if matched else False))
            start = i
    return runs


def global_segment_colors(all_runs):
    """One color per segment across ALL examples, so a shared segment looks the same."""
    segs = list(dict.fromkeys(r['seg'] for runs in all_runs for r in runs
                              if r['seg'] is not None))
    return {s: PALETTE[i % len(PALETTE)] for i, s in enumerate(segs)}


def draw_polygon(ax, poly, x_off, y_off, color, face_alpha=0.12, zorder=2):
    """Polygon with holes (ring annulus) in Web Mercator."""
    if poly is None or poly.is_empty:
        return
    polys = poly.geoms if isinstance(poly, MultiPolygon) else [poly]
    rgb = mcolors.to_rgb(color)
    for p in polys:
        verts, codes = [], []
        for ring in [p.exterior, *p.interiors]:
            xs, ys = ring.xy
            mx, my = to_3857(np.array(xs), np.array(ys), x_off, y_off)
            pts = list(zip(mx, my))
            verts += pts
            codes += [Path.MOVETO] + [Path.LINETO] * (len(pts) - 2) + [Path.CLOSEPOLY]
        ax.add_patch(PathPatch(Path(verts, codes),
                               facecolor=(*rgb, face_alpha), edgecolor=(*rgb, 0.8),
                               linewidth=0.8, linestyle='--', zorder=zorder))


# #############################################################################
# MAP PANEL
# #############################################################################
def plot_map(ax, df, runs, geometry_store, segment_registry, seg_color, title):
    x_off, y_off = geometry_store['x_offset'], geometry_store['y_offset']
    xy = df[['x_ekf', 'y_ekf']].to_numpy(float)
    mx, my = to_3857(xy[:, 0], xy[:, 1], x_off, y_off)

    segs = list(dict.fromkeys(r['seg'] for r in runs if r['seg'] is not None))

    # --- extent: trajectory only (polygons/centerlines are clipped by the view) --
    ex, ey = to_3857([xy[:, 0].min() - MAP_MARGIN_M, xy[:, 0].max() + MAP_MARGIN_M],
                     [xy[:, 1].min() - MAP_MARGIN_M, xy[:, 1].max() + MAP_MARGIN_M],
                     x_off, y_off)
    ax.set_xlim(ex[0], ex[1]); ax.set_ylim(ey[0], ey[1]); ax.set_aspect('equal')
    ax.set_facecolor('white')           # the faded basemap blends towards white
    ctx.add_basemap(ax, crs='EPSG:3857', source=SWISSTOPO_URL,
                    zoom=BASEMAP_ZOOM, attribution=False, alpha=BASEMAP_ALPHA)
    ax.set_xlim(ex[0], ex[1]); ax.set_ylim(ey[0], ey[1])   # add_basemap may reset the limits

    # --- validity polygons + centerlines: one per matched segment ---------------
    for seg in segs:
        entry = segment_registry[seg]
        draw_polygon(ax, entry.get('validity_polygon'), x_off, y_off, seg_color[seg])
        geo = geometry_store[entry['geometry_key']]
        tck, unew, cum = geo['spline']
        cx, cy = _spline_xy(tck, unew, cum, 0, geo['total_length'], n=200)
        px, py = to_3857(cx, cy, x_off, y_off)
        ax.plot(px, py, color='0.35', lw=0.8, alpha=0.8, zorder=3)

    # --- trajectory, colored by segment; dashed if traversed against the registry
    for r in runs:
        a, b = r['a'], min(r['b'] + 1, len(df))          # include boundary sample
        ax.plot(mx[a:b], my[a:b], color=seg_color.get(r['seg'], UNMATCHED_COLOR),
                lw=2.0, ls='--' if r['reverse'] else '-', zorder=6,
                solid_capstyle='round', path_effects=HALO)

    # --- run boundaries ----------------------------------------------------------
    for r in runs[1:]:
        ax.scatter(mx[r['a']], my[r['a']], marker='s', s=18, facecolor='white',
                   edgecolor='black', linewidth=0.8, zorder=9)

    # start / end
    ax.scatter(mx[0], my[0], marker='*', color='black', s=90, zorder=10,
               edgecolor='white', linewidth=0.6)
    ax.scatter(mx[-1], my[-1], marker='X', color='black', s=60, zorder=10,
               edgecolor='white', linewidth=0.6)

    # movement label from the first MATCHED row
    m = df.loc[df['segment_id'].notna(), 'movement_key']
    mkey = m.iloc[0] if len(m) else 'unmatched'
    ax.text(0.02, 0.02, str(mkey), transform=ax.transAxes, fontsize=FS_NOTE,
            ha='left', va='bottom', color='white',
            bbox=dict(facecolor='black', alpha=0.5, pad=1.5, edgecolor='none'))

    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, loc='left', pad=3, fontsize=FS_TITLE, fontweight='bold')


# #############################################################################
# TIME-SERIES PANELS
# #############################################################################
def plot_lane_coords(ax_s, ax_d, df, runs, seg_color, title_s, title_d):
    t = df['time'].to_numpy(float)
    t = t - t[0]
    s = df[S_COL].to_numpy(float)
    d = df[D_COL].to_numpy(float)

    for r in runs:
        a, b = r['a'], r['b']
        col = seg_color.get(r['seg'], UNMATCHED_COLOR)
        ls = '--' if r['reverse'] else '-'
        # s: one extra boundary sample so the line stays connected (cumulative_s is continuous)
        b_s = min(b + 1, len(t))
        ax_s.plot(t[a:b_s], s[a:b_s], color=col, lw=1.6, ls=ls)
        # d: no extra sample, because d changes travel frame (sign flip) at run boundaries
        ax_d.plot(t[a:b], d[a:b], color=col, lw=1.6, ls=ls)

    for r in runs[1:]:
        for ax in (ax_s, ax_d):
            ax.axvline(t[r['a']], color='black', lw=0.8, ls=':', zorder=1)

    ax_d.axhline(0, color='black', lw=0.5, alpha=0.6)
    ax_s.set_ylabel({'cumulative_s': 'Cumulative $s$ [m]', 's': '$s$ [m]'}.get(S_COL, S_COL))
    ax_d.set_ylabel('$d$ [m]')
    for ax in (ax_s, ax_d):
        ax.set_xlabel('Time [s]')
        ax.set_xlim(t[0], t[-1])
        ax.tick_params(labelsize=FS_TICK)
    ax_s.set_title(title_s, loc='left', pad=3, fontsize=FS_TITLE, fontweight='bold')
    ax_d.set_title(title_d, loc='left', pad=3, fontsize=FS_TITLE, fontweight='bold')


# #############################################################################
# MAIN
# #############################################################################
# --- load everything first so colors and legend can be shared ------------------
data = []
for cfg in EXAMPLES:
    df, geometry_store, segment_registry, movement_registry = load_example(cfg)
    # directed s, d and cumulative_s from the released columns
    df = lc.compute_travel_directed_s_d(df, segment_registry, geometry_store)
    data.append(dict(cfg=cfg, df=df, geo=geometry_store, seg_reg=segment_registry,
                     runs=extract_runs(df)))

seg_color = global_segment_colors([d['runs'] for d in data])

# --- figure: rows = examples, columns = map | s(t) | d(t) -----------------------
n_rows = len(data)
fig = plt.figure(figsize=(FIG_W, FIG_H))
gs = fig.add_gridspec(n_rows, 3, width_ratios=[1.3, 1, 1],
                      left=0.01, right=0.995, top=0.95, bottom=BOTTOM_FRAC,
                      wspace=0.30, hspace=0.35)

letters = 'abcdefghij'
for i, d in enumerate(data):
    ax_map = fig.add_subplot(gs[i, 0])
    ax_s = fig.add_subplot(gs[i, 1])
    ax_d = fig.add_subplot(gs[i, 2], sharex=ax_s)
    tl = [f'({letters[3 * i + j]})' for j in range(3)]

    plot_map(ax_map, d['df'], d['runs'], d['geo'], d['seg_reg'], seg_color, tl[0])
    plot_lane_coords(ax_s, ax_d, d['df'], d['runs'], seg_color, tl[1], tl[2])

# --- shared legend (union over both examples) -----------------------------------
all_runs = [r for d in data for r in d['runs']]
used_segs = [s for s in seg_color]          # already the union, in order of appearance
handles = [Line2D([0], [0], color=seg_color[s], lw=2.0, label=s) for s in used_segs]
if any(r['reverse'] for r in all_runs):
    handles.append(Line2D([0], [0], color='0.3', lw=2.0, ls='--',
                          label='Against registered direction'))
if any(r['seg'] is None for r in all_runs):
    handles.append(Line2D([0], [0], color=UNMATCHED_COLOR, lw=2.0, label='Unmatched'))
handles += [
    Line2D([0], [0], marker='s', color='none', markerfacecolor='white',
           markeredgecolor='black', markeredgewidth=0.8, markersize=4,
           label='Run boundary (maps)'),
    Line2D([0], [0], color='black', lw=0.8, ls=':', label='Run boundary (time series)'),
    Line2D([0], [0], marker='*', color='none', markerfacecolor='black',
           markeredgecolor='white', markersize=8, label='Start'),
    Line2D([0], [0], marker='X', color='none', markerfacecolor='black',
           markeredgecolor='white', markersize=6, label='End'),
]
fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=3,
           frameon=False, fontsize=FS_LEGEND,
           handlelength=1.8, columnspacing=1.2, handletextpad=0.5, labelspacing=0.4)

# no bbox_inches='tight': that could grow the canvas past 18 cm
stem = f"{OUT_DIR}{OUT_NAME}"
fig.savefig(stem + '.pdf', dpi=300)
fig.savefig(stem + '.png', dpi=300)
print('Saved', stem)
plt.show()