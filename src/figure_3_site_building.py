"""
TITLE OF PAPAER
-------------------------------------------
Authors:        Shaimaa El-Baklish
Organization:   ETH Zürich, Switzerland, IVT - Institute for Transportation Planning and Systems
Development:    2025-2026
Submitted to:   JOURNAL
-------------------------------------------

Schematic Figures for Site Building subsection in paper.
"""

# #############################################################################
# IMPORTS
# #############################################################################
import pickle

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import contextily as ctx

from pyproj import Transformer
from scipy.interpolate import splev
from shapely.geometry import MultiPolygon
from matplotlib.path import Path
from matplotlib.patches import PathPatch

from _constants import BikeZ_Config
from tools_utils import _spline_xy, _is_axis_entry, w_bike_at


MARGIN_M = (35.0, 10.0)
BASEMAP_ZOOM = 19
SWISSTOPO_URL = ('https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.swissimage/'
                  'default/current/3857/{z}/{x}/{y}.jpeg')

_PROJ_2056_TO_3857 = Transformer.from_crs("EPSG:2056", "EPSG:3857", always_xy=True)


def to_3857(x_local, y_local, x_offset, y_offset):
    x_abs = np.asarray(x_local, dtype=float) + x_offset
    y_abs = np.asarray(y_local, dtype=float) + y_offset
    return _PROJ_2056_TO_3857.transform(x_abs, y_abs)


# --- shared helpers -----------------------------------------------------
# These close over the module-level `ax`, `x_offset`, `y_offset`, which are
# reassigned before each figure section below (Python resolves them at call
# time), so one definition serves both the location-11 and location-7
# figures rather than keeping two verbatim copies in sync by hand.

def plot_xy(x_local, y_local, **kw):
    mx_, my_ = to_3857(x_local, y_local, x_offset, y_offset)
    ax.plot(mx_, my_, **kw)
    return mx_, my_


def point3857(x_local, y_local):
    mx_, my_ = to_3857(x_local, y_local, x_offset, y_offset)
    return float(mx_), float(my_)


def callout_topmid(anchor_disp, label_disp, text, color, fontsize=9.5, weight='bold'):
    """
    Leader line explicitly drawn point-to-point (no matplotlib auto-clip
    ambiguity), landing exactly at the TOP-MID of the label box: the box is
    placed with ha='center', va='top' at label_disp, so its top-center sits
    precisely where the line ends -- guaranteed identical attachment
    geometry across labels, since nothing here depends on box size/position.
    """
    ax.plot([anchor_disp[0], label_disp[0]], [anchor_disp[1], label_disp[1]],
             color=color, lw=1.3, zorder=10, solid_capstyle='butt')
    ax.text(label_disp[0], label_disp[1], text, color=color, fontsize=fontsize,
             fontweight=weight, ha='center', va='top', zorder=11,
             bbox=dict(boxstyle='round,pad=0.25', fc='white', ec=color,
                        alpha=0.9, lw=1.1))


def arm_domain(s_change, L, max_len=None):
    """The LONG side of the s_change split (the actual approach/departure
    arm). If max_len is given, crop it to max_len nearest the ring/handoff
    point -- used for the one highlighted example leg, so it fills a tight
    plot crop without computing/drawing tens of unused metres."""
    if s_change >= L - s_change:
        s0, s1 = 0.0, s_change
    else:
        s0, s1 = s_change, L
    if max_len is None:
        return s0, s1
    if s_change >= L - s_change:
        return max(0.0, s_change - max_len), s_change
    return s_change, min(L, s_change + max_len)


# #############################################################################
# MAIN: LOCATION 11
# #############################################################################
BikeZ_Config = BikeZ_Config()

date      = "2025-09-30"
timeslot  = "AM1"
loc_num   = 11

intersection, code = BikeZ_Config.get_intersection_code(date, loc_num, timeslot)
print(f"Intersection: {intersection}, Code: {code}")

# Load geometry, segment, and movement registries
registry_path = f'../data/registry_location{loc_num}.pkl'
registry = pickle.load(open(registry_path, 'rb'))
geometry_store    = registry['geometry_store']
segment_registry  = registry['segment_registry']

x_offset = geometry_store['x_offset']
y_offset = geometry_store['y_offset']

# Select segment
seg_id = 'BirmensdorferstrE_WB'
USE_BASEMAP = True

seg = segment_registry[seg_id]
geom_key = seg['geometry_key']
geo = geometry_store[geom_key]
tck, unew, cum_dist = geo['spline']
L = geo['total_length']
s_stop, s_yield, s_change = geo['s_stop'], geo['s_yield'], geo['s_change']
d_left, d_right = seg['d_left'], seg['d_right']
is_forward = seg['is_forward']

s_arm0, s_arm1 = arm_domain(s_change, L)


def frame_at(s_val):
    """Centerline point + unit tangent/normal at arc-length s_val."""
    t = np.interp(s_val, cum_dist, unew)
    xc, yc = splev(t, tck, der=0)
    dxc, dyc = splev(t, tck, der=1)
    tang = np.hypot(dxc, dyc)
    tx, ty = dxc / tang, dyc / tang
    nx, ny = -ty, tx
    return float(xc), float(yc), float(tx), float(ty), float(nx), float(ny)


# #############################################################################
# FIGURE
# #############################################################################
fig, ax = plt.subplots(figsize=(6, 4))

vp = seg['validity_polygon']
minx, miny, maxx, maxy = vp.bounds
minx, miny = minx - MARGIN_M[0], miny - MARGIN_M[0]
maxx, maxy = maxx - 3*MARGIN_M[1], maxy + MARGIN_M[1]

mx, my = to_3857([minx, maxx], [miny, maxy], x_offset, y_offset)
ax.set_xlim(mx[0], mx[1])
ax.set_ylim(my[0], my[1])
ax.set_aspect('equal')

if USE_BASEMAP:
    ctx.add_basemap(ax, crs='EPSG:3857', source=SWISSTOPO_URL,
                     zoom=BASEMAP_ZOOM, attribution=False)
    road_ctx_color = 'white'
else:
    ax.set_facecolor('#cfcfcf')
    road_ctx_color = 'white'


def patch_xy(poly_local, **kw):
    if poly_local is None or poly_local.is_empty:
        return
    polys = poly_local.geoms if isinstance(poly_local, MultiPolygon) else [poly_local]
    for p in polys:
        ext_x, ext_y = p.exterior.xy
        mx_, my_ = to_3857(np.array(ext_x), np.array(ext_y), x_offset, y_offset)
        ax.fill(mx_, my_, **kw)


# --- context: other axes, faint white ---------------------------------
for k, v in geometry_store.items():
    if not _is_axis_entry(k, v) or v.get('periodic') or k == geom_key:
        continue
    tck_o, unew_o, cum_o = v['spline']
    L_o = v['total_length']
    xo, yo = _spline_xy(tck_o, unew_o, cum_o, 0, L_o, n=150)
    plot_xy(xo, yo, color=road_ctx_color, lw=2.2, alpha=0.55, zorder=2,
            solid_capstyle='round')

# --- target centerline ---------------------------------------------------
x_full, y_full = _spline_xy(tck, unew, cum_dist, 0, L, n=250)
plot_xy(x_full, y_full, color=road_ctx_color, lw=2.2, alpha=0.55, zorder=2,
        solid_capstyle='round')

x_arm, y_arm = _spline_xy(tck, unew, cum_dist, s_arm0, s_arm1, n=200)
plot_xy(x_arm, y_arm, color='#1f77b4', lw=3.0, zorder=4, solid_capstyle='round')

# --- validity polygon corridor -------------------------------------------
# Fill and border drawn separately: the fill stays faint (low alpha) so it
# doesn't compete with the lane/bike overlays, while the border is drawn at
# full opacity so the corridor boundary itself stays clearly visible against
# the basemap.
patch_xy(vp, facecolor='#1f77b4', alpha=0.10, edgecolor='none', zorder=3)
vp_ext_x, vp_ext_y = vp.exterior.xy
vp_mx, vp_my = to_3857(np.array(vp_ext_x), np.array(vp_ext_y), x_offset, y_offset)
ax.plot(vp_mx, vp_my, color='#1f77b4', lw=1.6, linestyle='--', alpha=0.9, zorder=3.5)

# --- travel direction arrow (accounts for is_forward) ---------------------
# Placed at mid-arm rather than near the start, and offset further off the
# centerline, so it clears the stop/yield/s_change leader-line cluster near
# the intersection end of the arm.
s_dir = s_arm0 + 0.55 * (s_arm1 - s_arm0)
xc, yc, tx, ty, nx, ny = frame_at(s_dir)
sign = 1.0 if is_forward else -1.0
tip_local = (xc + sign * 6.0 * tx, yc + sign * 6.0 * ty)
p0 = point3857(xc, yc)
p1 = point3857(*tip_local)
ax.annotate('', xy=p1, xytext=p0,
            arrowprops=dict(arrowstyle='-|>', color='#1f77b4', lw=2.4,
                             mutation_scale=22), zorder=6)
lbl_pt = point3857(xc + sign * 9.5 * tx - 7.0 * nx, yc + sign * 9.5 * ty + 3.0 * ny)

# Rotate the label to match the centerline's ON-SCREEN angle: sample two
# nearby points along the tangent, project both to 3857, and measure the
# angle there (not in the local EPSG:2056 frame) since that's what's
# actually drawn. Web Mercator is conformal so this is very close to the
# local-frame angle, but computing it post-projection avoids relying on
# that approximation.
p_before = point3857(xc - 3.0 * tx, yc - 3.0 * ty)
p_after = point3857(xc + 3.0 * tx, yc + 3.0 * ty)
angle_deg = np.degrees(np.arctan2(p_after[1] - p_before[1], p_after[0] - p_before[0]))
if angle_deg > 90:
    angle_deg -= 180
elif angle_deg < -90:
    angle_deg += 180

ax.annotate(f'travel direction ({seg["direction"]})', lbl_pt, fontsize=9,
            color='#1f77b4', fontweight='bold', zorder=11, ha='center', va='center',
            rotation=angle_deg, rotation_mode='anchor')

# --- car lane polygons, labeled via top-mid callouts (explicit line +
# box placement, same robust approach as the stop/yield/s_change block --
# no reliance on matplotlib's auto-clip-to-bbox arrow behavior) -----------
lane_colors = {1: '#d62728', 2: '#9467bd', 3: '#8c564b', 4: '#e377c2'}
DIR_LANE_LOCAL = np.array([-0.6, 1.0])   # local (east, north): up-and-left
DIR_LANE_LOCAL = DIR_LANE_LOCAL / np.linalg.norm(DIR_LANE_LOCAL)
LANE_LABEL_LEN_M = {1: 20.0, 2: 26.0}   # tuned per lane so boxes don't collide

for idx, entry in sorted(seg['car_lane_d_bnd'].items()):
    patch_xy(entry['polygon'], facecolor=lane_colors.get(idx, 'gray'), alpha=0.40,
             edgecolor=lane_colors.get(idx, 'gray'), linewidth=1.1, zorder=5)
    cx, cy = entry['polygon'].centroid.x, entry['polygon'].centroid.y
    anchor_disp = point3857(cx, cy)
    label_local = np.array([cx, cy]) + DIR_LANE_LOCAL * LANE_LABEL_LEN_M.get(idx, 22.0)
    label_disp = point3857(*label_local)
    callout_topmid(anchor_disp, label_disp, f'car_lane_idx = {idx}',
                   lane_colors.get(idx, 'gray'))

# --- bike lane band: hatched outline so it stays visible over lane fills --
bl = seg.get('bike_lane')
if bl is not None:
    s_min, s_max = bl['s_domain']
    s_bl = np.linspace(s_min, s_max, 120)
    d_bnd = bl['d_boundary_spline'](s_bl)
    side = bl['side']
    d_far = d_bnd + side * w_bike_at(bl, s_bl)

    t_bl = np.interp(s_bl, cum_dist, unew)
    xc_bl, yc_bl = splev(t_bl, tck, der=0)
    dxc_bl, dyc_bl = splev(t_bl, tck, der=1)
    tang_bl = np.sqrt(dxc_bl**2 + dyc_bl**2)
    tang_bl = np.where(tang_bl > 1e-12, tang_bl, 1.0)
    nx_bl, ny_bl = -dyc_bl / tang_bl, dxc_bl / tang_bl

    x_bnd, y_bnd = xc_bl + d_bnd * nx_bl, yc_bl + d_bnd * ny_bl
    x_far, y_far = xc_bl + d_far * nx_bl, yc_bl + d_far * ny_bl
    band_x = np.concatenate([x_bnd, x_far[::-1]])
    band_y = np.concatenate([y_bnd, y_far[::-1]])
    mbx, mby = to_3857(band_x, band_y, x_offset, y_offset)
    ax.fill(mbx, mby, facecolor='none', edgecolor='#2ca02c', hatch='//',
             linewidth=1.4, zorder=6.5)

    # callout at a point clear of the car-lane overlap (near far end of s_domain)
    s_call = s_min + 0.7 * (s_max - s_min)
    xc_c, yc_c = float(np.interp(s_call, s_bl, xc_bl)), float(np.interp(s_call, s_bl, yc_bl))
    d_c = float(bl['d_boundary_spline'](s_call))
    nx_c = float(np.interp(s_call, s_bl, nx_bl))
    ny_c = float(np.interp(s_call, s_bl, ny_bl))
    anchor_local = np.array([xc_c + d_c * nx_c, yc_c + d_c * ny_c])
    anchor_disp = point3857(*anchor_local)
    DIR_BIKE_LOCAL = np.array([0.3, 1.0])
    DIR_BIKE_LOCAL = DIR_BIKE_LOCAL / np.linalg.norm(DIR_BIKE_LOCAL)
    label_local = anchor_local + DIR_BIKE_LOCAL * 16.0
    label_disp = point3857(*label_local)
    callout_topmid(anchor_disp, label_disp, 'bike lane', '#2ca02c')

# --- stop / yield / s_change: all callouts point the SAME direction
# (down-right) with TRULY parallel leader lines. Offsets are computed in
# LOCAL MAP METERS (same frame as everything else) and only projected to
# display space at the very end -- this guarantees exact parallelism
# regardless of matplotlib's auto-clip-to-bbox rendering, which is not
# reliable when done via annotate() across different anchors/box sizes.
TICK_HALF_LEN = 4.0
DIR_LOCAL = np.array([0.55, -1.0])   # local-frame (east, north) direction
DIR_LOCAL = DIR_LOCAL / np.linalg.norm(DIR_LOCAL)

def draw_tick(s_val, color):
    """Short perpendicular tick; returns its LOCAL (x, y) anchor."""
    xc_t, yc_t, tx_t, ty_t, nx_t, ny_t = frame_at(s_val)
    p_a = (xc_t - TICK_HALF_LEN * nx_t, yc_t - TICK_HALF_LEN * ny_t)
    p_b = (xc_t + TICK_HALF_LEN * nx_t, yc_t + TICK_HALF_LEN * ny_t)
    plot_xy([p_a[0], p_b[0]], [p_a[1], p_b[1]], color=color, lw=2.6, zorder=8)
    return xc_t, yc_t

def marker(s_val):
    """Downward-triangle marker; returns its LOCAL (x, y) anchor."""
    xc_m, yc_m, *_ = frame_at(s_val)
    p = point3857(xc_m, yc_m)
    ax.scatter(*p, marker='v', color='black', s=90, zorder=10,
               edgecolor='white', linewidth=1.0)
    return xc_m, yc_m

# anchors, ordered by arc-length (= near-to-far along the arm)
items = sorted([
    (s_yield, '#ff7f0e', r'$s_{yield}$', 'tick'),
    (s_change, 'black', r'$s_{change}$', 'marker'),
    (s_stop, '#d62728', r'$s_{stop}$', 'tick'),
], key=lambda it: it[0])

BASE_LEN_M = 14.0    # metres, distance to the nearest label
STEP_LEN_M = 11.0    # metres, added per stacked item

for i, (s_val, color, label, kind) in enumerate(items):
    anchor_local = draw_tick(s_val, color) if kind == 'tick' else marker(s_val)
    anchor_disp = point3857(*anchor_local)
    label_local = np.array(anchor_local) + DIR_LOCAL * (BASE_LEN_M + i * STEP_LEN_M)
    label_disp = point3857(*label_local)
    callout_topmid(anchor_disp, label_disp, label, color)

ax.set_xticks([])
ax.set_yticks([])
for spine in ax.spines.values():
    spine.set_visible(False)

fig.tight_layout()
OUT_PNG = '../figures/nomenclature_location11.png'
OUT_PDF = '../figures/nomenclature_location11.pdf'
fig.savefig(OUT_PNG, bbox_inches='tight', dpi=300)
fig.savefig(OUT_PDF, bbox_inches='tight', dpi=300)
print('Saved', OUT_PNG, OUT_PDF)

# #############################################################################
# MAIN: LOCATION 7
# #############################################################################
date     = "2025-09-29"
timeslot = "AM1"
loc_num  = 7

intersection, code = BikeZ_Config.get_intersection_code(date, loc_num, timeslot)
print(f"Intersection: {intersection}, Code: {code}")

registry_path = f'../data/registry_location{loc_num}.pkl'
registry = pickle.load(open(registry_path, 'rb'))
geometry_store   = registry['geometry_store']
segment_registry = registry['segment_registry']

x_offset = geometry_store['x_offset']
y_offset = geometry_store['y_offset']

RING_GEOM_KEY = 'Bullingerpl_RA_Ring'
RING_SEG_KEY = 'Bullingerpl_RA_CCW'
EXAMPLE_LEG = 'Bullingerstr'   # clean entry/exit pair, no s=0 seam wrap
RING_COLOR = '#1f77b4'      # ring centerline
LEG_COLOR = '#17becf'       # Bullingerstr arm, teal
TURN_COLOR = '#f2c14e'      # both turn splines, amber
MARGIN_M = 18.0
STUB_MAX_LEN = 35.0   # metres of the example leg's arm to draw (crop-sized)

ring_geo = geometry_store[RING_GEOM_KEY]
ring_seg = segment_registry[RING_SEG_KEY]
cx, cy = ring_geo['center']
R = ring_geo['radius']
r_in, r_out = ring_geo['r_inner'], ring_geo['r_outer']
theta0 = np.radians(ring_geo['theta0_deg'])

s_entry = ring_geo[f's_entry_{EXAMPLE_LEG}']
s_exit = ring_geo[f's_exit_{EXAMPLE_LEG}']


def stub_domain(s_change, L, near_is_zero):
    """The side of the s_change split that's FAR from the ring (the
    naturally longer arm), chosen by proximity rather than segment length,
    so context legs read as real roads rather than tiny disconnected dashes."""
    return (s_change, L) if near_is_zero else (0.0, s_change)


def ring_angle(s_val):
    """CCW bearing (rad, standard math convention) for arc-length s_val."""
    return s_val / R + theta0


def ring_point_local(s_val, radius=R):
    th = ring_angle(s_val)
    return cx + radius * np.cos(th), cy + radius * np.sin(th)


# #############################################################################
# FIGURE
# #############################################################################
fig, ax = plt.subplots(figsize=(4, 4))

vp = ring_seg['validity_polygon']
minx, miny, maxx, maxy = vp.bounds
minx, miny = minx - MARGIN_M, miny - MARGIN_M
maxx, maxy = maxx + MARGIN_M, maxy + MARGIN_M

mx, my = to_3857([minx, maxx], [miny, maxy], x_offset, y_offset)
ax.set_xlim(mx[0], mx[1])
ax.set_ylim(my[0], my[1])
ax.set_aspect('equal')

USE_BASEMAP = True
if USE_BASEMAP:
    ctx.add_basemap(ax, crs='EPSG:3857', source=SWISSTOPO_URL,
                     zoom=BASEMAP_ZOOM, attribution=False)
    road_ctx_color = 'white'
else:
    ax.set_facecolor('#cfcfcf')
    road_ctx_color = 'white'


def patch_xy_holes(poly_local, facecolor, edgecolor, face_alpha, edge_alpha,
                    linewidth=1.6, linestyle='--', zorder=3):
    """
    Fill + border for a polygon that may have interior rings (holes) -- an
    annulus, here. ax.fill() only handles a simple exterior ring, so holes
    need an explicit Path with MOVETO/LINETO/CLOSEPOLY per ring (matches
    tools_utils._polygon_patch's approach, but built directly against
    already-projected EPSG:3857 coordinates). Face and edge alphas are
    baked into the RGBA colors themselves (rather than the patch's single
    `alpha`) so the faint fill doesn't also wash out the border.
    """
    if poly_local is None or poly_local.is_empty:
        return
    polys = poly_local.geoms if isinstance(poly_local, MultiPolygon) else [poly_local]
    fc = mcolors.to_rgba(facecolor, face_alpha)
    ec = mcolors.to_rgba(edgecolor, edge_alpha)
    for p in polys:
        verts, codes = [], []
        for ring in [p.exterior, *p.interiors]:
            xs, ys = ring.xy
            mx_, my_ = to_3857(np.array(xs), np.array(ys), x_offset, y_offset)
            pts = list(zip(mx_, my_))
            verts += pts
            codes += [Path.MOVETO] + [Path.LINETO] * (len(pts) - 2) + [Path.CLOSEPOLY]
        patch = PathPatch(Path(verts, codes), facecolor=fc, edgecolor=ec,
                           linewidth=linewidth, linestyle=linestyle, zorder=zorder)
        ax.add_patch(patch)


# --- other legs: full context arms (the far side of each leg's own
# s_change split, i.e. the naturally longer stretch of road), unlabeled,
# bridged into the ring via their own turn splines, so the roundabout reads
# as a real multi-leg site without competing with the one worked example --
for k, v in geometry_store.items():
    if not _is_axis_entry(k, v) or v.get('periodic') or k == EXAMPLE_LEG:
        continue
    tck_o, unew_o, cum_o = v['spline']
    L_o = v['total_length']
    s_change_o = v.get('s_change')
    if s_change_o is None:
        continue

    # true endpoints via spline parameter bounds (not arc-length interp,
    # which is unreliable at a degenerate [0, 0] window)
    x0, y0 = splev(unew_o[0], tck_o)
    xL, yL = splev(unew_o[-1], tck_o)
    d0 = np.hypot(x0 - cx, y0 - cy)
    dL = np.hypot(xL - cx, yL - cy)
    near_is_zero = d0 < dL

    s0, s1 = stub_domain(s_change_o, L_o, near_is_zero)
    xo, yo = _spline_xy(tck_o, unew_o, cum_o, s0, s1, n=40)
    plot_xy(xo, yo, color=road_ctx_color, lw=2.2, alpha=0.55, zorder=2,
            solid_capstyle='round')

    # bridge the gap into the ring with this leg's own turn splines,
    # same faint context styling as the arm stub above
    for direction in ('EB', 'WB', 'NB', 'SB'):
        for turn_key in (f'turn_{k}_{direction}_2_{RING_SEG_KEY}',
                          f'turn_{RING_SEG_KEY}_2_{k}_{direction}'):
            turn_geo = geometry_store.get(turn_key)
            if turn_geo is None:
                continue
            tck_t, unew_t, cum_t = turn_geo['spline']
            L_t = turn_geo['total_length']
            xt, yt = _spline_xy(tck_t, unew_t, cum_t, 0, L_t, n=40)
            plot_xy(xt, yt, color=road_ctx_color, lw=2.2, alpha=0.55,
                    zorder=2, solid_capstyle='round')

# --- ring centerline (full circle) ------------------------------------------
th_full = np.linspace(0, 2 * np.pi, 400)
x_ring = cx + R * np.cos(th_full)
y_ring = cy + R * np.sin(th_full)
plot_xy(x_ring, y_ring, color=RING_COLOR, lw=3.0, zorder=4, solid_capstyle='round')

# --- example leg: its arm (cropped near the ring, amber) + both turn
# splines (teal highlight), so the one worked example reads as a single
# coherent "in and out" movement through the roundabout -------------------
example_geo = geometry_store[EXAMPLE_LEG]
tck_e, unew_e, cum_e = example_geo['spline']
L_e = example_geo['total_length']
s_change_e = example_geo['s_change']
arm0, arm1 = arm_domain(s_change_e, L_e, max_len=STUB_MAX_LEN)
xe, ye = _spline_xy(tck_e, unew_e, cum_e, arm0, arm1, n=120)
plot_xy(xe, ye, color=LEG_COLOR, lw=2.6, alpha=0.85, zorder=3, solid_capstyle='round')

for turn_key in [f'turn_{EXAMPLE_LEG}_EB_2_{RING_SEG_KEY}',
                  f'turn_{RING_SEG_KEY}_2_{EXAMPLE_LEG}_WB']:
    turn_geo = geometry_store[turn_key]
    tck_t, unew_t, cum_t = turn_geo['spline']
    L_t = turn_geo['total_length']
    xt, yt = _spline_xy(tck_t, unew_t, cum_t, 0, L_t, n=100)
    plot_xy(xt, yt, color=TURN_COLOR, lw=3.0, zorder=5, solid_capstyle='round')

# --- validity polygon (annulus): faint fill + fully-opaque dashed border ---
patch_xy_holes(vp, facecolor=RING_COLOR, edgecolor=RING_COLOR,
               face_alpha=0.10, edge_alpha=0.9, zorder=3)

# --- ring center marker -----------------------------------------------------
p_center = point3857(cx, cy)
ax.scatter(*p_center, marker='+', color='black', s=110, zorder=10, linewidth=1.8)

# --- s = 0 reference (due east from center) ---------------------------------
p0_in = point3857(*ring_point_local(0.0, r_in))
p0_out = point3857(*ring_point_local(0.0, r_out))
plot_xy([ring_point_local(0.0, r_in)[0], ring_point_local(0.0, r_out)[0]],
        [ring_point_local(0.0, r_in)[1], ring_point_local(0.0, r_out)[1]],
        color='black', lw=2.2, zorder=8)
s0_anchor_local = ring_point_local(0.0, r_out)
s0_label_local = np.array(s0_anchor_local) + np.array([10.0, -2.0])
callout_topmid(point3857(*s0_anchor_local), point3857(*s0_label_local),
               r'$s=0$', 'black')

# --- CCW travel-direction arrow ---------------------------------------------
th_dir = np.radians(270)   # arbitrary angle away from s=0 and the example gates
s_dir = th_dir * R
p_dir0 = ring_point_local(s_dir - 2.0)
p_dir1 = ring_point_local(s_dir + 2.0)
p0d = point3857(*p_dir0)
p1d = point3857(*p_dir1)
ax.annotate('', xy=p1d, xytext=p0d,
            arrowprops=dict(arrowstyle='-|>', color=RING_COLOR, lw=2.4,
                             mutation_scale=22), zorder=6)

p_before = point3857(*ring_point_local(s_dir - 3.0))
p_after = point3857(*ring_point_local(s_dir + 3.0))
angle_deg = np.degrees(np.arctan2(p_after[1] - p_before[1], p_after[0] - p_before[0]))
if angle_deg > 90:
    angle_deg -= 180
elif angle_deg < -90:
    angle_deg += 180
lbl_local = ring_point_local(s_dir, radius=r_out - 2.0)
ax.annotate('CCW', point3857(*lbl_local), fontsize=9.5, color=RING_COLOR,
            fontweight='bold', zorder=11, ha='center', va='center',
            rotation=angle_deg, rotation_mode='anchor')

# --- entry / exit gates for one example leg ---------------------------------
gate_colors = {'entry': 'seagreen', 'exit': 'crimson'}
GATE_LABEL_DIR = {
    'entry': np.array([-0.5, -4.0]),
    'exit':  np.array([-0.5, 8.0]),
}
GATE_LABEL_LEN_M = {
    'entry': 10.0,
    'exit': 18.0,
}

for kind, s_val, color in [('exit', s_exit, gate_colors['exit']),
                            ('entry', s_entry, gate_colors['entry'])]:
    p_in = ring_point_local(s_val, r_in)
    p_out = ring_point_local(s_val, r_out)
    plot_xy([p_in[0], p_out[0]], [p_in[1], p_out[1]], color=color, lw=2.6, zorder=8)
    anchor_local = np.array(p_out)
    dir_vec = GATE_LABEL_DIR[kind] / np.linalg.norm(GATE_LABEL_DIR[kind])
    label_local = anchor_local + dir_vec * GATE_LABEL_LEN_M[kind]
    callout_topmid(point3857(*anchor_local), point3857(*label_local),
                   f's_{kind}_{EXAMPLE_LEG}', color)

ax.set_xticks([])
ax.set_yticks([])
for spine in ax.spines.values():
    spine.set_visible(False)

fig.tight_layout()
OUT_PNG = '../figures/nomenclature_location7.png'
OUT_PDF = '../figures/nomenclature_location7.pdf'
fig.savefig(OUT_PNG, bbox_inches='tight', dpi=300)
fig.savefig(OUT_PDF, bbox_inches='tight', dpi=300)
print('Saved', OUT_PNG, OUT_PDF)