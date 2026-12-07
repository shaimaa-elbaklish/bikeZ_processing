"""
TITLE OF PAPAER
-------------------------------------------
Authors:        Shaimaa El-Baklish
Organization:   ETH Zürich, Switzerland, IVT - Institute for Transportation Planning and Systems
Development:    2025
Submitted to:   JOURNAL
-------------------------------------------
"""

# #############################################################################
# IMPORTS
# #############################################################################
import gc
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from _constants import BikeZ_Config
from tools_utils import extract_all_gaps

# #############################################################################
# CONSTANTS
# #############################################################################
# Configuration
BikeZ_Config = BikeZ_Config()

# ── global font sizes ─────────────────────────────────────────────────────────
FS_TITLE   = 13   # subplot titles
FS_LABEL   = 12   # axis labels
FS_ANNOT   = 12   # annotations
FS_TICK    = 10   # axis tick labels
FS_LEGEND  = 10   # legend entries
plt.rcParams.update({
    'axes.labelsize': FS_LABEL, 
    'axes.titlesize': FS_TITLE,
    'legend.fontsize': FS_LEGEND, 
    'xtick.labelsize': FS_TICK, 
    'ytick.labelsize': FS_TICK,
})

# #############################################################################
# FIGURE 1: Distribution of gaps
# #############################################################################
# --- Step 1: Get gaps statsistics ---
all_gaps_df = None
gap_nums_df = []
for mode in BikeZ_Config.avail_modes:
    for date in BikeZ_Config.avail_dates:
        campaign = f"Zurich_2025{date[5:7]}" 
        data_root = BikeZ_Config.data_root[campaign][mode]
        for loc in BikeZ_Config.avail_intersections[date]:
            intersection, code = loc
            all_timeslots = BikeZ_Config.avail_timeslots[date][(intersection, code)]
            for timeslot in all_timeslots:
                filename = f"trajectories_{mode}s_{date}_{intersection}_{timeslot}_{code}-1.csv"
                df = pd.read_csv(data_root + f"{date}/{intersection}/{filename}")
                df['datetime'] = pd.to_datetime(df['datetime'], format='ISO8601')
                df['missing'] = (df['speed(km/h)'] == -1)
                df = df.rename(columns={'time(s)': 'time'})
                ref_datetime = df['datetime'].min()
                ref_time = df.loc[(df['datetime'] == ref_datetime) & (df['time'] >= 0), 'time'].unique()[0]
                df['time'] = df['datetime'].apply(lambda x: np.round((x - ref_datetime).total_seconds() + ref_time, decimals=3))
                df = df.sort_values(by=['veh_id', 'time'], ascending=True)
                if df.missing.any():
                    gaps_df = extract_all_gaps(df)
                else:
                    gaps_df = pd.DataFrame(columns=['veh_id', 'start_time', 'end_time', 'n_points', 'duration'])
                
                # # Group consecutive missing rows into gaps per vehicle
                # gap_records = []
                # for veh_id, veh_df in df.groupby('veh_id'):
                #     missing = veh_df['missing'].values
                #     times = veh_df['time'].values
                    
                #     in_gap = False
                #     gap_start = None
                #     for i, m in enumerate(missing):
                #         if m and not in_gap:
                #             in_gap = True
                #             gap_start = i
                #         elif not m and in_gap:
                #             gap_len = i - gap_start  # number of missing frames
                #             gap_duration = times[i] - times[gap_start]  # seconds
                #             gap_records.append({
                #                 'veh_id': veh_id,
                #                 'gap_start_idx': gap_start,
                #                 'gap_len_frames': gap_len,
                #                 'gap_duration_s': gap_duration
                #             })
                #             in_gap = False
                    
                #     # Handle gap that runs to end of trajectory
                #     if in_gap:
                #         gap_len = len(missing) - gap_start
                #         gap_duration = times[-1] - times[gap_start]
                #         gap_records.append({
                #             'veh_id': veh_id,
                #             'gap_start_idx': gap_start,
                #             'gap_len_frames': gap_len,
                #             'gap_duration_s': gap_duration
                #         })
                
                # gaps_df = pd.DataFrame(gap_records)
                gaps_df['mode'] = mode
                gaps_df['date'] = date
                gaps_df['intersection'] = intersection
                gaps_df['code'] = code
                gaps_df['timeslot'] = timeslot
                if all_gaps_df is None:
                    all_gaps_df = gaps_df.copy()
                else:
                    all_gaps_df = pd.concat((all_gaps_df, gaps_df), ignore_index=True)
                gap_nums_df.append({
                    'mode': mode, 'date': date, 'intersection': intersection,
                    'code': code, 'timeslot': timeslot,
                    'num_gap_vehicles': 0 if gaps_df.empty else gaps_df['veh_id'].nunique(),
                    'total_vehicles': df['veh_id'].nunique()
                })
                
                del df
                gc.collect()

gap_nums_df = pd.DataFrame(gap_nums_df)
print(all_gaps_df['duration'].describe())

# sys.exit(1)

all_gaps_df['location_num'] = all_gaps_df.apply(
    lambda r: BikeZ_Config.location_map.get((r['date'][5:7], r['intersection'], r['code'])), axis=1
)
gap_nums_df['location_num'] = gap_nums_df.apply(
    lambda r: BikeZ_Config.location_map.get((r['date'][5:7], r['intersection'], r['code'])), axis=1
)

locations = sorted(all_gaps_df['location_num'].unique())
x = np.arange(len(locations))
colors = {'bike': '#2196F3', 'vehicle': '#FF7043'}
width = 0.35


# --- Step 2: Plot Gap Distributions ---
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# LEFT: Boxplot — bike gap duration only
ax = axes[0]
bike_data = [
    all_gaps_df[(all_gaps_df['location_num'] == loc) &
                (all_gaps_df['mode'] == 'bike')]['duration'].dropna().values
    for loc in locations
]
bp = ax.boxplot(
    bike_data,
    positions=x,
    widths=0.5,
    patch_artist=True,
    boxprops=dict(facecolor=colors['bike'], alpha=0.7),
    medianprops=dict(color='black', linewidth=2),
    whiskerprops=dict(color=colors['bike']),
    capprops=dict(color=colors['bike']),
    flierprops=dict(marker='o', color=colors['bike'], alpha=0.4, markersize=4),
    manage_ticks=False
)
ax.set_xticks(x)
ax.set_xticklabels(locations)
ax.set_xlabel('Location', fontsize=FS_LABEL)
ax.set_ylabel('Gap Duration [s]', fontsize=FS_LABEL)
# ax.set_title('Gap Duration Distribution\n(Bicycles only)', fontsize=FS_TITLE)
ax.tick_params(axis='both', labelsize=FS_TICK)
# ax.grid(axis='y', alpha=0.3)

# RIGHT: Bar chart — frequency of vehicles with gaps (mean + std), both modes
ax = axes[1]
gap_nums_df['gap_freq'] = gap_nums_df['num_gap_vehicles'] / gap_nums_df['total_vehicles']

for i, mode in enumerate(['bike', 'vehicle']):
    agg = (
        gap_nums_df[gap_nums_df['mode'] == mode]
        .groupby('location_num')['gap_freq']
        .agg(['mean', 'std'])
        .reindex(locations)
    )
    offset = (i - 0.5) * width
    ax.bar(
        x + offset,
        agg['mean'],
        width=width * 0.9,
        color=colors[mode],
        alpha=0.7,
        label=mode
    )

    # # Clip only the lower error so mean - lower_err >= 0
    # lower_err = np.minimum(agg['std'], agg['mean'])
    # upper_err = agg['std']
    # yerr = np.vstack([lower_err, upper_err])
    ax.errorbar(
        x + offset,
        agg['mean'],
        yerr=agg['std'], #yerr,
        fmt='none',
        color='black',
        capsize=4,
        linewidth=1.2
    )

ax.set_xticks(x)
ax.set_xticklabels(locations)
ax.set_xlabel('Location', fontsize=FS_LABEL)
ax.set_ylabel('Fraction of Entities with Gaps', fontsize=FS_LABEL)
# ax.set_title('Frequency of Entities with Gaps\n(Bike vs. Vehicle)', fontsize=FS_TITLE)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
ax.tick_params(axis='both', labelsize=FS_TICK)
ax.legend(fontsize=FS_LEGEND)
# ax.grid(axis='y', alpha=0.3)

fig.tight_layout()
fig.savefig("../figures/Gaps_Distribution.pdf", dpi=300, bbox_inches='tight')
fig.savefig("../figures/Gaps_Distribution.png", dpi=300, bbox_inches='tight')
plt.show()
sys.exit(1)

# #############################################################################
# FIGURE 2: EKF results representative case
# #############################################################################
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset


MODE = BikeZ_Config.avail_modes[0]          # bike
OUT_DIR = '../figures/'

# bike_id=None -> automatically pick the bike with the longest gap in that file.
# Fill in / adjust the per-example plot settings as needed.
EXAMPLES = [
    dict(date='2025-06-17', loc_num=4, timeslot='AM3', bike_id=498,
         ylim_xy=None, ylim_speed=(0, 10), ylim_acc=(-1, 1),
         legend_loc='upper right', legend_ncols=1, # inset_loc='lower left'),
         inset_box=(0.05, 0.05, 0.40, 0.30)),
    dict(date='2025-06-17', loc_num=2, timeslot='PM1', bike_id=196,
         ylim_xy=None, ylim_speed=(0, 10), ylim_acc=(-1, 2),
         legend_loc='upper center', legend_ncols=2, # inset_loc='lower left'),
         inset_box=(0.15, 0.02, 0.50, 0.40)),
]

# ── font sizes ────────────────────────────────────────────────────────────────
FS_TITLE, FS_LABEL, FS_TICK, FS_LEGEND = 13, 12, 10, 9.5
plt.rcParams.update({
    'axes.labelsize': FS_LABEL, 'axes.titlesize': FS_TITLE,
    'legend.fontsize': FS_LEGEND, 'xtick.labelsize': FS_TICK, 'ytick.labelsize': FS_TICK,
})

# ── colors ────────────────────────────────────────────────────────────────────
COLOR_RAW   = 'gray'
COLOR_EKF   = 'steelblue'
COLOR_GAP   = 'darkorange'
COLOR_ACCEL = 'firebrick'


# #############################################################################
# HELPERS
# #############################################################################
def load_ekf_file(cfg):
    date = cfg['date']
    campaign = f"Zurich_2025{date[5:7]}"                       # June or September
    data_root = BikeZ_Config.data_root[campaign][MODE]
    intersection, code = BikeZ_Config.get_intersection_code(date, cfg['loc_num'], cfg['timeslot'])
    filename = f"trajectories_{MODE}s_{date}_{intersection}_{cfg['timeslot']}_{code}-1-ekf"
    df = pd.read_parquet(data_root + f"{date}/{intersection}/{filename}.parquet")
    return df, intersection, code


def find_gaps(df):
    """Contiguous runs of `missing` samples per vehicle."""
    records = []
    for veh_id, veh_df in df.groupby('veh_id'):
        missing = veh_df['missing'].to_numpy()
        times = veh_df['time'].to_numpy()
        in_gap, gap_start = False, None
        for i, m in enumerate(missing):
            if m and not in_gap:
                in_gap, gap_start = True, i
            elif not m and in_gap:
                records.append(dict(veh_id=veh_id, gap_start_idx=gap_start,
                                    gap_len_frames=i - gap_start,
                                    gap_duration_s=times[i] - times[gap_start]))
                in_gap = False
        if in_gap:                                             # gap runs to the end
            records.append(dict(veh_id=veh_id, gap_start_idx=gap_start,
                                gap_len_frames=len(missing) - gap_start,
                                gap_duration_s=times[-1] - times[gap_start]))
    return pd.DataFrame(records)


def plot_example(cfg):
    df, intersection, code = load_ekf_file(cfg)

    # --- select the bike ---------------------------------------------------------
    bike_id = cfg['bike_id']
    if bike_id is None:
        gaps_all = find_gaps(df)
        bike_id = gaps_all.groupby('veh_id')['gap_duration_s'].max().idxmax()
    veh = df[df['veh_id'] == bike_id].copy().reset_index(drop=True)
    gaps = find_gaps(veh)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle(f'Gap Inference + EKF-RTS Filtering: Bicycle ID {bike_id}\n'
                 f'Gap duration = {gaps["gap_duration_s"].max():.2f} s',
                 fontsize=FS_TITLE)

    # ============================ LEFT: x-y trajectory ============================
    ax = axes[0]
    obs = veh[~veh['missing']]
    ax.scatter(obs['x'], obs['y'], s=10, color=COLOR_RAW, alpha=0.5, zorder=2,
               edgecolors='none', label='Raw observations')
    ax.plot(veh['x_ekf'], veh['y_ekf'], color=COLOR_EKF, linewidth=1.6,
            alpha=0.9, zorder=3, label='EKF+RTS trajectory')

    for i, (_, gap) in enumerate(gaps.iterrows()):
        s = int(gap['gap_start_idx']); e = int(s + gap['gap_len_frames'])
        g = veh.iloc[s:e + 1]
        ax.plot(g['x_ekf'], g['y_ekf'], color=COLOR_GAP, linewidth=2.5, zorder=4,
                label='Inferred gap' if i == 0 else '_nolegend_')
        ax.scatter(g['x_ekf'].iloc[0], g['y_ekf'].iloc[0], color=COLOR_GAP, s=70,
                   marker='^', zorder=5, edgecolors='black', linewidths=0.6)
        ax.scatter(g['x_ekf'].iloc[-1], g['y_ekf'].iloc[-1], color=COLOR_GAP, s=70,
                   marker='v', zorder=5, edgecolors='black', linewidths=0.6)

    # --- inset: first gap + context ----------------------------------------------
    if len(gaps) > 0:
        first = gaps.iloc[0]
        s = int(first['gap_start_idx']); e = int(s + first['gap_len_frames'])
        context = 50                                            # frames before/after
        zoom = veh.iloc[max(0, s - context):min(len(veh) - 1, e + context) + 1]
        g = veh.iloc[s:e + 1]
        obs_zoom = zoom[~zoom['missing']]
        
        # axins = inset_axes(ax, width='42%', height='36%', loc=cfg['inset_loc'], borderpad=1.2)
        x0, y0, w, h = cfg.get('inset_box', (0.05, 0.05, 0.40, 0.30))   # axes fractions
        axins = inset_axes(ax, width='100%', height='100%',
                           bbox_to_anchor=(x0, y0, w, h),
                           bbox_transform=ax.transAxes, borderpad=0)
        axins.plot(zoom['x_ekf'], zoom['y_ekf'], color=COLOR_EKF, linewidth=1.6, alpha=0.9)
        axins.scatter(obs_zoom['x'], obs_zoom['y'], s=14, color=COLOR_RAW, alpha=0.6,
                      zorder=2, edgecolors='none')
        axins.plot(g['x_ekf'], g['y_ekf'], color=COLOR_GAP, linewidth=2.5, zorder=4)
        axins.scatter(g['x_ekf'].iloc[0], g['y_ekf'].iloc[0], color=COLOR_GAP, s=70,
                      marker='^', zorder=5, edgecolors='black', linewidths=0.6)
        axins.scatter(g['x_ekf'].iloc[-1], g['y_ekf'].iloc[-1], color=COLOR_GAP, s=70,
                      marker='v', zorder=5, edgecolors='black', linewidths=0.6)

        margin = 2.0                                            # metres
        axins.set_xlim(zoom['x_ekf'].min() - margin, zoom['x_ekf'].max() + margin)
        axins.set_ylim(zoom['y_ekf'].min() - margin, zoom['y_ekf'].max() + margin)
        axins.set_aspect('equal')
        axins.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        for sp in axins.spines.values():
            sp.set_edgecolor('black'); sp.set_linewidth(0.8)
        mark_inset(ax, axins, loc1=2, loc2=4, fc='none', ec='black', linewidth=0.8)

    ax.set_xlabel('x [m]', fontsize=FS_LABEL)
    ax.set_ylabel('y [m]', fontsize=FS_LABEL)
    ax.tick_params(axis='both', labelsize=FS_TICK)
    if cfg['ylim_xy'] is not None:
        ax.set_ylim(cfg['ylim_xy'])

    ax.scatter(veh['x_ekf'].iloc[0], veh['y_ekf'].iloc[0], color='black', marker='*',
               s=160, zorder=6, label='Trajectory start')
    ax.scatter(veh['x_ekf'].iloc[-1], veh['y_ekf'].iloc[-1], color='black', marker='X',
               s=110, zorder=6, label='Trajectory end')
    ax.legend(fontsize=FS_LEGEND, frameon=True, loc=cfg['legend_loc'], ncols=cfg['legend_ncols'])

    # ===================== RIGHT: speed and acceleration vs time ==================
    ax2 = axes[1]
    t = veh['time'].to_numpy()
    ax2.plot(t, veh['speed'] / 3.6, color=COLOR_RAW, linewidth=1.0, alpha=0.6, label='Speed (raw)')
    ax2.plot(t, veh['speed_ekf'] / 3.6, color=COLOR_EKF, linewidth=1.8, label='Speed (EKF+RTS)')

    ax2b = ax2.twinx()
    ax2b.plot(t, veh['a_ekf'], color=COLOR_ACCEL, linewidth=1.3, linestyle='--',
              label='Acceleration (EKF+RTS)')
    ax2b.axhline(0, color='black', linewidth=0.6, alpha=0.6)
    ax2b.set_ylabel(r'Acceleration [m/s$^2$]', fontsize=FS_LABEL)
    ax2b.tick_params(axis='y', labelsize=FS_TICK)
    ax2b.set_ylim(cfg['ylim_acc'])

    for i, (_, gap) in enumerate(gaps.iterrows()):
        s = int(gap['gap_start_idx']); e = int(s + gap['gap_len_frames'])
        ax2.axvspan(veh['time'].iloc[min(s, len(veh) - 1)], veh['time'].iloc[min(e, len(veh) - 1)],
                    alpha=0.15, color=COLOR_GAP, label='Gap region' if i == 0 else '_nolegend_')

    ax2.set_xlabel('Time [s]', fontsize=FS_LABEL)
    ax2.set_ylabel('Speed [m/s]', fontsize=FS_LABEL)
    ax2.tick_params(axis='both', labelsize=FS_TICK)
    ax2.set_ylim(cfg['ylim_speed'])

    l1, lab1 = ax2.get_legend_handles_labels()
    l2, lab2 = ax2b.get_legend_handles_labels()
    ax2.legend(l1 + l2, lab1 + lab2, fontsize=FS_LEGEND, frameon=True, loc='upper left')

    fig.tight_layout()
    stem = f"{OUT_DIR}EKF_{MODE}_{cfg['date']}_{intersection}_{code}_{cfg['timeslot']}_veh{bike_id}"
    fig.savefig(stem + '.pdf', dpi=300, bbox_inches='tight')
    fig.savefig(stem + '.png', dpi=300, bbox_inches='tight')
    print('Saved', stem)
    plt.show()


def draw_example(axes, cfg, letters, show_legend=True):
    """Draw one example into a pair of axes (x-y path | speed/acceleration)."""
    df, intersection, code = load_ekf_file(cfg)

    bike_id = cfg['bike_id']
    if bike_id is None:
        gaps_all = find_gaps(df)
        bike_id = gaps_all.groupby('veh_id')['gap_duration_s'].max().idxmax()
    veh = df[df['veh_id'] == bike_id].copy().reset_index(drop=True)
    gaps = find_gaps(veh)
    print(f"{letters}: bike {bike_id}, loc {cfg['loc_num']}, {cfg['date']} {cfg['timeslot']}, "
          f"gap = {gaps['gap_duration_s'].max():.2f} s")      # for the caption

    # ============================ LEFT: x-y trajectory ============================
    ax = axes[0]
    obs = veh[~veh['missing']]
    ax.scatter(obs['x'], obs['y'], s=10, color=COLOR_RAW, alpha=0.5, zorder=2,
               edgecolors='none', label='Raw observations')
    ax.plot(veh['x_ekf'], veh['y_ekf'], color=COLOR_EKF, linewidth=1.6,
            alpha=0.9, zorder=3, label='EKF+RTS trajectory')

    for i, (_, gap) in enumerate(gaps.iterrows()):
        s = int(gap['gap_start_idx']); e = int(s + gap['gap_len_frames'])
        g = veh.iloc[s:e + 1]
        ax.plot(g['x_ekf'], g['y_ekf'], color=COLOR_GAP, linewidth=2.5, zorder=4,
                label='Inferred gap' if i == 0 else '_nolegend_')
        ax.scatter(g['x_ekf'].iloc[0], g['y_ekf'].iloc[0], color=COLOR_GAP, s=70,
                   marker='^', zorder=5, edgecolors='black', linewidths=0.6)
        ax.scatter(g['x_ekf'].iloc[-1], g['y_ekf'].iloc[-1], color=COLOR_GAP, s=70,
                   marker='v', zorder=5, edgecolors='black', linewidths=0.6)
    
    ax.margins(x=0.08, y=0.12)
    
    if len(gaps) > 0:
        first = gaps.iloc[0]
        s = int(first['gap_start_idx']); e = int(s + first['gap_len_frames'])
        context = 50
        zoom = veh.iloc[max(0, s - context):min(len(veh) - 1, e + context) + 1]
        g = veh.iloc[s:e + 1]
        obs_zoom = zoom[~zoom['missing']]

        # axins = inset_axes(ax, width='42%', height='36%', loc=cfg['inset_loc'], borderpad=1.2)
        x0, y0, w, h = cfg.get('inset_box', (0.05, 0.05, 0.40, 0.30))   # axes fractions
        axins = inset_axes(ax, width='100%', height='100%',
                           bbox_to_anchor=(x0, y0, w, h),
                           bbox_transform=ax.transAxes, borderpad=0)
        axins.plot(zoom['x_ekf'], zoom['y_ekf'], color=COLOR_EKF, linewidth=1.6, alpha=0.9)
        axins.scatter(obs_zoom['x'], obs_zoom['y'], s=14, color=COLOR_RAW, alpha=0.6,
                      zorder=2, edgecolors='none')
        axins.plot(g['x_ekf'], g['y_ekf'], color=COLOR_GAP, linewidth=2.5, zorder=4)
        axins.scatter(g['x_ekf'].iloc[0], g['y_ekf'].iloc[0], color=COLOR_GAP, s=70,
                      marker='^', zorder=5, edgecolors='black', linewidths=0.6)
        axins.scatter(g['x_ekf'].iloc[-1], g['y_ekf'].iloc[-1], color=COLOR_GAP, s=70,
                      marker='v', zorder=5, edgecolors='black', linewidths=0.6)
        margin = 1.0
        axins.set_xlim(zoom['x_ekf'].min() - margin, zoom['x_ekf'].max() + margin)
        axins.set_ylim(zoom['y_ekf'].min() - margin, zoom['y_ekf'].max() + margin)
        axins.set_aspect('equal')
        axins.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        for sp in axins.spines.values():
            sp.set_edgecolor('black'); sp.set_linewidth(0.8)
        mark_inset(ax, axins, loc1=2, loc2=4, fc='none', ec='black', linewidth=0.8)

    ax.set_xlabel('x [m]'); ax.set_ylabel('y [m]')
    if cfg['ylim_xy'] is not None:
        ax.set_ylim(cfg['ylim_xy'])
    ax.scatter(veh['x_ekf'].iloc[0], veh['y_ekf'].iloc[0], color='black', marker='*',
               s=160, zorder=6, label='Trajectory start')
    ax.scatter(veh['x_ekf'].iloc[-1], veh['y_ekf'].iloc[-1], color='black', marker='X',
               s=110, zorder=6, label='Trajectory end')
    if show_legend:
        ax.legend(fontsize=FS_LEGEND, frameon=True, loc=cfg['legend_loc'], ncols=cfg['legend_ncols'])
    ax.set_title(letters[0], loc='left', fontsize=FS_TITLE, fontweight='bold')

    # ===================== RIGHT: speed and acceleration vs time ==================
    ax2 = axes[1]
    t = veh['time'].to_numpy()
    ax2.plot(t, veh['speed'] / 3.6, color=COLOR_RAW, linewidth=1.0, alpha=0.6, label='Speed (raw)')
    ax2.plot(t, veh['speed_ekf'] / 3.6, color=COLOR_EKF, linewidth=1.8, label='Speed (EKF+RTS)')

    ax2b = ax2.twinx()
    ax2b.plot(t, veh['a_ekf'], color=COLOR_ACCEL, linewidth=1.3, linestyle='--',
              label='Acceleration (EKF+RTS)')
    ax2b.axhline(0, color='black', linewidth=0.6, alpha=0.6)
    ax2b.set_ylabel(r'Acceleration [m/s$^2$]')
    ax2b.set_ylim(cfg['ylim_acc'])

    for i, (_, gap) in enumerate(gaps.iterrows()):
        s = int(gap['gap_start_idx']); e = int(s + gap['gap_len_frames'])
        ax2.axvspan(veh['time'].iloc[min(s, len(veh) - 1)], veh['time'].iloc[min(e, len(veh) - 1)],
                    alpha=0.15, color=COLOR_GAP, label='Gap region' if i == 0 else '_nolegend_')

    ax2.set_xlabel('Time [s]'); ax2.set_ylabel('Speed [m/s]')
    ax2.set_ylim(cfg['ylim_speed'])
    l1, lab1 = ax2.get_legend_handles_labels()
    l2, lab2 = ax2b.get_legend_handles_labels()
    if show_legend:
        ax2.legend(l1 + l2, lab1 + lab2, fontsize=FS_LEGEND, frameon=True, loc='upper left')
    ax2.set_title(letters[1], loc='left', fontsize=FS_TITLE, fontweight='bold')

    return bike_id, intersection, code


# #############################################################################
# MAIN
# #############################################################################
fig, axs = plt.subplots(len(EXAMPLES), 2, figsize=(10, 4 * len(EXAMPLES)))

for i, cfg in enumerate(EXAMPLES):
    draw_example(axs[i], cfg, letters=(f'({"abcdefgh"[2 * i]})', f'({"abcdefgh"[2 * i + 1]})'),
                 show_legend=(i == 0))

fig.tight_layout()
stem = f"{OUT_DIR}EKF_examples"
fig.savefig(stem + '.pdf', dpi=300, bbox_inches='tight')
fig.savefig(stem + '.png', dpi=300, bbox_inches='tight')
print('Saved', stem)
plt.show()
