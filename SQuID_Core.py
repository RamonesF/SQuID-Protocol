"""
═══════════════════════════════════════════════════════════════════════════════
  SQuID_Core.py — SQuID (Segmentation and Quantification of Imaging Data), Core Protocol
  Version 1.0

  Osteocyte Lacunae Volume Analysis
  Micro-CT scalar data exported from segmentation software (e.g. Dragonfly ORS)

  ─────────────────────────────────────────────────────────────────────────────
  DESCRIPTION

  Takes a raw scalar CSV (e.g. exported from Dragonfly ORS) as input and
  returns a filtered population of target elements. All thresholds are
  derived from the specimen's own distribution; no external reference
  values are used.

  FIXED PARAMETERS

  Statistical multipliers (universal Tukey fence conventions):
    3.0  -> Volume upper bound:  Q3 + 3.0 × IQR  (outer fence)
    1.5  -> AR upper bound:      Q3 + 1.5 × IQR  (inner fence)

  Signal-anchored window:
    3.0  -> window = [sig_peak / 3.0,  sig_peak × 3.0]
           = ±log10(3.0) ≈ 0.48 log10 units around the signal peak.
           Fully data-derived — anchors on the specimen's own KDE signal peak.

  KDE algorithm tuning (not biological thresholds):
    0.30 -> min_log_sep = 30% of the specimen's own log10 volume range
    3    -> fallback valley = 3 × min_vol  (minimum 3-voxel µCT object;
           this "3" is FALLBACK_VALLEY_MULT, unrelated to VOXEL_FLOOR_N below,
           which also happens to equal 3)
    [0.05, 0.08, …] -> bandwidth sweep list
    [0.05, 0.03, 0.01] -> prominence fractions sweep

  ─────────────────────────────────────────────────────────────────────────────
  PIPELINE

  Step A  KDE Valley Detection
          Separates imaging noise from biological signal.
          Returns valley AND signal peak position.

  Step B  Signal-Anchored Adaptive Quartile Filters
          Q1/Q3 computed on a window centred on the KDE signal peak
          [peak/3 -> peak×3], NOT on the full post-valley population.

          Rationale: when the KDE valley lies close to the noise peak, the
          post-valley population retains residual sub-threshold noise that
          pulls Q1 downward and makes the volume minimum too permissive.
          Anchoring the window on the signal peak prevents this.

          B1 Volume:     Q1 (min) -> Q3 + 3×IQR (max)  — Tukey outer fence
          B2 AR:         max = Q3 + 1.5×IQR            — Tukey inner fence
          B3 Sphericity: min = Q1                       — lower bound only

  Output  Filtered CSV + 3-panel diagnostic figure + results dict
═══════════════════════════════════════════════════════════════════════════════
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde
import json
from datetime import datetime

__version__ = "1.0"


# ═════════════════════════════════════════════════════════════════════════════
#  USER CONFIGURATION — set the four variables below
# ═════════════════════════════════════════════════════════════════════════════

# 1. Full path to your raw scalar CSV (e.g. exported from Dragonfly ORS, no pre-filtering)
CSV_INPUT     = r"path/to/your/scalar_export.csv"

# 2. Species name used for output filenames (no spaces)
SPECIES_NAME  = "Species_name"

# 3. Folder where figures and filtered CSV will be saved
OUTPUT_DIR    = r"path/to/output/folder"

# 4. Isotropic voxel size in µm (check your scan metadata)
#    0.70 µm -> validated actinopterygian species (MorphoSource / Davesne 2020)
#    0.71 µm -> Neoceratodus forsteri (MCT beamline, Australian Synchrotron)
VOXEL_SIZE_UM = 0.70

# ═════════════════════════════════════════════════════════════════════════════

# ═════════════════════════════════════════════════════════════════════════════
#  ALGORITHM PARAMETERS
#  Tukey fence conventions and KDE tuning. Defaults reproduce the published
#  results; adjust only when adapting the protocol to a different feature type.
# ═════════════════════════════════════════════════════════════════════════════

VOXEL_FLOOR_N        = 3       # sub-resolution cut: objects below this many voxels are removed
FALLBACK_VALLEY_MULT = 3       # fallback valley = this multiple of the minimum observed volume
                                # (unrelated to VOXEL_FLOOR_N above; coincidentally the same value)

KDE_SCAN_PCT         = 99      # percentile at which the KDE input is clipped
KDE_BANDWIDTHS       = [0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25]  # bandwidth sweep list
KDE_PROMINENCE_SWEEP = [0.05, 0.03, 0.01]  # prominence fractions sweep
KDE_GRID_POINTS      = 3000    # resolution of the KDE evaluation grid
MIN_LOG_SEP_FRAC     = 0.30    # min noise-signal separation, as a fraction of the log10 volume range

WINDOW_FACTOR        = 3.0     # signal-anchored window = [peak / F, peak * F]
WINDOW_MIN_N         = 100     # if the window holds fewer particles, fall back to the full population

VOLUME_FENCE         = 3.0     # Volume upper bound = Q3 + F * IQR (Tukey outer fence)
AR_FENCE             = 1.5     # Aspect Ratio upper bound = Q3 + F * IQR (Tukey inner fence)



# ─────────────────────────────────────────────────────────────────────────────
#  COLUMN NAME NORMALISER
#  Maps scalar-export column headers (e.g. from Dragonfly ORS) to internal names.
#  Add entries here if your software, or export version, uses different column names.
# ─────────────────────────────────────────────────────────────────────────────

COLUMN_MAP = {
    'Volume (µm³)':                             'Volume',
    'volume (µm³)':                             'Volume',
    'Equivalent Spherical Diameter (µm)':       'ESD',
    'equivalent spherical diameter (µm)':       'ESD',
    'Aspect Ratio':                             'AR',
    'aspect ratio':                             'AR',
    'Sphericity':                               'Sph',
    'sphericity':                               'Sph',
    'Voxel count':                              'VC',
    'voxel count':                              'VC',
    'Volume/Surface Area (Lindblad 2005) (µm)': 'VolSA',
    '3D Solidity (Lindblad 2005)':              'Solidity',
}

REQUIRED_COLS = ['Volume', 'AR', 'Sph']


# ─────────────────────────────────────────────────────────────────────────────
#  DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_csv(path: str) -> pd.DataFrame:
    """Load a raw scalar CSV, normalise column names, drop invalid rows,
    and exclude sub-resolution particles (< 3 voxels).

    The 3-voxel floor is an instrumental resolution criterion: objects
    below this size are not geometrically resolved at the scanning
    resolution. The threshold scales with VOXEL_SIZE_UM declared above:
        min_vol = VOXEL_SIZE_UM³ × 3
    N_raw in the results reflects the post-exclusion count.
    """
    df = pd.read_csv(path, encoding='utf-8-sig')
    df.rename(columns=COLUMN_MAP, inplace=True)

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}\n"
            f"Columns found: {list(df.columns)}\n"
            f"Add the correct mapping to COLUMN_MAP at the top of this file."
        )

    df = df.dropna(subset=REQUIRED_COLS)
    df = df[(df['Volume'] > 0) & (df['AR'] > 0) & (df['Sph'] > 0)]

    # Sub-resolution exclusion: remove particles below 3-voxel volume floor
    min_vol   = (VOXEL_SIZE_UM ** 3) * VOXEL_FLOOR_N
    n_before  = len(df)
    df        = df[df['Volume'] > min_vol].reset_index(drop=True)
    n_removed = n_before - len(df)
    print(f"  [Load]   {n_before:,} total particles in CSV")
    print(f"  [Load]   {n_removed:,} removed (< 3 voxels, floor = {min_vol:.3f} µm³)")

    return df.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
#  STEP A — ADAPTIVE KDE VALLEY DETECTION
# ─────────────────────────────────────────────────────────────────────────────

def kde_valley(df: pd.DataFrame,
               bw_list: list = None,
               scan_pct: float = KDE_SCAN_PCT,
               verbose: bool = True) -> dict:
    """
    Find the valley between the noise peak and the signal peak in the
    log10(Volume) KDE. Also returns the signal peak — used in Step B
    to anchor the quartile window.

    All parameters adapt to the specimen's own data, no external reference.

    scan_pct (99):
        KDE input clipped at this percentile. No hard volume cap.

    min_log_sep = 30% of the specimen's own log10 volume range:
        Minimum separation between noise and signal peaks.
        Scales automatically with each specimen's dynamic range.

    prominence sweep [0.05 -> 0.03 -> 0.01]:
        Detection sensitivity relaxed progressively until a valid pair
        is found. Adapts to variable signal-to-noise across scans.

    Fallback (no valid pair found):
        valley = 3 × min_vol  (minimum 3-voxel µCT object, base data-derived)
        sig_peak = dominant peak in fallback KDE (best available estimate)
    """
    if bw_list is None:
        bw_list = KDE_BANDWIDTHS

    scan_limit = np.percentile(df['Volume'], scan_pct)
    log_data   = np.log10(df[df['Volume'] < scan_limit]['Volume'].dropna())

    log_range   = log_data.max() - log_data.min()
    min_log_sep = log_range * MIN_LOG_SEP_FRAC

    result = None

    for bw in bw_list:
        kde_fn  = gaussian_kde(log_data, bw_method=bw)
        x_log   = np.linspace(log_data.min(), log_data.max(), KDE_GRID_POINTS)
        density = kde_fn(x_log)

        for prom_frac in KDE_PROMINENCE_SWEEP:
            peaks, _ = find_peaks(density, prominence=density.max() * prom_frac)

            valid_pairs = []
            for i in range(len(peaks)):
                for j in range(i + 1, len(peaks)):
                    p1, p2  = sorted([peaks[i], peaks[j]], key=lambda p: x_log[p])
                    if x_log[p2] - x_log[p1] >= min_log_sep:
                        valid_pairs.append((p1, p2,
                                            10 ** x_log[p1],
                                            10 ** x_log[p2]))

            if valid_pairs:
                p1, p2, v_noise, v_signal = sorted(valid_pairs, key=lambda x: x[2])[0]
                between    = (x_log > x_log[p1]) & (x_log < x_log[p2])
                if between.sum() == 0:
                    continue
                valley_vol = 10 ** x_log[between][np.argmin(density[between])]

                result = dict(valley=valley_vol, noise_peak=v_noise,
                              sig_peak=v_signal, fallback=False,
                              bw=bw, prom_frac=prom_frac,
                              min_log_sep=min_log_sep,
                              x_log=x_log, density=density, peaks=peaks)
                break
        if result:
            break

    # ── Fallback ──────────────────────────────────────────────────────────────
    if result is None:
        min_vol    = df['Volume'].min()
        valley_vol = min_vol * FALLBACK_VALLEY_MULT
        bw_fb      = bw_list[-1]
        kde_fn     = gaussian_kde(log_data, bw_method=bw_fb)
        x_log      = np.linspace(log_data.min(), log_data.max(), KDE_GRID_POINTS)
        density    = kde_fn(x_log)
        peaks, _   = find_peaks(density, prominence=density.max() * KDE_PROMINENCE_SWEEP[-1])

        # Best available signal estimate = highest KDE peak
        sig_fb = (10 ** x_log[peaks[np.argmax(density[peaks])]]
                  if len(peaks) > 0 else None)

        result = dict(valley=valley_vol, noise_peak=None,
                      sig_peak=sig_fb, fallback=True,
                      bw=bw_fb, prom_frac=0.01,
                      min_log_sep=min_log_sep,
                      x_log=x_log, density=density, peaks=peaks)

        if verbose:
            print(f"  [KDE] [WARN]  No valid peak pair — "
                  f"fallback valley = {valley_vol:.3f} µm³  "
                  f"(= 3 × min_vol {min_vol:.3f})")
    else:
        if verbose:
            print(f"  [KDE] [OK] Valley = {result['valley']:.2f} µm³  "
                  f"| noise: {result['noise_peak']:.2f}  "
                  f"| signal: {result['sig_peak']:.1f}  "
                  f"| bw={result['bw']}  prom={result['prom_frac']}  "
                  f"| min_sep={result['min_log_sep']:.2f} log10 "
                  f"({10**result['min_log_sep']:.0f}×)")

    return result


# ─────────────────────────────────────────────────────────────────────────────
#  STEP B — SIGNAL-ANCHORED ADAPTIVE QUARTILE FILTERS
# ─────────────────────────────────────────────────────────────────────────────

def adaptive_filters(bio_df: pd.DataFrame,
                     kde_result: dict,
                     verbose: bool = True) -> dict:
    """
    Compute all filter thresholds from a signal-peak-centred window.

    WHY A WINDOW:
    After the KDE valley cut, the bio population can still contain residual
    sub-threshold noise — especially when the valley is close to the noise
    peak. These residual particles pull Q1 downward, making the volume
    minimum filter too permissive and lowering the final median.

    FIX: compute Q1/Q3 on a window [sig_peak/3 -> sig_peak×3].
    This is ±0.48 log10 units around the detected signal peak — wide enough
    to capture the full biological distribution, narrow enough to exclude
    residual noise. The window is FULLY DATA-DERIVED (anchors on the
    specimen's own signal peak from Step A).

    If no signal peak was detected (fallback), the full bio_df is used.
    If the window contains fewer than 100 particles, falls back to full bio_df.

    Multipliers (universal Tukey conventions — not biological values):
        Volume  -> Q1 (min)  to  Q3 + 3.0 × IQR   outer fence
        AR      -> max = Q3 + 1.5 × IQR            inner fence
        Sph     -> min = Q1                         lower bound only
    """
    thresholds = {}
    sig_peak   = kde_result.get('sig_peak')

    # Build signal-anchored window
    if sig_peak is not None:
        win_lo     = sig_peak / WINDOW_FACTOR
        win_hi     = sig_peak * WINDOW_FACTOR
        window_pop = bio_df[(bio_df['Volume'] >= win_lo) &
                            (bio_df['Volume'] <= win_hi)]
        if len(window_pop) < WINDOW_MIN_N:   # safety fallback
            window_pop = bio_df
            win_lo, win_hi = None, None
    else:
        window_pop = bio_df
        win_lo, win_hi = None, None

    # ── Volume ────────────────────────────────────────────────────────────────
    V_Q1  = window_pop['Volume'].quantile(0.25)
    V_Q3  = window_pop['Volume'].quantile(0.75)
    V_IQR = V_Q3 - V_Q1
    V_max = V_Q3 + VOLUME_FENCE * V_IQR

    thresholds.update({'V_Q1': V_Q1, 'V_Q3': V_Q3,
                       'V_IQR': V_IQR, 'V_max': V_max})

    # ── Aspect Ratio ──────────────────────────────────────────────────────────
    AR_Q1  = window_pop['AR'].quantile(0.25)
    AR_Q3  = window_pop['AR'].quantile(0.75)
    AR_IQR = AR_Q3 - AR_Q1
    AR_max = AR_Q3 + AR_FENCE * AR_IQR

    thresholds.update({'AR_Q1': AR_Q1, 'AR_Q3': AR_Q3,
                       'AR_IQR': AR_IQR, 'AR_max': AR_max})

    # ── Sphericity ────────────────────────────────────────────────────────────
    thresholds['Sph_min'] = window_pop['Sph'].quantile(0.25)

    # Window info for reporting
    thresholds['win_lo'] = win_lo
    thresholds['win_hi'] = win_hi
    thresholds['win_n']  = len(window_pop)

    if verbose:
        if win_lo is not None:
            print(f"  [Window] Signal-anchored: [{win_lo:.1f} – {win_hi:.1f}] µm³  "
                  f"({len(window_pop):,} particles)")
        else:
            print(f"  [Window] Full bio pop (fallback — no valid signal peak)")
        print(f"  [Filters] Volume     : Q1={V_Q1:.2f} -> Q3+3×IQR={V_max:.2f} µm³")
        print(f"  [Filters] AR         : max = {AR_max:.2f}  "
              f"(Q3={AR_Q3:.2f} + 1.5×IQR={AR_IQR:.2f})")
        print(f"  [Filters] Sphericity : min = {thresholds['Sph_min']:.4f}  (Q1)")

    return thresholds


def apply_filters(bio_df: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    """Apply all adaptive filters and return the final SQuID population."""
    mask = (
        (bio_df['Volume'] >= thresholds['V_Q1'])   &
        (bio_df['Volume'] <= thresholds['V_max'])  &
        (bio_df['AR']     <= thresholds['AR_max']) &
        (bio_df['Sph']    >= thresholds['Sph_min'])
    )
    return bio_df[mask].copy()


# ─────────────────────────────────────────────────────────────────────────────
#  RESULTS
# ─────────────────────────────────────────────────────────────────────────────

def compute_results(species, raw_df, bio_df, final_df,
                    thresholds, kde_result) -> dict:
    """Compute and print SQuID output statistics. No external reference."""
    N_raw   = len(raw_df)
    N_bio   = len(bio_df)
    N_final = len(final_df)
    med     = final_df['Volume'].median()
    mean    = final_df['Volume'].mean()
    sd      = final_df['Volume'].std()
    cv      = sd / mean * 100

    win_str = (f"{thresholds['win_lo']:.1f} – {thresholds['win_hi']:.1f} µm³"
               if thresholds.get('win_lo') is not None else "full bio pop (fallback)")

    print()
    print("=" * 62)
    print(f"  SQuID RESULTS — {species.replace('_', ' ')}")
    print("=" * 62)
    print(f"  Raw particles       : {N_raw:>10,}")
    print(f"  KDE valley          : {kde_result['valley']:>10.2f} µm³"
          + ("  [FALLBACK]" if kde_result['fallback'] else ""))
    print(f"  KDE signal peak     : "
          + (f"{kde_result['sig_peak']:>10.2f} µm³"
             if kde_result['sig_peak'] else "       N/A"))
    print(f"  Biological pop.     : {N_bio:>10,}  ({N_bio/N_raw*100:.1f}% of raw)")
    print(f"  Signal window       : {win_str}")
    print(f"  - Volume filter     : {thresholds['V_Q1']:.2f} – {thresholds['V_max']:.2f} µm³")
    print(f"  - AR filter         : max = {thresholds['AR_max']:.2f}")
    print(f"  - Sphericity filter : min = {thresholds['Sph_min']:.4f}")
    print(f"  Final SQuID pop.      : {N_final:>10,}  ({N_final/N_raw*100:.1f}% of raw)")
    print(f"  Rejection rate      : {(1-N_final/N_raw)*100:>9.1f}%")
    print(f"  {'-'*42}")
    print(f"  Median volume       : {med:>10.2f} µm³")
    print(f"  Mean ± SD           : {mean:.2f} ± {sd:.2f} µm³")
    print(f"  CV                  : {cv:>9.1f}%")
    print("=" * 62)

    return {
        'species':   species,
        'N_raw':     N_raw,
        'N_bio':     N_bio,
        'N_final':   N_final,
        'valley':    kde_result['valley'],
        'fallback':  kde_result['fallback'],
        'sig_peak':  kde_result['sig_peak'],
        'win_lo':    thresholds.get('win_lo'),
        'win_hi':    thresholds.get('win_hi'),
        'V_Q1':      thresholds['V_Q1'],
        'V_max':     thresholds['V_max'],
        'AR_max':    thresholds['AR_max'],
        'Sph_min':   thresholds['Sph_min'],
        'median':    med,
        'mean':      mean,
        'sd':        sd,
        'cv':        cv,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  FIGURE — 3-panel diagnostic
# ─────────────────────────────────────────────────────────────────────────────

def plot_squid(species, final_df, thresholds, kde_result, results):

    BLUE   = '#2196F3'
    GREEN  = '#4CAF50'
    ORANGE = '#FF9800'
    RED    = '#F44336'
    GOLD   = '#FFD700'
    CYAN   = '#00BCD4'
    BG     = '#0d1117'
    PANEL  = '#1a1f2e'

    fig = plt.figure(figsize=(17, 6))
    fig.patch.set_facecolor(BG)
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

    label_kw = dict(color='white', fontsize=10, fontweight='bold', labelpad=5)
    tick_kw  = dict(colors='#aaaaaa', labelsize=9)

    species_italic = r"$\mathit{" + species.replace('_', '\\ ') + "}$"
    fig.suptitle(
        f"{species_italic}   |   SQuID — Signal-Anchored",
        color='white', fontsize=13, fontweight='bold', y=1.01
    )

    # ── Panel 1: KDE ─────────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0], facecolor=PANEL)
    x_vol = 10 ** kde_result['x_log']
    ax1.plot(x_vol, kde_result['density'], color=BLUE, lw=2)
    ax1.fill_between(x_vol, kde_result['density'], alpha=0.12, color=BLUE)

    ax1.axvline(kde_result['valley'], color=RED, lw=2, ls='--',
                label=f"Valley = {kde_result['valley']:.1f} µm³"
                      + (" [fallback]" if kde_result['fallback'] else ""))
    if kde_result['noise_peak']:
        ax1.axvline(kde_result['noise_peak'], color=ORANGE, lw=1.5, ls=':',
                    label=f"Noise = {kde_result['noise_peak']:.1f} µm³")
    if kde_result['sig_peak']:
        ax1.axvline(kde_result['sig_peak'], color=GREEN, lw=1.5, ls=':',
                    label=f"Signal = {kde_result['sig_peak']:.1f} µm³")
    if thresholds.get('win_lo') is not None:
        ax1.axvspan(thresholds['win_lo'], thresholds['win_hi'],
                    alpha=0.10, color=CYAN,
                    label=f"Window [{thresholds['win_lo']:.0f}–{thresholds['win_hi']:.0f}]")

    ax1.set_xscale('log')
    ax1.set_xlabel('Volume (µm³)', **label_kw)
    ax1.set_ylabel('KDE Density', **label_kw)
    ax1.set_title('Step A — KDE Valley', color=GOLD, fontsize=10, pad=6)
    ax1.tick_params(axis='both', **tick_kw)
    ax1.legend(fontsize=7.5, facecolor=PANEL, labelcolor='white', edgecolor='#444')
    ax1.spines[:].set_color('#333')

    # ── Panel 2: Volume histogram ─────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1], facecolor=PANEL)
    vols = final_df['Volume']
    bins = np.logspace(np.log10(vols.min()), np.log10(vols.max()), 60)
    ax2.hist(vols, bins=bins, color=BLUE, alpha=0.7, edgecolor='none')
    ax2.axvline(results['median'], color=GREEN,  lw=2.5,
                label=f"Median = {results['median']:.1f} µm³")
    ax2.axvline(results['mean'],   color=ORANGE, lw=1.5, ls='--',
                label=f"Mean = {results['mean']:.1f} µm³")
    ax2.set_xscale('log')
    ax2.set_xlabel('Volume (µm³)', **label_kw)
    ax2.set_ylabel('Count', **label_kw)
    ax2.set_title('Step B — Final Population', color=GOLD, fontsize=10, pad=6)
    ax2.tick_params(axis='both', **tick_kw)
    ax2.legend(fontsize=8, facecolor=PANEL, labelcolor='white', edgecolor='#444')
    ax2.spines[:].set_color('#333')

    # ── Panel 3: Volume × Sphericity, coloured by AR ──────────────────────────
    ax3 = fig.add_subplot(gs[2], facecolor=PANEL)
    samp = final_df.sample(min(3000, len(final_df)), random_state=42)
    sc   = ax3.scatter(samp['Volume'], samp['Sph'],
                       c=samp['AR'], cmap='plasma', s=4, alpha=0.6,
                       vmin=1, vmax=thresholds['AR_max'])
    cb = plt.colorbar(sc, ax=ax3)
    cb.set_label('Aspect Ratio', color='white', fontsize=9)
    plt.setp(cb.ax.yaxis.get_ticklabels(), color='white')
    cb.ax.yaxis.set_tick_params(color='white')
    ax3.axhline(thresholds['Sph_min'], color=RED, lw=1, ls=':', alpha=0.7,
                label=f"Sph min = {thresholds['Sph_min']:.3f}")
    ax3.set_xscale('log')
    ax3.set_xlabel('Volume (µm³)', **label_kw)
    ax3.set_ylabel('Sphericity', **label_kw)
    ax3.set_title('Volume × Sphericity  (colour = AR)', color=GOLD, fontsize=10, pad=6)
    ax3.tick_params(axis='both', **tick_kw)
    ax3.legend(fontsize=8, facecolor=PANEL, labelcolor='white', edgecolor='#444')
    ax3.spines[:].set_color('#333')

    outpath = os.path.join(OUTPUT_DIR, f"SQuID_{species}_core.png")
    plt.savefig(outpath, dpi=200, bbox_inches='tight', facecolor=BG)
    plt.close()
    print(f"  [Figure] -> {outpath}")
    return outpath


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN RUNNER
# ─────────────────────────────────────────────────────────────────────────────

def write_metadata(species, config, results, thresholds, kde_result):
    """Write a JSON sidecar recording every parameter and result of the run."""
    def f(x):
        return float(x) if x is not None else None
    meta = {
        "script": "SQuID_Core.py",
        "version": __version__,
        "run_datetime": datetime.now().isoformat(timespec="seconds"),
        "species": species,
        "input_csv": config["csv"],
        "voxel_size_um": VOXEL_SIZE_UM,
        "counts": {
            "raw": results["N_raw"],
            "biological": results["N_bio"],
            "final": results["N_final"],
        },
        "kde": {
            "valley_um3": f(kde_result["valley"]),
            "noise_peak_um3": f(kde_result["noise_peak"]),
            "signal_peak_um3": f(kde_result["sig_peak"]),
            "fallback": bool(kde_result["fallback"]),
            "bandwidth": kde_result["bw"],
            "prominence_fraction": kde_result["prom_frac"],
        },
        "signal_window": {
            "lo_um3": f(thresholds.get("win_lo")),
            "hi_um3": f(thresholds.get("win_hi")),
            "n": thresholds.get("win_n"),
        },
        "thresholds": {
            "volume_min_um3": f(thresholds["V_Q1"]),
            "volume_max_um3": f(thresholds["V_max"]),
            "ar_max": f(thresholds["AR_max"]),
            "sphericity_min": f(thresholds["Sph_min"]),
        },
        "statistics": {
            "median_um3": f(results["median"]),
            "mean_um3": f(results["mean"]),
            "sd_um3": f(results["sd"]),
            "cv_pct": f(results["cv"]),
        },
    }
    path = os.path.join(OUTPUT_DIR, f"SQuID_{species}_run_metadata.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(f"  [Meta]   -> {path}")


def run_squid(species: str, config: dict, verbose: bool = True):
    print(f"\n{'-'*62}")
    print(f"  PROCESSING: {species.replace('_',' ')}")
    print(f"{'-'*62}")

    raw_df = load_csv(config['csv'])
    print(f"  [Load]   {len(raw_df):,} particles  |  cols: {list(raw_df.columns)}")

    # Step A — KDE valley + signal peak
    kde_result = kde_valley(raw_df, verbose=verbose)
    bio_df     = raw_df[raw_df['Volume'] > kde_result['valley']].copy()
    print(f"  [Step A] Biological pop: {len(bio_df):,}")

    # Step B — signal-anchored adaptive filters
    thresholds = adaptive_filters(bio_df, kde_result, verbose=verbose)
    final_df   = apply_filters(bio_df, thresholds)
    print(f"  [Step B] Final SQuID pop: {len(final_df):,}")

    results = compute_results(species, raw_df, bio_df, final_df,
                              thresholds, kde_result)

    plot_squid(species, final_df, thresholds, kde_result, results)

    csv_out = os.path.join(OUTPUT_DIR, f"SQuID_{species}_filtered.csv")
    final_df.to_csv(csv_out, index=False)
    print(f"  [CSV]    -> {csv_out}")

    write_metadata(species, config, results, thresholds, kde_result)

    return results, final_df


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if not os.path.exists(CSV_INPUT):
        print(f"\n  [WARN]  File not found: {CSV_INPUT}")
        print(f"       Check the CSV_INPUT path at the top of this file.")
    else:
        run_squid(SPECIES_NAME, {'csv': CSV_INPUT})
