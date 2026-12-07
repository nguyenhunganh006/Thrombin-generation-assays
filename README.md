# Thrombin-generation-assays
# ==============================================================================
# COMPLETE CAT / TGA ANALYZER FOR GOOGLE COLAB
# ==============================================================================
!pip install openpyxl scipy pandas numpy matplotlib ipywidgets -q

import os, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import display, clear_output
from scipy.signal import savgol_filter
from scipy.integrate import trapezoid, cumulative_trapezoid
from google.colab import files

# ==============================================================================
# ASSAY CONSTANTS
# ==============================================================================
CAL_THROMBIN_NM = 100.0            # Calibrator thrombin concentration (nM)
THROMBIN_SCALE = 10.0              # 10X thrombin curve scaling
TIME_STEP_SEC = 30.0               # 30-second recording interval
SMOOTH_WINDOW = 7                  # Odd integer for Savitzky-Golay filter
PLATE_ROWS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
ALL_96 = {f"{r}{c}" for r in PLATE_ROWS for c in range(1, 13)}

# ==============================================================================
# 1. UNIVERSAL 96-WELL LOADER (.TXT, .CSV, .XLSX — 30-SECOND INTERVALS)
# ==============================================================================
def load_tga_data(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    if ext in ['.xlsx', '.xls']:
        xl = pd.ExcelFile(file_path)
        sheet = 'TGAT' if 'TGAT' in xl.sheet_names else xl.sheet_names[0]
        grid = pd.read_excel(file_path, sheet_name=sheet, header=None)
    else:
        with open(file_path, 'r', encoding='latin1') as f:
            lines = [l.rstrip('\r\n') for l in f]
        sep = '\t' if any('\t' in l for l in lines[:20]) else (';' if any(';' in l for l in lines[:20]) else ',')
        max_c = max(len(l.split(sep)) for l in lines)
        grid = pd.DataFrame([l.split(sep) + [''] * (max_c - len(l.split(sep))) for l in lines])

    # Case A: Flat time-series table with well headers (A1..H12)
    for r in range(min(25, len(grid))):
        vals = [str(v).strip().strip('"').upper() for v in grid.iloc[r].tolist()]
        if len([v for v in vals if v in ALL_96]) >= 2:
            df = grid.iloc[r + 1:].copy()
            df.columns = vals
            w_cols = [f"{rw}{cl}" for rw in PLATE_ROWS for cl in range(1, 13) if f"{rw}{cl}" in df.columns]
            df_rfu = df[w_cols].apply(pd.to_numeric, errors='coerce').dropna(how='all').reset_index(drop=True)
            df_rfu = df_rfu.loc[:, df_rfu.max() > 1.0]
            t_col = [c for c in df.columns if any(k in c for k in ['TIME', 'MIN', 'SEC'])]
            if t_col:
                t_raw = pd.to_numeric(df[t_col[0]], errors='coerce').dropna().values[:len(df_rfu)]
                time_min = (t_raw / 60.0) if np.nanmax(t_raw) > 300 else t_raw
            else:
                time_min = np.arange(len(df_rfu)) * (TIME_STEP_SEC / 60.0)
            df_ext = df_rfu.copy()
            df_ext.insert(0, 'Time_min', np.round(time_min, 2))
            df_ext.insert(0, 'Time_sec', np.round(time_min * 60.0, 1))
            df_ext.insert(0, 'Cycle', np.arange(1, len(df_rfu) + 1))
            return df_ext, df_rfu, time_min

    # Case B: Stacked 8x12 plate blocks (Fluoroskan / TGAT format)
    records, cycle = [], 0
    for r in range(len(grid)):
        vals = [str(v).strip().strip('"') for v in grid.iloc[r].tolist()]
        m = re.search(r'Measurement count:\s*(\d+)', ' '.join(vals), re.I)
        if m:
            cycle = int(m.group(1))
            continue
        rl = vals[0].upper()
        if rl in PLATE_ROWS:
            if rl == 'A' and (cycle == 0 or any(x['Cycle'] == cycle and x['Well'].startswith('A') for x in records[-12:])):
                cycle += 1
            for c in range(1, 13):
                if c < len(vals) and vals[c] != '':
                    try:
                        records.append({'Cycle': max(1, cycle), 'Well': f"{rl}{c}", 'RFU': float(vals[c])})
                    except ValueError:
                        pass

    df_rfu = pd.DataFrame(records).pivot(index='Cycle', columns='Well', values='RFU').sort_index()
    ordered = [f"{r}{c}" for r in PLATE_ROWS for c in range(1, 13) if f"{r}{c}" in df_rfu.columns]
    df_rfu = df_rfu[ordered].loc[:, df_rfu[ordered].max() > 1.0]

    time_sec = np.arange(len(df_rfu)) * TIME_STEP_SEC
    time_min = time_sec / 60.0

    df_ext = df_rfu.copy()
    df_ext.insert(0, 'Time_min', np.round(time_min, 2))
    df_ext.insert(0, 'Time_sec', time_sec)
    df_ext.reset_index(inplace=True)
    return df_ext, df_rfu, time_min

# ==============================================================================
# 2. FULL TGA CALCULATION, INTERACTIVE QUERY VIEW & EXCEL EXPORT
# ==============================================================================
def run_all_tga_calculations(df_ext, df_rfu, time_min, filename, bal, cal, active, names, results_area):
    with results_area:
        clear_output(wait=True)
        if not active:
            print("Please assign at least one well as 'Sample' or 'Control' before calculating.")
            return

        base = os.path.splitext(filename)[0]

        # Step 1 Export: 30-second labeled raw RFU table
        df_ext_lbl = df_ext.rename(columns={w: f"{w} ({names[w]})" for w in df_rfu.columns})
        raw_xl = f"Step1_30s_Extracted_{base}.xlsx"
        df_ext_lbl.to_excel(raw_xl, index=False)

        # Calibration Factor (CF) with 10X Scaling
        bal_curve = df_rfu[bal].mean(axis=1).values
        cal_corr = np.maximum(0.0, df_rfu[cal].mean(axis=1).values - bal_curve)

        n_init = max(5, int(len(time_min) * 0.15))
        cal_slope = np.polyfit(time_min[:n_init], cal_corr[:n_init], 1)[0]
        base_cf = (CAL_THROMBIN_NM / cal_slope) if cal_slope > 0.5 else (CAL_THROMBIN_NM / max(np.mean(cal_corr), 1e-6))
        cf = base_cf * THROMBIN_SCALE

        win = max(3, min(SMOOTH_WINDOW, len(time_min) if len(time_min) % 2 == 1 else len(time_min) - 1))
        tail_n = max(4, int(len(time_min) * 0.10))

        results = []
        df_sb = pd.DataFrame({'Time_sec': df_ext['Time_sec'], 'Time_min': np.round(time_min, 2)})
        df_dfdt = df_sb.copy()
        df_curves = df_sb.copy()

        for w in active:
            lbl = f"{w} ({names[w]})"
            sb = np.maximum(0.0, df_rfu[w].values - bal_curve)
            df_sb[lbl] = np.round(sb, 2)

            df_dt = np.gradient(savgol_filter(sb, window_length=win, polyorder=2), time_min)
            df_dfdt[lbl] = np.round(df_dt, 3)

            T_tot = np.maximum(0.0, df_dt * cf)
            T_tot = np.maximum(0.0, T_tot - T_tot[0])

            # Iterative alpha-2-macroglobulin tail subtraction
            T_free = T_tot.copy()
            for _ in range(15):
                tail = np.mean(T_free[-tail_n:])
                if abs(tail) < 0.05:
                    break
                auc = cumulative_trapezoid(np.maximum(0.0, T_free), time_min, initial=0.0)
                if auc[-1] <= 0:
                    break
                T_free = T_tot - (tail / auc[-1]) * auc
            T_free = np.maximum(0.0, T_free)
            df_curves[lbl] = np.round(T_free, 2)

            # Extract All TGA Parameters (1/6 Peak threshold -> zero NaNs)
            p_idx = int(np.argmax(T_free))
            peak_nM, tt_peak = float(T_free[p_idx]), float(time_min[p_idx])
            thresh = peak_nM / 6.0
            lag, tail_t = np.nan, np.nan

            if peak_nM > 0.5:
                above = np.where(T_free[:p_idx + 1] >= thresh)[0]
                if len(above) > 0 and above[0] > 0:
                    i1, i0 = above[0], above[0] - 1
                    dy = T_free[i1] - T_free[i0]
                    lag = time_min[i0] + (thresh - T_free[i0]) * (time_min[i1] - time_min[i0]) / dy if dy else time_min[i1]
                elif len(above) > 0:
                    lag = float(time_min[0])

                below = np.where(T_free[p_idx:] <= thresh)[0]
                if len(below) > 0 and below[0] > 0:
                    j1 = p_idx + below[0]
                    j0 = j1 - 1
                    dy = T_free[j1] - T_free[j0]
                    tail_t = time_min[j0] + (thresh - T_free[j0]) * (time_min[j1] - time_min[j0]) / dy if dy else time_min[j1]
                else:
                    tail_t = float(time_min[-1])

            vi = (peak_nM / (tt_peak - lag)) if (pd.notna(lag) and tt_peak > lag) else np.nan
            etp = float(trapezoid(T_free, time_min))

            results.append({
                'Well': w,
                'Sample_Name': names[w],
                'Max_dF_dt_RFU_min': round(float(np.max(df_dt)), 2),
                'Lag_Time_min': round(lag, 2) if pd.notna(lag) else np.nan,
                'Peak_Thrombin_nM': round(peak_nM, 2),
                'ttPeak_min': round(tt_peak, 2),
                'Start_Tail_min': round(tail_t, 2) if pd.notna(tail_t) else np.nan,
                'Velocity_Index_nM_min': round(vi, 2) if pd.notna(vi) else np.nan,
                'ETP_nM_min': round(etp, 1)
            })

        df_results = pd.DataFrame(results)

        # Interactive Parameter Filter Bar (Non-blocking dropdown / quick-type)
        param_options = {
            "All TGA Parameters": df_results.columns.tolist(),
            "Lag Time (min)": ['Well', 'Sample_Name', 'Lag_Time_min'],
            "Peak Thrombin (nM)": ['Well', 'Sample_Name', 'Peak_Thrombin_nM'],
            "ttPeak (min)": ['Well', 'Sample_Name', 'ttPeak_min'],
            "Start Tail (min)": ['Well', 'Sample_Name', 'Start_Tail_min'],
            "Velocity Index (nM/min)": ['Well', 'Sample_Name', 'Velocity_Index_nM_min'],
            "ETP / AUC (nM*min)": ['Well', 'Sample_Name', 'ETP_nM_min'],
            "Max dF/dt (RFU/min)": ['Well', 'Sample_Name', 'Max_dF_dt_RFU_min']
        }
        view_dd = widgets.Dropdown(
            options=list(param_options.keys()),
            value="All TGA Parameters",
            description="Show Parameter:",
            layout=widgets.Layout(width="340px", height="34px"),
            style={"description_width": "115px"}
        )
        table_out = widgets.Output()

        def update_table_view(change=None):
            sel = view_dd.value
            with table_out:
                clear_output(wait=True)
                display(df_results[param_options[sel]])

        view_dd.observe(update_table_view, names='value')

        print(f"================ TGA RESULTS ({THROMBIN_SCALE:.0f}X SCALED) — {filename} ================")
        display(view_dd)
        display(table_out)
        update_table_view()

        # Plot dF/dt and Thrombin Generation Curves with On-Curve Labels
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.5))
        cmap = plt.get_cmap('tab20')
        for i, w in enumerate(active):
            c = cmap(i % 20)
            lbl = f"{w} ({names[w]})"
            y1, y2 = df_dfdt[lbl].values, df_curves[lbl].values
            ax1.plot(time_min, y1, lw=1.8, color=c, label=lbl)
            ax2.plot(time_min, y2, lw=2.0, color=c, label=lbl)

            p1, p2 = int(np.argmax(y1)), int(np.argmax(y2))
            if y1[p1] > 0.5:
                ax1.annotate(lbl, (time_min[p1], y1[p1]), xytext=(0, 4), textcoords='offset points', fontsize=7.5, fontweight='bold', color=c, ha='center')
            if y2[p2] > 5.0:
                ax2.annotate(lbl, (time_min[p2], y2[p2]), xytext=(0, 4), textcoords='offset points', fontsize=7.5, fontweight='bold', color=c, ha='center')

        ax1.set(title=f"First Derivative (dF/dt) — {filename}", xlabel="Time (min)", ylabel="dF/dt (RFU/min)")
        ax2.set(title=f"Thrombin Generation Curves (10X) — {filename}", xlabel="Time (min)", ylabel="Thrombin (nM)")
        ax2.set_ylim(0, max(df_curves.drop(columns=['Time_sec', 'Time_min']).max().max() * 1.15, 20.0))
        for ax in (ax1, ax2):
            ax.grid(True, ls='--', alpha=0.5)
        ax2.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8.5, title="Wells & Sample Names")
        plt.tight_layout()
        plt.show()

        # Export Multi-Sheet Excel Report
        out_xl = f"Step2_TGA_Results_{base}.xlsx"
        plate_df = pd.DataFrame([{'Well': w, 'Sample_Name': names[w], 'Included': w in active} for w in df_rfu.columns])
        with pd.ExcelWriter(out_xl, engine='openpyxl') as writer:
            df_results.to_excel(writer, sheet_name='TGA_Parameters', index=False)
            plate_df.to_excel(writer, sheet_name='Plate_Map', index=False)
            df_curves.to_excel(writer, sheet_name='Thrombograms_10X_nM', index=False)
            df_dfdt.to_excel(writer, sheet_name='First_Derivative_dF_dt', index=False)
            df_sb.to_excel(writer, sheet_name='Blank_Subtracted_S_minus_B', index=False)
            df_ext_lbl.to_excel(writer, sheet_name='Extracted_30s_Raw_RFU', index=False)

        files.download(raw_xl)
        files.download(out_xl)
        print(f"[Exported] Downloaded {raw_xl} and {out_xl}.")

# ==============================================================================
# 3. EXPANDED WELL SETUP UI WITH ACTIVE "▶ CALCULATE TGA" & UPLOAD BUTTONS
# ==============================================================================
def build_tga_dashboard(df_ext, df_rfu, time_min, filename, main_container):
    wells = df_rfu.columns.tolist()
    means = df_rfu.mean()
    baseline = df_rfu.iloc[:3].mean()
    max_rfu = df_rfu.max()
    net_rise = max_rfu - baseline

    static = [w for w in wells if net_rise[w] < 8.0]
    auto_bal = [means[static or wells].idxmin()]
    cal_pool = [w for w in static if w not in auto_bal] or [w for w in wells if w not in auto_bal]
    auto_cal = [w for w in cal_pool if means[w] >= 0.85 * means[means[cal_pool].idxmax()]]

    # Quick bulk-fill bar for Sample rows
    quick_txt = widgets.Text(
        placeholder="Optional: comma-separated sample names (e.g., 4FFP, FFP, Cryo, Octaplasma)",
        description="Quick Names:",
        layout=widgets.Layout(width="540px", height="34px"),
        style={"description_width": "95px"}
    )
    quick_btn = widgets.Button(description="Fill Sample Names", button_style="info", layout=widgets.Layout(width="155px", height="34px"))

    row_layout = widgets.Layout(height="38px", min_height="38px", margin="3px 0", align_items="center")
    controls = {}
    rows_ui = [
        widgets.HBox([
            widgets.HTML("<b style='font-size:14px;'>Well</b>", layout=widgets.Layout(width="70px")),
            widgets.HTML("<b style='font-size:14px;'>RFU (Init → Max)</b>", layout=widgets.Layout(width="150px")),
            widgets.HTML("<b style='font-size:14px;'>Role</b>", layout=widgets.Layout(width="165px")),
            widgets.HTML("<b style='font-size:14px;'>Sample Name</b>", layout=widgets.Layout(width="340px"))
        ], layout=widgets.Layout(height="32px", min_height="32px", margin="0 0 6px 0"))
    ]

    s_i, c_i = 1, 1
    for w in wells:
        if w in auto_bal: r0, n0 = "Balance", "Balance"
        elif w in auto_cal: r0, n0 = "Calibrator", "Calibrator"
        elif net_rise[w] >= 8.0: r0, n0, s_i = "Sample", f"Sample {s_i}", s_i + 1
        else: r0, n0, c_i = "Control", f"Control {c_i}", c_i + 1

        dd = widgets.Dropdown(
            options=["Sample", "Control", "Calibrator", "Balance", "Ignore"],
            value=r0,
            layout=widgets.Layout(width="155px", height="34px", margin="0 10px 0 0")
        )
        txt = widgets.Text(
            value=n0,
            layout=widgets.Layout(width="340px", height="34px")
        )
        dd.observe(
            lambda ch, t=txt: setattr(t, 'value', ch['new']) if ch['new'] in ["Balance", "Calibrator", "Ignore"] else None,
            names='value'
        )
        controls[w] = (dd, txt)
        rows_ui.append(
            widgets.HBox([
                widgets.HTML(f"<b style='font-size:14px;'>{w}</b>", layout=widgets.Layout(width="70px")),
                widgets.HTML(f"<span style='font-size:13px;color:#444;'>{baseline[w]:.1f} → {max_rfu[w]:.1f}</span>", layout=widgets.Layout(width="150px")),
                dd,
                txt
            ], layout=row_layout)
        )

    def on_quick_fill(_):
        entered = [x.strip() for x in quick_txt.value.split(',') if x.strip()]
        s_wells = [w for w in wells if controls[w][0].value == "Sample"]
        for idx, w in enumerate(s_wells):
            if idx < len(entered):
                controls[w][1].value = entered[idx]

    quick_btn.on_click(on_quick_fill)

    calc_btn = widgets.Button(
        description="▶ Calculate TGA",
        button_style="success",
        icon="play",
        layout=widgets.Layout(width="220px", height="42px", margin="12px 12px 0 0")
    )
    next_btn = widgets.Button(
        description="📂 Upload Another File",
        button_style="info",
        layout=widgets.Layout(width="220px", height="42px", margin="12px 0 0 0")
    )
    results_area = widgets.Output()

    def on_calculate_clicked(_):
        bal, cal, active, names = [], [], [], {}
        for w in wells:
            role = controls[w][0].value
            names[w] = controls[w][1].value.strip() or role
            if role == "Balance":
                bal.append(w)
            elif role == "Calibrator":
                cal.append(w)
            elif role in ["Sample", "Control"]:
                active.append(w)

        run_all_tga_calculations(
            df_ext, df_rfu, time_min, filename,
            bal or auto_bal, cal or auto_cal, active, names, results_area
        )

    def on_next_clicked(_):
        with main_container:
            clear_output(wait=True)
            start_upload_session()

    calc_btn.on_click(on_calculate_clicked)
    next_btn.on_click(on_next_clicked)

    with main_container:
        clear_output(wait=True)
        display(widgets.VBox([
            widgets.HTML(f"<h3 style='margin:0 0 8px 0;'>Plate Setup & Sample Naming — <code>{filename}</code> ({len(wells)} Wells)</h3>"),
            widgets.HBox([quick_txt, quick_btn], layout=widgets.Layout(margin="0 0 8px 0")),
            widgets.VBox(
                rows_ui,
                layout=widgets.Layout(
                    max_height="620px",
                    width="770px",
                    overflow_y="auto",
                    border="1px solid #CCC",
                    padding="12px",
                    border_radius="6px"
                )
            ),
            widgets.HBox([calc_btn, next_btn]),
            widgets.HTML("<hr>"),
            results_area
        ], layout=widgets.Layout(border="2px solid #2b7bba", padding="16px", border_radius="8px")))

# ==============================================================================
# 4. UPLOAD DATA ENTRYPOINT
# ==============================================================================
main_ui = widgets.Output()
display(main_ui)

def start_upload_session():
    with main_ui:
        print("Click 'Choose Files' below to upload your TGA raw data (.csv, .txt, or .xlsx):")
        uploaded = files.upload()
        if not uploaded:
            print("Upload canceled.")
            return
        fname = list(uploaded.keys())[0]
        fpath = os.path.join('/content', fname)
        df_ext, df_rfu, time_min = load_tga_data(fpath)
        build_tga_dashboard(df_ext, df_rfu, time_min, fname, main_ui)

start_upload_session()
