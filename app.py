import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


# ============================================================
#  PLOT STYLE  (Times New Roman, like the reference graphs)
# ============================================================

matplotlib.rcParams["font.family"] = "serif"
matplotlib.rcParams["font.serif"] = [
    "Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"
]
matplotlib.rcParams["mathtext.fontset"] = "dejavusans"

# Font sizes (increase these if the boss wants them bigger still)
TICK_FONT = 15     # axis numbers: 0 10 20 ... / 0 50 100 ...
LABEL_FONT = 16    # axis titles
ANNOT_FONT = 13    # Pu, 0.4Pu, 0.8Pu readings on the graph

DEFAULT_X_MAX = 60   # x-axis always shows at least 0-60 mm (as required)

DEFAULT_Y_MAX = 200  # y-axis shows 0-200 kN (grows only if peak load is too high)

DEFAULT_X_LABEL = "Out-of-Plane Displacement (in mm)"
DEFAULT_Y_LABEL = "Out-of-Plane Load (in kN)"


# ============================================================
#  CORE CALCULATION  (no GUI code here)
# ============================================================

def analyze_curve(displacement, load):
    """
    Returns a dictionary with Pu, 0.4Pu, 0.8Pu points and the area
    under the curve from origin up to the 0.8Pu point (post-peak).

    Data are used in the ORIGINAL ROW ORDER. Displacement is allowed to
    decrease (unloading / reversal): the area is the work integral of
    load d(displacement), so backward steps subtract from the area.
    """

    peak_index = int(np.argmax(load))
    peak_load = float(load[peak_index])
    peak_disp = float(displacement[peak_index])

    if peak_load <= 0:
        raise ValueError("The maximum load must be greater than zero.")

    # ---------- 0.4 Pu (ascending branch, interpolated) ----------

    load_40 = 0.40 * peak_load
    idx40 = None

    for i in range(0, peak_index + 1):
        if load[i] >= load_40:
            idx40 = i
            break

    if idx40 is None or idx40 == 0:
        disp_40 = float(displacement[0])
    else:
        x1, x2 = displacement[idx40 - 1], displacement[idx40]
        y1, y2 = load[idx40 - 1], load[idx40]
        disp_40 = float(x1 + (load_40 - y1) * (x2 - x1) / (y2 - y1)) \
            if y2 != y1 else float(x2)

    # ---------- 0.8 Pu (descending branch, interpolated) ----------

    load_80 = 0.80 * peak_load
    crossing = None

    for i in range(peak_index + 1, len(load)):
        if load[i] <= load_80:
            crossing = i
            break

    if crossing is None:
        raise ValueError(
            "The load does not fall to 80% of peak load after the peak.\n"
            "Please check the Excel data."
        )

    x1, x2 = displacement[crossing - 1], displacement[crossing]
    y1, y2 = load[crossing - 1], load[crossing]

    disp_80 = float(x2) if y2 == y1 else float(
        x1 + (load_80 - y1) * (x2 - x1) / (y2 - y1)
    )

    # ---------- area: origin -> 0.8 Pu point ----------

    area_x = np.append(displacement[:crossing], disp_80)
    area_y = np.append(load[:crossing], load_80)

    if hasattr(np, "trapezoid"):
        area = float(np.trapezoid(area_y, x=area_x))
    else:
        area = float(np.trapz(area_y, x=area_x))

    # ---------- remaining tail (for grey shading) ----------

    tail_x = np.concatenate(([disp_80], displacement[crossing:]))
    tail_y = np.concatenate(([load_80], load[crossing:]))

    return {
        "x": displacement, "y": load,
        "peak_x": peak_disp, "peak_y": peak_load,
        "p40_x": disp_40, "p40_y": load_40,
        "p80_x": disp_80, "p80_y": load_80,
        "area_x": area_x, "area_y": area_y,
        "tail_x": tail_x, "tail_y": tail_y,
        "area": area,
    }


def nice_limit(value, step):
    return float(np.ceil(value / step) * step)


def draw_plot(ax, r, xlabel, ylabel, xmax=None, ymax=None):
    """Draws the reference-style graph on the given axes."""

    ax.clear()

    # ---- colours / line styles copied from the reference image ----
    # Shading must LOOK like #95c1ee on a white background.
    # It is drawn semi-transparent (so the curve and the 0.4Pu label show
    # through), so the underlying colour is solved from the target colour.
    BLUE_TARGET = "#95c1ee"
    BLUE_ALPHA = 0.6
    target = np.array(matplotlib.colors.to_rgb(BLUE_TARGET))
    blue_fill = tuple(np.clip((target - (1 - BLUE_ALPHA)) / BLUE_ALPHA, 0, 1))
    grey_fill = "#dcdcdc"

    # Grey tail (underneath the curve)
    ax.fill(
        np.concatenate(([r["tail_x"][0]], r["tail_x"], [r["tail_x"][-1]])),
        np.concatenate(([0], r["tail_y"], [0])),
        color=grey_fill, linewidth=0, zorder=1
    )

    # Thick black curve
    ax.plot(r["x"], r["y"], color="black", linewidth=2.3, zorder=2)

    # Blue area drawn OVER the curve with transparency (this is what gives
    # the dark-blue edge on the curve inside the blue region, as in the
    # reference). Polygon, so displacement may go backwards.
    ax.fill(
        np.concatenate(([r["area_x"][0]], r["area_x"], [r["area_x"][-1]])),
        np.concatenate(([0], r["area_y"], [0])),
        color=blue_fill, alpha=BLUE_ALPHA, linewidth=0, zorder=3
    )

    # Thin dotted vertical drop lines
    ax.vlines(r["peak_x"], 0, r["peak_y"], colors="red",
              linestyles=":", linewidth=1.0, zorder=4)
    ax.vlines(r["p40_x"], 0, r["p40_y"], colors="green",
              linestyles=":", linewidth=1.0, zorder=4)
    ax.vlines(r["p80_x"], 0, r["p80_y"], colors="blue",
              linestyles=":", linewidth=1.0, zorder=4)

    # Marker dots
    ax.plot(r["peak_x"], r["peak_y"], "o", color="red",
            markersize=7, zorder=5)
    ax.plot(r["p40_x"], r["p40_y"], "o", color="green",
            markersize=7, zorder=5)
    ax.plot(r["p80_x"], r["p80_y"], "o", color="blue",
            markersize=7, zorder=5)

    # Short, thin, open-head arrows (like the reference)
    def arrow(relpos):
        return dict(arrowstyle="->", color="black", linewidth=0.8,
                    shrinkA=0, shrinkB=4, relpos=relpos, mutation_scale=9)

    # Pu : label below-right of the red dot
    ax.annotate(
        f"$P_u$: {r['peak_y']:.2f} kN at {r['peak_x']:.2f} mm",
        xy=(r["peak_x"], r["peak_y"]),
        xytext=(17, -13), textcoords="offset points",
        fontsize=ANNOT_FONT, ha="left", va="center", color="black",
        arrowprops=arrow((0.0, 0.8)), zorder=6
    )

    # 0.8Pu : label below-right of the blue dot
    ax.annotate(
        f"$0.8P_u$: {r['p80_y']:.2f} kN at {r['p80_x']:.2f} mm",
        xy=(r["p80_x"], r["p80_y"]),
        xytext=(16, -13), textcoords="offset points",
        fontsize=ANNOT_FONT, ha="left", va="center", color="black",
        arrowprops=arrow((0.0, 0.8)), zorder=6
    )

    # 0.4Pu : label above-right of the green dot,
    # drawn BEHIND the blue shading so the part inside the blue region
    # gets a blue tint and the part outside stays black (as in the reference)
    ax.annotate(
        f"$0.4P_u$: {r['p40_y']:.2f} kN at {r['p40_x']:.2f} mm",
        xy=(r["p40_x"], r["p40_y"]),
        xytext=(16, 12), textcoords="offset points",
        fontsize=ANNOT_FONT, ha="left", va="center", color="black",
        arrowprops=arrow((0.0, 0.2)), zorder=2.5
    )

    # Axes
    ax.set_xlabel(xlabel, fontsize=LABEL_FONT)
    ax.set_ylabel(ylabel, fontsize=LABEL_FONT)

    x_top = xmax if xmax else max(DEFAULT_X_MAX, nice_limit(np.max(r["x"]) * 1.02, 10))
    if ymax:
        y_top = ymax
    elif r["peak_y"] * 1.12 <= DEFAULT_Y_MAX:
        y_top = DEFAULT_Y_MAX
    else:
        y_top = nice_limit(r["peak_y"] * 1.2, 25)

    ax.set_xlim(0, x_top)
    ax.set_ylim(0, y_top)

    ax.tick_params(direction="out", labelsize=TICK_FONT, length=5)


# ============================================================
#  GUI
# ============================================================

root = tk.Tk()
root.title("Load-Displacement Analyzer")
root.state("zoomed")

file_path = None
df = None
result = None


sheet_var = tk.StringVar()
displacement_var = tk.StringVar()
load_var = tk.StringVar()
file_var = tk.StringVar(value="No file selected")

xlabel_var = tk.StringVar(value=DEFAULT_X_LABEL)
ylabel_var = tk.StringVar(value=DEFAULT_Y_LABEL)
xmax_var = tk.StringVar(value="")
ymax_var = tk.StringVar(value="")


# ---------------- FILE FUNCTIONS ----------------

def upload_file():

    global file_path

    path = filedialog.askopenfilename(
        title="Select Excel File",
        filetypes=[("Excel Files", "*.xlsx *.xls")]
    )

    if not path:
        return

    try:
        file_path = path
        excel = pd.ExcelFile(file_path)

        sheet_dropdown["values"] = excel.sheet_names
        sheet_var.set(excel.sheet_names[0])
        file_var.set(path.split("/")[-1].split("\\")[-1])

        load_sheet()

    except Exception as e:
        messagebox.showerror("File Error", str(e))


def load_sheet():

    global df

    if not file_path:
        return

    try:
        df = pd.read_excel(file_path, sheet_name=sheet_var.get())

        columns = df.columns.tolist()

        displacement_dropdown["values"] = columns
        load_dropdown["values"] = columns

        if len(columns) >= 2:
            displacement_var.set(columns[0])
            load_var.set(columns[1])
        elif len(columns) == 1:
            displacement_var.set(columns[0])
            load_var.set("")

        show_preview()

    except Exception as e:
        messagebox.showerror("Sheet Error", str(e))


def show_preview():

    for item in tree.get_children():
        tree.delete(item)

    tree["columns"] = list(df.columns)

    for col in df.columns:
        tree.heading(col, text=col)
        tree.column(col, width=130, anchor="center")

    for _, row in df.head(10).iterrows():
        values = ["" if pd.isna(v) else str(v) for v in row]
        tree.insert("", "end", values=values)


# ---------------- HELPERS ----------------

def read_limit(text):
    text = text.strip()
    if not text:
        return None
    try:
        value = float(text)
        return value if value > 0 else None
    except ValueError:
        return None


def redraw():
    """Redraw the on-screen graph (also used when labels/limits change)."""
    if result is None:
        return

    draw_plot(
        ax, result,
        xlabel_var.get(), ylabel_var.get(),
        read_limit(xmax_var.get()), read_limit(ymax_var.get())
    )
    fig.tight_layout()
    canvas.draw()


# ---------------- CALCULATION ----------------

def calculate_area():

    global result

    if df is None:
        messagebox.showwarning("Warning", "Please upload an Excel file.")
        return

    displacement_col = displacement_var.get()
    load_col = load_var.get()

    if not displacement_col or not load_col:
        messagebox.showwarning("Warning", "Please select both columns.")
        return

    if displacement_col == load_col:
        messagebox.showwarning("Warning", "Select two different columns.")
        return

    try:

        data = df[[displacement_col, load_col]].copy()

        # Remember the real Excel row number (header = row 1)
        data["_excel_row"] = data.index + 2

        data[displacement_col] = pd.to_numeric(
            data[displacement_col], errors="coerce")
        data[load_col] = pd.to_numeric(
            data[load_col], errors="coerce")

        data = data.dropna().reset_index(drop=True)

        if len(data) < 2:
            messagebox.showerror(
                "Error", "At least two valid data points are required.")
            return

        displacement = data[displacement_col].to_numpy(dtype=float)
        load = data[load_col].to_numpy(dtype=float)
        r = analyze_curve(displacement, load)
        result = r

        # ---------------- RESULTS ----------------

        peak_label.config(text=f"{r['peak_y']:,.2f} kN")
        peak_displacement_label.config(text=f"{r['peak_x']:,.2f} mm")

        p40_label.config(text=f"{r['p40_y']:,.2f} kN")
        p40_displacement_label.config(text=f"{r['p40_x']:,.2f} mm")

        endpoint_label.config(text=f"{r['p80_y']:,.2f} kN")
        endpoint_displacement_label.config(text=f"{r['p80_x']:,.2f} mm")

        area_label.config(text=f"{r['area']:,.4f} kN·mm")

        redraw()

    except Exception as e:
        messagebox.showerror("Calculation Error", str(e))


# ---------------- EXPORT GRAPH ----------------

def export_graph():

    if result is None:
        messagebox.showwarning("Warning", "Please calculate the area first.")
        return

    path = filedialog.asksaveasfilename(
        title="Export Graph",
        defaultextension=".png",
        filetypes=[("PNG Image", "*.png")],
        initialfile="load_displacement_graph.png"
    )

    if not path:
        return

    try:
        # Separate figure with report-style proportions (not the
        # small on-screen size), so the exported image looks right.

        export_fig = Figure(figsize=(8, 6))
        export_ax = export_fig.add_subplot(111)

        draw_plot(
            export_ax, result,
            xlabel_var.get(), ylabel_var.get(),
            read_limit(xmax_var.get()), read_limit(ymax_var.get())
        )

        export_fig.tight_layout()
        export_fig.savefig(
            path, dpi=300, bbox_inches="tight", facecolor="white")

        messagebox.showinfo("Success", "Graph exported successfully!")

    except Exception as e:
        messagebox.showerror("Export Error", str(e))


# ---------------- EXPORT EXCEL ----------------

def export_excel():

    if result is None:
        messagebox.showwarning("Warning", "Please calculate the area first.")
        return

    path = filedialog.asksaveasfilename(
        title="Export Results",
        defaultextension=".xlsx",
        filetypes=[("Excel Files", "*.xlsx")],
        initialfile="load_displacement_results.xlsx"
    )

    if not path:
        return

    try:
        r = result

        results = pd.DataFrame({
            "Parameter": [
                "Peak Load Pu (kN)",
                "Displacement at Pu (mm)",
                "0.4Pu Load (kN)",
                "Displacement at 0.4Pu (mm)",
                "0.8Pu Load (kN)",
                "Displacement at 0.8Pu (mm)",
                "Area up to 0.8Pu (kN·mm)",
            ],
            "Value": [
                r["peak_y"], r["peak_x"],
                r["p40_y"], r["p40_x"],
                r["p80_y"], r["p80_x"],
                r["area"],
            ]
        })

        original_data = pd.DataFrame({
            "Displacement": r["x"], "Load": r["y"]})

        area_data = pd.DataFrame({
            "Displacement": r["area_x"], "Load": r["area_y"]})

        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            original_data.to_excel(
                writer, index=False, sheet_name="Original Data")
            area_data.to_excel(
                writer, index=False, sheet_name="Area Data")
            results.to_excel(
                writer, index=False, sheet_name="Results")

        messagebox.showinfo("Success", "Results exported successfully!")

    except Exception as e:
        messagebox.showerror("Export Error", str(e))


# ---------------- GUI DESIGN ----------------

title = tk.Label(
    root,
    text="Load-Displacement Graph & Area Calculator",
    font=("Segoe UI", 20, "bold")
)
title.pack(pady=12)


# File selection

file_frame = ttk.LabelFrame(root, text="Excel File")
file_frame.pack(fill="x", padx=20, pady=6)

ttk.Entry(
    file_frame, textvariable=file_var, state="readonly"
).pack(side="left", fill="x", expand=True, padx=10, pady=8)

ttk.Button(
    file_frame, text="Browse Excel File", command=upload_file
).pack(side="right", padx=10, pady=8)


# Data selection

selection_frame = ttk.LabelFrame(root, text="Data Selection")
selection_frame.pack(fill="x", padx=20, pady=6)

ttk.Label(selection_frame, text="Worksheet:").grid(
    row=0, column=0, padx=10, pady=8)

sheet_dropdown = ttk.Combobox(
    selection_frame, textvariable=sheet_var, state="readonly", width=22)
sheet_dropdown.grid(row=0, column=1, padx=10)
sheet_dropdown.bind("<<ComboboxSelected>>", lambda e: load_sheet())

ttk.Label(selection_frame, text="Displacement Column:").grid(
    row=0, column=2, padx=10)

displacement_dropdown = ttk.Combobox(
    selection_frame, textvariable=displacement_var,
    state="readonly", width=22)
displacement_dropdown.grid(row=0, column=3, padx=10)

ttk.Label(selection_frame, text="Load Column:").grid(
    row=0, column=4, padx=10)

load_dropdown = ttk.Combobox(
    selection_frame, textvariable=load_var, state="readonly", width=22)
load_dropdown.grid(row=0, column=5, padx=10)


# Graph settings

settings_frame = ttk.LabelFrame(root, text="Graph Settings")
settings_frame.pack(fill="x", padx=20, pady=6)

ttk.Label(settings_frame, text="X-axis label:").grid(
    row=0, column=0, padx=10, pady=6)
ttk.Entry(settings_frame, textvariable=xlabel_var, width=38).grid(
    row=0, column=1, padx=10)

ttk.Label(settings_frame, text="Y-axis label:").grid(
    row=0, column=2, padx=10)
ttk.Entry(settings_frame, textvariable=ylabel_var, width=32).grid(
    row=0, column=3, padx=10)

ttk.Label(settings_frame, text="X max (blank = 60):").grid(
    row=1, column=0, padx=10, pady=6)
ttk.Entry(settings_frame, textvariable=xmax_var, width=10).grid(
    row=1, column=1, padx=10, sticky="w")

ttk.Label(settings_frame, text="Y max (blank = 200):").grid(
    row=1, column=2, padx=10)
ttk.Entry(settings_frame, textvariable=ymax_var, width=10).grid(
    row=1, column=3, padx=10, sticky="w")

ttk.Button(settings_frame, text="Update Graph", command=redraw).grid(
    row=1, column=4, padx=10)


# Excel preview

preview_frame = ttk.LabelFrame(
    root, text="Excel Data Preview (First 10 Rows)")
preview_frame.pack(fill="x", padx=20, pady=6)

tree = ttk.Treeview(preview_frame, show="headings", height=4)
tree.pack(fill="x", padx=10, pady=8)


# Results

result_frame = ttk.LabelFrame(root, text="Calculated Results")
result_frame.pack(fill="x", padx=20, pady=6)

bold = ("Segoe UI", 10, "bold")
value_font = ("Segoe UI", 11, "bold")

ttk.Label(result_frame, text="Peak Load (Pu):", font=bold).grid(
    row=0, column=0, padx=10, pady=4)
peak_label = ttk.Label(
    result_frame, text="--", foreground="red", font=value_font)
peak_label.grid(row=0, column=1, padx=10)

ttk.Label(result_frame, text="Displacement at Pu:", font=bold).grid(
    row=0, column=2, padx=10)
peak_displacement_label = ttk.Label(
    result_frame, text="--", font=value_font)
peak_displacement_label.grid(row=0, column=3, padx=10)

ttk.Label(result_frame, text="0.4Pu Load:", font=bold).grid(
    row=1, column=0, padx=10, pady=4)
p40_label = ttk.Label(
    result_frame, text="--", foreground="green", font=value_font)
p40_label.grid(row=1, column=1, padx=10)

ttk.Label(result_frame, text="Displacement at 0.4Pu:", font=bold).grid(
    row=1, column=2, padx=10)
p40_displacement_label = ttk.Label(
    result_frame, text="--", font=value_font)
p40_displacement_label.grid(row=1, column=3, padx=10)

ttk.Label(result_frame, text="0.8Pu Load:", font=bold).grid(
    row=2, column=0, padx=10, pady=4)
endpoint_label = ttk.Label(
    result_frame, text="--", foreground="blue", font=value_font)
endpoint_label.grid(row=2, column=1, padx=10)

ttk.Label(result_frame, text="Displacement at 0.8Pu:", font=bold).grid(
    row=2, column=2, padx=10)
endpoint_displacement_label = ttk.Label(
    result_frame, text="--", font=value_font)
endpoint_displacement_label.grid(row=2, column=3, padx=10)

ttk.Label(result_frame, text="Area up to 0.8Pu:", font=bold).grid(
    row=3, column=0, padx=10, pady=6)
area_label = ttk.Label(
    result_frame, text="--", foreground="blue",
    font=("Segoe UI", 13, "bold"))
area_label.grid(row=3, column=1, columnspan=3, sticky="w", padx=10)


# Buttons  (packed at the bottom BEFORE the graph, so they are always visible)

button_frame = ttk.Frame(root)
button_frame.pack(side="bottom", fill="x", padx=20, pady=10)

ttk.Button(button_frame, text="Calculate Area",
           command=calculate_area).pack(side="left", padx=8)

# ttk.Button(button_frame, text="Export Graph as PNG",
#            command=export_graph).pack(side="left", padx=8)

ttk.Button(button_frame, text="Export Results to Excel",
           command=export_excel).pack(side="left", padx=8)


# Graph

graph_frame = ttk.LabelFrame(root, text="Load vs Displacement Graph")
graph_frame.pack(fill="both", expand=True, padx=20, pady=6)

fig, ax = plt.subplots(figsize=(9, 4))

canvas = FigureCanvasTkAgg(fig, master=graph_frame)
canvas.get_tk_widget().pack(fill="both", expand=True)


root.mainloop()