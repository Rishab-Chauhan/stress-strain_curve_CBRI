
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from io import BytesIO


# ---------------- MAIN WINDOW ----------------

root = tk.Tk()
root.title("Load-Displacement Analyzer")
root.geometry("1100x750")
root.minsize(900, 650)

file_path = None
df = None
processed_data = None
area = None
absolute_area = None


# ---------------- VARIABLES ----------------

sheet_var = tk.StringVar()
displacement_var = tk.StringVar()
load_var = tk.StringVar()
file_var = tk.StringVar(value="No file selected")


# ---------------- FUNCTIONS ----------------

def upload_file():

    global file_path

    path = filedialog.askopenfilename(
        title="Select Excel File",
        filetypes=[
            ("Excel Files", "*.xlsx *.xls")
        ]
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
        messagebox.showerror("Error", str(e))


def load_sheet():

    global df

    if not file_path:
        return

    try:
        df = pd.read_excel(
            file_path,
            sheet_name=sheet_var.get()
        )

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
        messagebox.showerror("Error", str(e))


def show_preview():

    # Clear previous table

    for item in tree.get_children():
        tree.delete(item)

    tree["columns"] = list(df.columns)

    for col in df.columns:

        tree.heading(col, text=col)
        tree.column(col, width=130, anchor="center")

    # Display first 10 rows

    for _, row in df.head(10).iterrows():

        values = [
            "" if pd.isna(value) else str(value)
            for value in row
        ]

        tree.insert("", "end", values=values)


def calculate_area():

    global processed_data, area, absolute_area

    if df is None:
        messagebox.showwarning(
            "Warning", "Please upload an Excel file."
        )
        return

    displacement_col = displacement_var.get()
    load_col = load_var.get()

    if not displacement_col or not load_col:
        messagebox.showwarning(
            "Warning", "Please select both columns."
        )
        return

    if displacement_col == load_col:
        messagebox.showwarning(
            "Warning", "Select two different columns."
        )
        return

    try:

        # Select required columns

        data = df[
            [displacement_col, load_col]
        ].copy()

        # Convert to numerical values

        data[displacement_col] = pd.to_numeric(
            data[displacement_col], errors="coerce"
        )

        data[load_col] = pd.to_numeric(
            data[load_col], errors="coerce"
        )

        # Remove invalid rows

        data = data.dropna()

        if len(data) < 2:
            messagebox.showerror(
                "Error",
                "At least two valid data points are required."
            )
            return

        # Sort displacement

        data = data.sort_values(
            by=displacement_col
        ).reset_index(drop=True)

        # Convert to NumPy arrays

        displacement = data[
            displacement_col
        ].to_numpy()

        load = data[
            load_col
        ].to_numpy()

        # Calculate signed area

        if hasattr(np, "trapezoid"):
            area = np.trapezoid(load, x=displacement)
            absolute_area = np.trapezoid(
                np.abs(load), x=displacement
            )
        else:
            area = np.trapz(load, x=displacement)
            absolute_area = np.trapz(
                np.abs(load), x=displacement
            )

        processed_data = data

        # Display results

        signed_label.config(
            text=f"{area:,.4f}"
        )

        absolute_label.config(
            text=f"{absolute_area:,.4f}"
        )

        # Plot graph

        ax.clear()

        ax.plot(
            displacement,
            load,
            color="blue",
            linewidth=1.8,
            label="Load vs Displacement"
        )

        ax.fill_between(
            displacement,
            load,
            0,
            color="skyblue",
            alpha=0.4
        )

        ax.axhline(
            0, color="black", linewidth=0.8
        )

        ax.set_xlabel(displacement_col)
        ax.set_ylabel(load_col)
        ax.set_title("Load vs Displacement Curve")
        ax.grid(True, alpha=0.3)
        ax.legend()

        canvas.draw()

    except Exception as e:
        messagebox.showerror("Calculation Error", str(e))


def export_excel():

    if processed_data is None:
        messagebox.showwarning(
            "Warning",
            "Please calculate the area first."
        )
        return

    path = filedialog.asksaveasfilename(
        title="Save Results",
        defaultextension=".xlsx",
        filetypes=[("Excel Files", "*.xlsx")],
        initialfile="load_displacement_results.xlsx"
    )

    if not path:
        return

    try:

        results = pd.DataFrame({
            "Metric": [
                "Signed Area",
                "Absolute Area"
            ],
            "Value": [
                area,
                absolute_area
            ]
        })

        with pd.ExcelWriter(
            path, engine="openpyxl"
        ) as writer:

            processed_data.to_excel(
                writer,
                index=False,
                sheet_name="Processed Data"
            )

            results.to_excel(
                writer,
                index=False,
                sheet_name="Area Results"
            )

        messagebox.showinfo(
            "Success",
            "Excel results exported successfully!"
        )

    except Exception as e:
        messagebox.showerror("Export Error", str(e))


# ---------------- GUI DESIGN ----------------

# Main heading

title = tk.Label(
    root,
    text="Load-Displacement Graph & Area Calculator",
    font=("Segoe UI", 20, "bold")
)

title.pack(pady=15)


# File selection section

file_frame = ttk.LabelFrame(
    root,
    text="Excel File"
)

file_frame.pack(
    fill="x", padx=20, pady=8
)

ttk.Entry(
    file_frame,
    textvariable=file_var,
    state="readonly"
).pack(
    side="left", fill="x", expand=True,
    padx=10, pady=10
)

ttk.Button(
    file_frame,
    text="Browse Excel File",
    command=upload_file
).pack(
    side="right", padx=10, pady=10
)


# Selection section

selection_frame = ttk.LabelFrame(
    root,
    text="Data Selection"
)

selection_frame.pack(
    fill="x", padx=20, pady=8
)


ttk.Label(
    selection_frame,
    text="Worksheet:"
).grid(
    row=0, column=0, padx=10, pady=10
)

sheet_dropdown = ttk.Combobox(
    selection_frame,
    textvariable=sheet_var,
    state="readonly",
    width=22
)

sheet_dropdown.grid(
    row=0, column=1, padx=10
)

sheet_dropdown.bind(
    "<<ComboboxSelected>>",
    lambda event: load_sheet()
)


ttk.Label(
    selection_frame,
    text="Displacement Column:"
).grid(
    row=0, column=2, padx=10
)

displacement_dropdown = ttk.Combobox(
    selection_frame,
    textvariable=displacement_var,
    state="readonly",
    width=22
)

displacement_dropdown.grid(
    row=0, column=3, padx=10
)


ttk.Label(
    selection_frame,
    text="Load Column:"
).grid(
    row=1, column=0, padx=10, pady=10
)

load_dropdown = ttk.Combobox(
    selection_frame,
    textvariable=load_var,
    state="readonly",
    width=22
)

load_dropdown.grid(
    row=1, column=1, padx=10
)


# Preview section

preview_frame = ttk.LabelFrame(
    root,
    text="Excel Data Preview (First 10 Rows)"
)

preview_frame.pack(
    fill="x", padx=20, pady=8
)

tree = ttk.Treeview(
    preview_frame,
    show="headings",
    height=5
)

tree.pack(
    fill="x", padx=10, pady=10
)


# Results section

result_frame = ttk.LabelFrame(
    root,
    text="Calculated Results"
)

result_frame.pack(
    fill="x", padx=20, pady=8
)


ttk.Label(
    result_frame,
    text="Signed Area:",
    font=("Segoe UI", 11, "bold")
).grid(
    row=0, column=0, padx=15, pady=12
)

signed_label = ttk.Label(
    result_frame,
    text="--",
    font=("Segoe UI", 13, "bold"),
    foreground="blue"
)

signed_label.grid(
    row=0, column=1, padx=15
)


ttk.Label(
    result_frame,
    text="Absolute Area:",
    font=("Segoe UI", 11, "bold")
).grid(
    row=0, column=2, padx=15
)

absolute_label = ttk.Label(
    result_frame,
    text="--",
    font=("Segoe UI", 13, "bold"),
    foreground="green"
)

absolute_label.grid(
    row=0, column=3, padx=15
)


# Graph section

graph_frame = ttk.LabelFrame(
    root,
    text="Load vs Displacement Graph"
)

graph_frame.pack(
    fill="both", expand=True,
    padx=20, pady=8
)

fig, ax = plt.subplots(figsize=(9, 3.5))

canvas = FigureCanvasTkAgg(
    fig,
    master=graph_frame
)

canvas.get_tk_widget().pack(
    fill="both", expand=True
)


# Action buttons

button_frame = ttk.Frame(root)

button_frame.pack(
    fill="x", padx=20, pady=12
)

ttk.Button(
    button_frame,
    text="Calculate Area",
    command=calculate_area
).pack(
    side="left", padx=10
)

ttk.Button(
    button_frame,
    text="Export Results to Excel",
    command=export_excel
).pack(
    side="left", padx=10
)


# ---------------- START APPLICATION ----------------

root.mainloop()
