"""Tk Canvas maps with explicit cursor, edit target, and graph overlays."""
from colorsys import hsv_to_rgb
import tkinter as tk
from tkinter import font as tkfont, ttk

from .catalog import CELLS, PROFILES, SIZE
from .geometry import exact_geometry
from .presentation import DISPLAY_NAMES, METRICS


BG = "#eef2f4"
PANEL = "#ffffff"
INK = "#182834"
MUTED = "#526372"
ACCENT = "#115d75"
SUCCESS = "#086747"
FAILURE = "#a34509"
ERROR = "#a72028"
WALL = "#21313f"
FLOOR = "#faf4e7"
GRID = "#d6d6cc"
CURSOR = "#177bb7"
TARGET = "#8a3eb4"
EDIT = "#c65a13"
PATH = "#00685a"
COMPONENTS = tuple("#%02x%02x%02x" % tuple(round(255*c) for c in hsv_to_rgb((i*.618033989) % 1, .24, .97))
                   for i in range(CELLS))
STOP = {"goal": "Đạt mục tiêu", "edit_cap": "Hết lượt sửa", "iteration_cap": "Hết số bước",
        "truncated": "Episode bị cắt"}


def set_theme(root):
    root.configure(background=BG)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", font=("Segoe UI", 10), foreground=INK, background=BG)
    style.configure("TButton", width=0, padding=(9, 4), background="#e2eaf0", bordercolor="#b7c7d2")
    style.configure("Run.TButton", background=ACCENT, foreground="white", font=("Segoe UI", 10, "bold"))
    style.map("Run.TButton", background=[("disabled", "#a5b8be"), ("active", "#0e5155")],
              foreground=[("disabled", "#f5f7f8")])
    style.map("TButton", background=[("active", "#d0e1e9")])
    style.configure("TCombobox", padding=(4, 2), selectbackground=PANEL, selectforeground=INK)
    style.configure("TEntry", padding=(4, 2))
    style.configure("TNotebook", background=BG, borderwidth=0)
    style.configure("TNotebook.Tab", padding=(9, 4), background="#dde6eb")
    style.map("TNotebook.Tab", background=[("selected", PANEL)])
    style.configure("Panel.TFrame", background=PANEL)
    style.configure("Panel.TLabel", background=PANEL)
    style.configure("Title.TLabel", font=("Segoe UI", 17, "bold"), foreground=INK)
    style.configure("Mode.TLabel", font=("Segoe UI", 11, "bold"), foreground=ACCENT)
    style.configure("CardTitle.TLabel", background=PANEL, font=("Segoe UI", 13, "bold"))
    style.configure("Goal.TLabel", background=PANEL, font=("Segoe UI", 11, "bold"))
    style.configure("Hint.TLabel", foreground=MUTED)
    style.configure("PanelHint.TLabel", background=PANEL, foreground=MUTED)
    style.configure("Status.TLabel", font=("Segoe UI", 10), foreground=INK)
    style.configure("Error.Status.TLabel", font=("Segoe UI", 10, "bold"), foreground=ERROR)
    style.configure("Horizontal.TScale", background="#d5e1e7", troughcolor="#c8d8e2", bordercolor="#9db3c0")
    style.configure("TCheckbutton", background=BG)


class MapCanvas(tk.Canvas):
    def __init__(self, parent, size=180):
        super().__init__(parent, width=size, height=size, background=PANEL, highlightthickness=0)
        self.tiles = [self.create_rectangle(0, 0, 0, 0, width=1, outline=GRID) for _ in range(CELLS)]
        # One item per current-frame mark, reused after hiding every mark on redraw.
        self.diameter_line = self.create_line(0, 0, 0, 0, fill=PATH, capstyle="round",
                                               state="hidden", tags=("overlay", "diameter_path"))
        self.endpoints = tuple(self.create_oval(0, 0, 0, 0, fill=PANEL, outline=PATH, state="hidden",
                                                tags=("overlay", f"diameter_endpoint_{i}")) for i in range(2))
        self.target_item = self.create_rectangle(0, 0, 0, 0, outline=TARGET, dash=(3, 2), state="hidden",
                                                   tags=("overlay", "wide_target"))
        self.cursor_item = self.create_rectangle(0, 0, 0, 0, outline=CURSOR, state="hidden", tags=("overlay", "cursor"))
        self.changed_item = self.create_rectangle(0, 0, 0, 0, outline=EDIT, state="hidden", tags=("overlay", "changed"))
        self.colors = [None] * CELLS
        self.board, self.frame = None, None
        self.regions, self.diameter = False, False
        self.size, self.x0, self.y0 = 1., 0., 0.
        self.bind("<Configure>", self.resize)

    def resize(self, event):
        self.size = max(1, (min(event.width, event.height) - 2) // SIZE)
        extent = SIZE * self.size
        self.x0, self.y0 = (event.width - extent)//2, (event.height - extent)//2
        for i, item in enumerate(self.tiles):
            y, x = divmod(i, SIZE)
            self.coords(item, *self.box(x, y, 0))
        self.draw()

    def box(self, x, y, pad):
        s = self.size
        return self.x0 + x*s + pad, self.y0 + y*s + pad, self.x0 + (x+1)*s - pad, self.y0 + (y+1)*s - pad

    def show(self, board, frame=None, *, regions=False, diameter=False):
        self.board, self.frame = board, frame
        self.regions, self.diameter = regions, diameter
        self.draw()

    def draw(self):
        self.itemconfigure("overlay", state="hidden")
        if self.board is None:
            for item in self.tiles:
                self.itemconfigure(item, state="hidden")
            self.colors[:] = [None] * CELLS
            return
        geometry = exact_geometry(self.board.tobytes()) if self.regions or self.diameter else None
        for i, (cell, item) in enumerate(zip(self.board.flat, self.tiles, strict=True)):
            color = WALL if cell else (COMPONENTS[geometry.labels[i]] if self.regions else FLOOR)
            if self.colors[i] != color:
                self.itemconfigure(item, fill=color, outline=GRID if not cell else WALL, state="normal")
                self.colors[i] = color
        if self.diameter and geometry.path_xy:
            coordinates = [(self.x0 + (x+.5)*self.size, self.y0 + (y+.5)*self.size) for x, y in geometry.path_xy]
            if len(coordinates) > 1:
                self.coords(self.diameter_line, *[axis for point in coordinates for axis in point])
                self.itemconfigure(self.diameter_line, state="normal", width=max(1.5, self.size*.105))
            for item, (x, y) in zip(self.endpoints, dict.fromkeys((coordinates[0], coordinates[-1]))):
                r = max(2, self.size*.16)
                self.coords(item, x-r, y-r, x+r, y+r)
                self.itemconfigure(item, state="normal", width=max(1.5, self.size*.10))
        if self.frame is not None:
            width = max(1.5, self.size*.115)
            if self.frame.target and PROFILES[self.frame.profile][1] == "wide":
                self.coords(self.target_item, *self.box(*self.frame.target, 1))
                self.itemconfigure(self.target_item, state="normal", width=width)
            if self.frame.cursor:
                self.coords(self.cursor_item, *self.box(*self.frame.cursor, self.size*.11))
                self.itemconfigure(self.cursor_item, state="normal", width=width)
            if self.frame.changed:
                self.coords(self.changed_item, *self.box(*self.frame.changed, self.size*.26))
                self.itemconfigure(self.changed_item, state="normal", width=width)


def map_legend(parent):
    legend = ttk.Frame(parent, style="Panel.TFrame")
    symbols = ((WALL, "Tường"), (FLOOR, "Ô trống"), (CURSOR, "Con trỏ"),
               (TARGET, "Ô Wide chọn"), (EDIT, "Ô vừa sửa"), (PATH, "Đường kính"))
    unit = tkfont.Font(root=parent, family="Segoe UI", size=10).metrics("linespace")
    for i, (color, label) in enumerate(symbols):
        item = ttk.Frame(legend, style="Panel.TFrame")
        item.grid(row=i//2, column=i%2, sticky="w", padx=(0, 8), pady=1)
        icon = tk.Canvas(item, width=unit, height=unit, background=PANEL, highlightthickness=0)
        icon.pack(side="left", padx=(0, 3))
        if color == PATH:
            center = unit // 2
            icon.create_line(3, center, unit-3, center, fill=PATH, width=2)
            for x in (4, unit-4):
                icon.create_oval(x-2, center-2, x+2, center+2, outline=PATH, fill=PANEL, width=1)
        elif color in (WALL, FLOOR):
            icon.create_rectangle(2, 2, unit-2, unit-2, fill=color, outline=GRID)
        else:
            icon.create_rectangle(3, 3, unit-3, unit-3, outline=color, width=2, dash=(3, 2) if color == TARGET else ())
        ttk.Label(item, text=label, style="PanelHint.TLabel").pack(side="left")
    return legend


class ModelCard(ttk.Frame):
    def __init__(self, parent, profile, target_growth, large=False):
        super().__init__(parent, style="Panel.TFrame")
        self.profile = profile
        self.large = large
        self.target_growth = target_growth
        self.heading = ttk.Label(self, text=DISPLAY_NAMES[profile], style="CardTitle.TLabel")
        self.stage = ttk.Label(self, style="PanelHint.TLabel")
        self.map = MapCanvas(self, 1)
        details = self.details = ttk.Frame(self, style="Panel.TFrame")
        details.columnconfigure(0, weight=1)
        text_style = {"background": PANEL, "borderwidth": 0, "highlightthickness": 0,
                      "padx": 0, "pady": 0, "anchor": "w", "justify": "left"}
        self.facts = tk.Label(details, foreground=INK, **text_style)
        self.facts.grid(row=1, column=0, columnspan=2, sticky="ew")
        self.threshold = tk.Label(details, foreground=MUTED, **text_style)
        self.threshold.grid(row=4, column=0, columnspan=2, sticky="ew")
        self.counts = tk.Label(self, foreground=MUTED, **text_style)
        self.measure_names, self.values, self.results = [], [], []
        for i, name in enumerate(METRICS):
            caption = tk.Label(details, text=name, foreground=MUTED, **text_style)
            value = tk.Label(details, foreground=INK, **text_style)
            result = tk.Label(details, foreground=MUTED, **text_style)
            if i == 0:
                result.grid(row=0, column=0, columnspan=2, sticky="w")
            else:
                result.grid(row=6, column=1, sticky="e", padx=(5, 0))
            self.measure_names.append(caption)
            self.values.append(value)
            self.results.append(result)
        self.reason = tk.Label(details, foreground=MUTED, **text_style)
        self.reason.grid(row=8, column=0, columnspan=2, sticky="ew")
        self.font = tkfont.Font(root=self, family="Segoe UI", size=12 if large else 11)
        self.bold = tkfont.Font(root=self, family="Segoe UI", size=12 if large else 11, weight="bold")
        self.frame = None
        self.below = False
        self.set_phase("")

    def layout(self, width, height):
        # Use the same envelope for all four cards. Current data never affects map size.
        pad, gap = 9, 12
        title_height = self.heading.winfo_reqheight()
        top = title_height + 8
        usable_width, usable_height = width - 2*pad, height - top - 5
        size = 12 if self.large else 11
        self.font.configure(size=size)
        # Never go below 14 physical pixels for presentation text.
        if usable_height < 12*self.font.metrics("linespace") + 15:
            size = -max(14, min(18, (usable_height - 15)//12))
            self.font.configure(size=size)
        self.bold.configure(size=size)
        line = self.font.metrics("linespace")
        counts_y = top - 5
        top += line - 3
        usable_height = height - top - 5
        pair_width = self.bold.measure("195 → 195 (+195)") + self.bold.measure("Kiểm tra BFS: Không đạt") + 10
        side_width = max(pair_width, self.font.measure(METRICS[1]), self.font.measure("Vùng liên thông: 196 / mục tiêu 1"),
                         self.font.measure(f"Ngưỡng: ≥215 · cần tăng ≥{self.target_growth} bước")) + 4
        facts_example = "Lần sửa: 196/196 · Bước hành động: 38.416"
        below_width = max(self.font.measure(facts_example), self.font.measure(METRICS[0]), side_width) + 6
        side_size = max(0, min(usable_height, usable_width - gap - side_width) - 2) // SIZE
        below_size = max(0, min(usable_width, usable_height - 11*line - 15) - 2) // SIZE
        self.below = below_size >= side_size and usable_width >= below_width and below_size > 0
        extent = max(1, below_size if self.below else side_size)*SIZE + 2
        self.heading.place(x=pad, y=3)
        self.counts.place(x=pad, y=counts_y)
        self.stage.configure(font=self.font)
        self.stage.place(relx=1, x=-pad, y=counts_y, anchor="ne")
        if self.below:
            cluster_height = extent + 11*line + 15
            y = top + max(0, (usable_height - cluster_height)//2)
            self.map.place(x=(width - extent)//2, y=y, width=extent, height=extent)
            detail_width = max(below_width, extent)
            self.details.place(x=(width-detail_width)//2, y=y + extent + 3, width=detail_width)
        else:
            span = extent + gap + side_width
            x = pad + max(0, (usable_width-span)//2)
            self.map.place(x=x, y=top + max(0, (usable_height-extent)//2), width=extent, height=extent)
            self.details.place(x=x + extent + gap, y=top - 3, width=side_width)
            detail_width = side_width
        self.facts.configure(font=self.font)
        for i, (caption, value, result) in enumerate(zip(self.measure_names, self.values, self.results, strict=True)):
            caption.grid(row=2 if i == 0 else 5, column=0, columnspan=2, sticky="w")
            caption.configure(font=self.font, wraplength=detail_width)
            value.configure(font=self.bold)
            value.grid(row=3 if i == 0 else 6, column=0, columnspan=2 if i == 0 else 1, sticky="w")
            result.configure(font=self.bold)
        self.reason.configure(wraplength=detail_width, font=self.font)
        self.threshold.configure(wraplength=detail_width, font=self.font)
        self.counts.configure(wraplength=0, font=self.font)
        self._measurements()

    def clear(self):
        self.frame = None
        self.map.show(None)
        self._measurements()
        self.set_phase("")

    def _measurements(self):
        frame = self.frame
        if frame is None:
            self.reason.configure(text="")
            self.facts.configure(text="")
            self.threshold.configure(text="")
            self.counts.configure(text="")
            for label in (*self.measure_names, *self.values, *self.results):
                label.configure(text="")
            return
        localized_step = f"{frame.step:,}".replace(",", ".")
        self.facts.configure(text=f"Vùng liên thông: {frame.regions} / mục tiêu 1")
        self.counts.configure(text=f"Lần sửa: {frame.edits}/{frame.max_changes} · Bước hành động: {localized_step}")
        threshold = frame.upstream - frame.upstream_gain + self.target_growth
        self.threshold.configure(text=f"Ngưỡng: ≥{threshold} · cần tăng ≥{self.target_growth} bước")
        measures = ((frame.upstream, frame.upstream_gain, frame.upstream_goal),
                    (frame.diameter, frame.diameter_gain, frame.bfs_goal))
        for i, (value, gain, reached) in enumerate(measures):
            caption = METRICS[i]
            wrap = self.measure_names[i].winfo_pixels(self.measure_names[i].cget("wraplength"))
            if i == 0 and wrap and self.font.measure(caption) > wrap:
                caption = "Đường kính ước tính\n(thuật toán gốc)"
            self.measure_names[i].configure(text=caption)
            measurement = f"{value - gain} → {value} ({gain:+d})"
            self.values[i].configure(text=measurement)
            text = "Đạt" if reached else "Không đạt" if frame.ended else "Chưa đạt"
            color = SUCCESS if reached else FAILURE if frame.ended else MUTED
            prefix = "Kết quả chung" if i == 0 else "Kiểm tra BFS"
            self.results[i].configure(text=f"{prefix}: {text}", foreground=color)
        reason = " · ".join(STOP[key] for key in frame.reasons)
        self.reason.configure(text=f"Dừng: {reason}" if reason else "")

    def set_phase(self, phase):
        text = "Đã kết thúc" if self.frame is not None and self.frame.ended else phase
        tone = ERROR if text == "Lỗi" else ACCENT if text == "Đang chạy" else MUTED
        self.stage.configure(text=text, foreground=tone)

    def show(self, frame, regions, diameter, phase):
        self.frame = frame
        self.map.show(frame.board, frame, regions=regions, diameter=diameter)
        self._measurements()
        self.set_phase(phase)
