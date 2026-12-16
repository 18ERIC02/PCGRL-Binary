"""Tkinter front end. Tk owns all widgets and requests frames on demand."""
import json
from pathlib import Path
from queue import Empty, Full
import re
import sys
from time import monotonic
import tkinter as tk
from tkinter import font as tkfont, ttk

from .catalog import BUDGETS, GROUPS, HERE, MILESTONES, PROFILES, SEEDS, Catalog
from .engine import Setup
from .presentation import DISPLAY_NAMES, present_record, architecture_text, goal_text, metric_help, target_increase
from .records import ReplayLibrary, action_text, new_session, snapshot
from .widgets import MUTED, MapCanvas, ModelCard, map_legend, set_theme
from .worker import WorkerClient


LIVE = "Suy luận trực tiếp"
REPLAY = "Phát lại trace đã lưu"
FIXED = "Map đánh giá"
GENERATED = "Map theo seed"
ALL_MODELS = "So sánh 4 mô hình"
ONE_MODEL = "Một mô hình"
CHECKPOINT_LABELS = {"20,48": MILESTONES[0], "40,96": MILESTONES[1]}
PROFILE_LABELS = {name: key for key, name in DISPLAY_NAMES.items()}
GROUP_LABELS = {name: key for key, name in GROUPS.items()}


def brief_error(message):
    line = present_record(message.splitlines()[0]) if message else "Không rõ nguyên nhân"
    if "No such file or directory" in line:
        file = Path(line.rsplit(": ", 1)[-1].strip("\"'"))
        return f"Thiếu tệp {file.name}."
    if "Sai SHA-256 của " in line:
        name = line.split("Sai SHA-256 của ", 1)[1].split(":", 1)[0]
        return f"Tệp {name} khác bản đã xác minh."
    line = re.sub(r"^[A-Za-z]+Error: ", "", line)
    line = re.split(r"[A-Za-z]:[\\/]", line, maxsplit=1)[0].rstrip(" :\"'")
    return re.sub(r"\b[a-fA-F0-9]{64}\b", "…", line)[:140]


class DemoApp:
    def __init__(self, root, output=HERE / "sessions"):
        self.root = root
        self.output = output
        self.mode = REPLAY
        self.client = None
        self.request = None
        self.deferred_setup = None
        self.active_setup = None
        self.live = None
        self.library = None
        self.replays = {}
        self.replay_tick = 0
        self.running = False
        self.closing = False
        self.poll_job = self.play_job = self.seek_job = self.layout_job = None
        self.seek_sync = False
        self.cards = {}
        self.busy = False
        self.last_error = None
        self.last_export = None
        self.error_visible = False
        self.bar_wide = None
        self.setup_expanded = False
        self.setup_layout = None
        self.target_growth = target_increase()

        root.title("Binary PCGRL Demo")
        set_theme(root)
        width, height = min(1800, root.winfo_screenwidth()-30), min(990, root.winfo_screenheight()-78)
        root.geometry(f"{width}x{height}")
        line = tkfont.Font(root=root, family="Segoe UI", size=10).metrics("linespace")
        root.minsize(min(width, max(850, 44*line)), min(height, max(535, min(625, 25*line))))
        root.protocol("WM_DELETE_WINDOW", self.close)
        self._layout()
        self._build_cards(tuple(PROFILES))
        self._controls()
        self.poll_job = root.after(15, self.poll)
        self.startup_job = root.after(70, self.startup_replay)

    def _string(self, value):
        return tk.StringVar(self.root, value=value)

    def _layout(self):
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)
        header = ttk.Frame(self.root, padding=(12, 4, 12, 4))
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(1, weight=1)
        ttk.Label(header, text="Binary PCGRL", style="Title.TLabel").grid(row=0, column=0, sticky="w")
        self.mode_label = ttk.Label(header, text=REPLAY, style="Mode.TLabel")
        self.mode_label.grid(row=0, column=1, sticky="e")

        body = ttk.Frame(self.root, padding=(10, 0, 10, 0))
        body.grid(row=1, column=0, sticky="nsew")
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)
        rail = self.rail = ttk.Frame(body)
        rail.grid(row=0, column=0, sticky="ns", padx=(0, 7))
        rail.columnconfigure(0, weight=1)
        baseline = ttk.Frame(rail, style="Panel.TFrame", padding=(7, 5))
        baseline.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        self.map_heading = ttk.Label(baseline, text="Map ban đầu", style="CardTitle.TLabel")
        self.map_heading.pack(anchor="w")
        self.map_caption = ttk.Label(baseline, text="Chờ dữ liệu", style="PanelHint.TLabel", wraplength=190)
        self.map_caption.pack(anchor="w", pady=(0, 3))
        self.initial_map = MapCanvas(baseline, 1)
        self.initial_map.pack(fill="x")
        self.legend = map_legend(baseline)
        self.legend.pack(fill="x", pady=(3, 0))

        self.notebook = ttk.Notebook(rail)
        self.notebook.grid(row=1, column=0, sticky="ew")
        self.live_tab = ttk.Frame(self.notebook, padding=(6, 3), style="Panel.TFrame")
        self.replay_tab = ttk.Frame(self.notebook, padding=(6, 3), style="Panel.TFrame")
        self.notebook.add(self.live_tab, text="Trực tiếp")
        self.notebook.add(self.replay_tab, text="Phát lại")
        self._live_form()
        self._replay_form()
        self.notebook.select(self.replay_tab)
        self.notebook.bind("<<NotebookTabChanged>>", self.switch_mode)

        workspace = self.workspace = ttk.Frame(body)
        workspace.grid(row=0, column=1, sticky="nsew")
        workspace.columnconfigure(0, weight=1)
        workspace.rowconfigure(1, weight=1)
        objective = ttk.Frame(workspace, style="Panel.TFrame", padding=(9, 2))
        objective.grid(row=0, column=0, sticky="ew", pady=(0, 2))
        objective.columnconfigure(0, weight=1)
        self.goal = ttk.Label(objective, text=goal_text(self.target_growth), style="Goal.TLabel", wraplength=450, justify="left")
        self.goal.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.help_button = ttk.Button(objective, text="Giải thích chỉ số", command=self.metric_help)
        self.help_button.grid(row=0, column=1, sticky="e")
        self.boards = ttk.Frame(workspace)
        self.boards.grid(row=1, column=0, sticky="nsew")
        self.boards.grid_propagate(False)

        dock = ttk.Frame(self.root, padding=(10, 2, 10, 0))
        dock.grid(row=2, column=0, sticky="ew")
        dock.columnconfigure(0, weight=1)
        self.timeline = ttk.Frame(dock)
        self.timeline.grid(row=0, column=0, sticky="ew", pady=(0, 3))
        self.timeline.columnconfigure(1, weight=1)
        ttk.Label(self.timeline, text="Thanh thời gian", style="Hint.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.slider = ttk.Scale(self.timeline, orient="horizontal", from_=0, to=1, command=self.seek)
        self.slider.grid(row=0, column=1, sticky="ew", padx=(0, 8))
        self.slider_label = ttk.Label(self.timeline, text="0 / 0", width=14, anchor="e")
        self.slider_label.grid(row=0, column=2, sticky="e")
        speed_options = ttk.Frame(self.timeline)
        speed_options.grid(row=0, column=3, sticky="e", padx=(12, 0))
        self.speed = self._string("10")
        ttk.Label(speed_options, text="Tốc độ phát").pack(side="left", padx=(0, 4))
        self.speed_box = ttk.Combobox(speed_options, textvariable=self.speed, values=("2", "5", "10", "20", "30"),
                                      state="readonly", width=3)
        self.speed_box.pack(side="left")
        ttk.Label(speed_options, text="bước/s", style="Hint.TLabel").pack(side="left", padx=(4, 0))
        self.action_bar = ttk.Frame(dock)
        self.action_bar.grid(row=1, column=0, sticky="ew")
        self.action_bar.columnconfigure(1, weight=1)
        controls = self.transport = ttk.Frame(self.action_bar)
        self.run_button = ttk.Button(controls, text="Chạy", style="Run.TButton", command=self.start)
        self.pause_button = ttk.Button(controls, text="Tạm dừng", command=self.pause)
        self.step_button = ttk.Button(controls, text="Từng bước", command=self.step)
        self.reset_button = ttk.Button(controls, text="Đặt lại", command=self.reset)
        for button in (self.run_button, self.pause_button, self.step_button, self.reset_button):
            button.pack(side="left", padx=(0, 5))
        overlays = self.overlays = ttk.Frame(self.action_bar)
        tools = self.tools = ttk.Frame(self.action_bar)
        self.regions = tk.BooleanVar(value=False)
        self.diameter = tk.BooleanVar(value=False)
        ttk.Checkbutton(overlays, text="Vùng liên thông", variable=self.regions, command=self.render).pack(side="left", padx=(0, 8))
        ttk.Checkbutton(overlays, text="Đường kính chính xác (BFS)", variable=self.diameter, command=self.render).pack(side="left")
        self.save_button = ttk.Button(tools, text="Lưu ảnh & trace", command=self.save)
        self.save_button.pack(side="right", padx=(6, 0))
        self.technical_button = ttk.Button(tools, text="Thông tin kỹ thuật", command=self.technical)
        self.technical_button.pack(side="right")
        self.place_toolbar(False)

        foot = self.foot = ttk.Frame(self.root, padding=(10, 1, 10, 4))
        foot.grid(row=3, column=0, sticky="ew")
        foot.columnconfigure(0, weight=1)
        self.status_label = ttk.Label(foot, text="Đang mở demo…", style="Status.TLabel", wraplength=625)
        self.status_label.grid(row=0, column=0, sticky="w")
        self.progress = ttk.Progressbar(foot, mode="indeterminate", length=95)
        self.progress.grid(row=0, column=1, sticky="e")
        self.progress.grid_remove()
        self.play_note = ttk.Label(foot, text="Tốc độ phát không phản ánh tốc độ suy luận.", style="Hint.TLabel")
        self.play_note.grid(row=0, column=2, sticky="e", padx=(10, 0))
        for widget in (self.workspace, self.rail, self.boards, self.action_bar, self.foot):
            widget.bind("<Configure>", self.request_layout)

    def place_toolbar(self, wide):
        if wide == self.bar_wide:
            return
        self.bar_wide = wide
        self.transport.grid(row=0, column=0, columnspan=1 if wide else 3, sticky="w")
        self.overlays.grid(row=0 if wide else 1, column=1 if wide else 0, columnspan=1 if wide else 2,
                           sticky="e" if wide else "w", padx=(0, 8))
        self.tools.grid(row=0 if wide else 1, column=2, sticky="e")

    def request_layout(self, _event=None):
        if self.layout_job is None and not self.closing:
            self.layout_job = self.root.after_idle(self.fit_layout)

    def fit_layout(self):
        self.layout_job = None
        available = self.action_bar.winfo_width()
        wide = available >= sum(w.winfo_reqwidth() for w in (self.transport, self.overlays, self.tools)) + 22
        self.place_toolbar(wide)
        wrap = max(100, self.workspace.winfo_width() - self.help_button.winfo_reqwidth() - 28)
        if int(self.goal.cget("wraplength")) != wrap:
            self.goal.configure(wraplength=wrap)
        wrap = self.foot.winfo_width() - self.play_note.winfo_reqwidth() - self.progress.winfo_reqwidth() - 35
        self.status_label.configure(wraplength=max(120, wrap))

        rail_width, rail_height = self.rail.winfo_width(), self.rail.winfo_height()
        if rail_width > 40 and rail_height > 40:
            self.fit_sidebar(rail_width, rail_height)

        if self.cards and self.boards.winfo_width() > 40 and self.boards.winfo_height() > 40:
            columns = 1 if len(self.cards) == 1 else 2
            width = self.boards.winfo_width() // columns - (3 if columns == 2 else 0)
            height = self.boards.winfo_height() // columns - (3 if columns == 2 else 0)
            for card in self.cards.values():
                card.layout(width, height)

    def fit_sidebar(self, width, height):
        self.map_caption.configure(wraplength=width - 14)
        fixed = self.map_heading.winfo_reqheight() + self.map_caption.winfo_reqheight() + self.legend.winfo_reqheight() + 55
        tab = self.live_tab if self.mode == LIVE else self.replay_tab
        if tab is self.live_tab:
            compact = height - fixed - self.live_options.winfo_reqheight() - self.prepare_button.winfo_reqheight() < 126
            expanded = self.setup_expanded or not compact
            if (compact, expanded) != self.setup_layout:
                self.setup_layout = compact, expanded
                self.setup_toggle.configure(text="Ẩn cấu hình" if expanded else "Cấu hình suy luận")
                if compact:
                    self.setup_toggle.grid()
                else:
                    self.setup_toggle.grid_remove()
                if expanded:
                    self.live_options.grid()
                else:
                    self.live_options.grid_remove()
                self.request_layout()
        tab_height = tab.winfo_reqheight()
        if int(self.notebook.cget("height")) != tab_height:
            self.notebook.configure(height=tab_height)
        side = min(width - 14, max(58, height - fixed - tab_height))
        if int(self.initial_map.cget("height")) != side:
            self.initial_map.configure(height=side)

    def toggle_setup(self):
        self.setup_expanded = not self.setup_expanded
        self.request_layout()

    def _combo(self, parent, variable, values, width=16):
        return ttk.Combobox(parent, values=values, textvariable=variable, width=width, state="readonly")

    def _row(self, parent, row, label, widget):
        caption = ttk.Label(parent, text=label, style="Panel.TLabel")
        caption.grid(row=row, column=0, sticky="w", padx=(0, 5), pady=1)
        widget.grid(row=row, column=1, sticky="ew", pady=1)
        return caption

    def _live_form(self):
        self.live_tab.columnconfigure(0, weight=1)
        self.setup_toggle = ttk.Button(self.live_tab, text="Cấu hình suy luận", command=self.toggle_setup)
        self.setup_toggle.grid(row=0, column=0, sticky="ew", pady=(1, 3))
        self.setup_toggle.grid_remove()
        tab = self.live_options = ttk.Frame(self.live_tab, style="Panel.TFrame")
        tab.grid(row=1, column=0, sticky="ew")
        tab.columnconfigure(1, weight=1)
        self.layout = self._string(ALL_MODELS)
        self.profile = self._string(next(iter(PROFILE_LABELS)))
        self.model_seed = self._string("42")
        self.milestone = self._string("40,96")
        self.source = self._string(FIXED)
        self.map_group = self._string("42")
        self.map_id = self._string("00")
        self.map_seed = self._string("20261117")
        self.action_seed = self._string("3030000")
        self.budget = self._string("20%")
        self._row(tab, 0, "Bố cục", self._combo(tab, self.layout, (ALL_MODELS, ONE_MODEL), width=15))
        self.profile_box = self._combo(tab, self.profile, tuple(PROFILE_LABELS), width=27)
        self.profile_caption = ttk.Label(tab, text="Mô hình", style="Panel.TLabel")
        self.profile_caption.grid(row=1, column=0, columnspan=2, sticky="w", pady=(1, 0))
        self.profile_box.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, 1))
        setup_line = ttk.Frame(tab, style="Panel.TFrame")
        self._row(tab, 3, "Seed model", setup_line)
        self._combo(setup_line, self.model_seed, SEEDS, width=4).pack(side="left")
        ttk.Label(setup_line, text="Triệu", style="Panel.TLabel").pack(side="left", padx=3)
        self._combo(setup_line, self.milestone, tuple(CHECKPOINT_LABELS), width=5).pack(side="left")
        self._row(tab, 4, "Nguồn map", self._combo(tab, self.source, (FIXED, GENERATED)))
        self.map_fields = ttk.Frame(tab, style="Panel.TFrame")
        self.map_fields.grid(row=5, column=0, columnspan=2, sticky="ew")
        self.fixed_fields = ttk.Frame(self.map_fields, style="Panel.TFrame")
        ttk.Label(self.fixed_fields, text="Nhóm", style="Panel.TLabel").pack(side="left", padx=(0, 4))
        self._combo(self.fixed_fields, self.map_group, SEEDS, width=5).pack(side="left")
        ttk.Label(self.fixed_fields, text="Map", style="Panel.TLabel").pack(side="left", padx=(7, 4))
        self._combo(self.fixed_fields, self.map_id, tuple(f"{i:02d}" for i in range(40)), width=4).pack(side="left")
        self.fixed_fields.pack(fill="x", pady=2)
        self.generated_fields = ttk.Frame(self.map_fields, style="Panel.TFrame")
        ttk.Label(self.generated_fields, text="Seed map", style="Panel.TLabel").pack(side="left", padx=(0, 5))
        ttk.Entry(self.generated_fields, textvariable=self.map_seed, width=15).pack(side="left", expand=True, fill="x")
        self._row(tab, 6, "Seed hành động", ttk.Entry(tab, textvariable=self.action_seed, width=12))
        self._row(tab, 7, "Ngân sách sửa", self._combo(tab, self.budget, tuple(f"{b}%" for b in BUDGETS)))
        self.zero_budget = ttk.Label(tab, text="0% vẫn cho phép 1 lần sửa.", style="PanelHint.TLabel")
        self.zero_budget.grid(row=8, column=0, columnspan=2, sticky="w")
        self.prepare_button = ttk.Button(self.live_tab, text="Nạp và chuẩn bị", command=self.prepare)
        self.prepare_button.grid(row=2, column=0, sticky="ew", pady=(4, 1))
        self.show_live_fields()

        for f in (self.layout, self.profile, self.model_seed, self.milestone, self.map_seed, self.action_seed, self.budget):
            f.trace_add("write", self.edit_configuration)
        for f in (self.map_group, self.map_id, self.source):
            f.trace_add("write", self.sync_map_source)

    def _replay_form(self):
        tab = self.replay_tab
        self.group = self._string(GROUPS["mixed"])
        ttk.Label(tab, text="Nhóm phát lại", style="Panel.TLabel").pack(anchor="w", pady=(2, 3))
        chooser = self._combo(tab, self.group, tuple(GROUP_LABELS), width=19)
        chooser.pack(fill="x")
        chooser.bind("<<ComboboxSelected>>", self.load_replay)
        self.replay_caption = ttk.Label(tab, style="PanelHint.TLabel", wraplength=226, justify="left")
        self.replay_caption.pack(anchor="w", pady=(7, 3))
        ttk.Button(tab, text="Đọc trace", command=self.load_replay).pack(fill="x", pady=3)

    def status(self, message, *, error=False):
        self.error_visible = error
        self.status_label.configure(text=message, style="Error.Status.TLabel" if error else "Status.TLabel")

    def loading(self, enabled):
        if self.busy == enabled:
            return
        self.busy = enabled
        if enabled:
            self.progress.grid()
            self.progress.start(14)
        else:
            self.progress.stop()
            self.progress.grid_remove()

    def _build_cards(self, profiles):
        if tuple(self.cards) == profiles:
            return
        for card in self.cards.values():
            card.destroy()
        for i in range(2):
            self.boards.rowconfigure(i, weight=0, uniform="")
            self.boards.columnconfigure(i, weight=0, uniform="")
        grid = 1 if len(profiles) == 1 else 2
        for i in range(grid):
            self.boards.rowconfigure(i, weight=1, uniform="rows")
            self.boards.columnconfigure(i, weight=1, uniform="cols")
        self.cards = {}
        for i, profile in enumerate(profiles):
            y, x = divmod(i, grid)
            card = ModelCard(self.boards, profile, self.target_growth, large=grid == 1)
            px = (0, 3) if x == 0 else (3, 0)
            py = (0, 3) if y == 0 else (3, 0)
            card.grid(row=y, column=x, sticky="nsew", padx=px if grid == 2 else 0, pady=py if grid == 2 else 0)
            self.cards[profile] = card
        self.request_layout()

    def sync_map_source(self, *_):
        if self.source.get() == FIXED:
            self.generated_fields.pack_forget()
            self.fixed_fields.pack(fill="x", pady=2)
            seed = 3_030_000 + 1000 * SEEDS.index(int(self.map_group.get())) + int(self.map_id.get())
        else:
            self.fixed_fields.pack_forget()
            self.generated_fields.pack(fill="x", pady=2)
            seed = 3_030_000
        self.action_seed.set(str(seed))
        self.request_layout()

    def edit_configuration(self, *_):
        self.show_live_fields()
        self.request_layout()
        if self.mode == LIVE:
            self.pause(quiet=True)
            self.deferred_setup = None
            self.status("Cấu hình đã đổi. Nạp và chuẩn bị, hoặc bấm Chạy để áp dụng.")
            self._controls()

    def show_live_fields(self):
        single = self.layout.get() == ONE_MODEL
        for widget in (self.profile_box, self.profile_caption):
            if single:
                widget.grid()
            else:
                widget.grid_remove()
        if self.budget.get() == "0%":
            self.zero_budget.grid()
        else:
            self.zero_budget.grid_remove()

    def settings(self):
        profiles = tuple(PROFILES) if self.layout.get() == ALL_MODELS else (PROFILE_LABELS[self.profile.get()],)
        try:
            fixed = self.source.get() == FIXED
            setup = Setup(profiles, int(self.model_seed.get()), CHECKPOINT_LABELS[self.milestone.get()], int(self.budget.get()[:-1]),
                          "frozen_pool" if fixed else "new_seed", int(self.map_group.get()), int(self.map_id.get()),
                          0 if fixed else int(self.map_seed.get()), int(self.action_seed.get()))
        except ValueError as error:
            raise ValueError("Seed map và seed hành động phải là số nguyên không âm") from error
        setup.validate()
        return setup

    def switch_mode(self, _event=None):
        if self.closing:
            return
        mode = LIVE if self.notebook.select() == str(self.live_tab) else REPLAY
        if mode == self.mode:
            return
        self.pause(quiet=True)
        self.deferred_setup = None
        self.mode = mode
        self.mode_label.configure(text=f"{LIVE} · CPU 2 luồng" if mode == LIVE else REPLAY)
        if mode == REPLAY:
            self.loading(False)
            self.load_replay()
        else:
            self.render()
            if self.live:
                self.status("Sẵn sàng suy luận." if self.live["tick"] == 0 else "Đang xem phiên suy luận đã dừng hoặc tạm dừng.")
            elif self.request is None:
                self.prepare()
        self.request_layout()
        self._controls()

    def startup_replay(self):
        if self.mode == REPLAY and not self.replays:
            self.load_replay()

    def load_replay(self, _event=None):
        self.pause(quiet=True)
        try:
            if self.library is None:
                self.library = ReplayLibrary(Catalog())
            self.replays = self.library.group(GROUP_LABELS[self.group.get()])
            self.replay_tick = 0
            trace = next(iter(self.replays.values()))
            m = trace.metadata
            self.replay_caption.configure(text=f"Seed model {m['seed']} · map {m['map_id']:02d}\n40,96 triệu · ngân sách {m['budget_pct']}%")
            self.render()
            self.status("Sẵn sàng phát lại. Kéo thanh thời gian để chọn frame.")
        except (OSError, ValueError, KeyError) as error:
            self.replays = {}
            self.last_error = str(error)
            self.replay_caption.configure(text="")
            self.render()
            self.status(f"Lỗi đọc trace · {brief_error(str(error))}", error=True)
        self._controls()

    def active_view(self):
        if self.mode == LIVE and self.live:
            return self.live["frames"], self.live["initial"], self.live["map_init"]
        if self.mode == REPLAY and self.replays:
            first = next(iter(self.replays.values()))
            return [trace.frame(self.replay_tick) for trace in self.replays.values()], first.arrays["initial"], first.metadata["map_init"]
        return [], None, None

    def render(self):
        frames, initial, init = self.active_view()
        if not frames:
            self.initial_map.show(None)
            self.map_caption.configure(text="Chờ dữ liệu")
            for card in self.cards.values():
                card.clear()
            self.update_timeline([], 0)
            self.mode_label.configure(text=f"{LIVE} · CPU 2 luồng" if self.mode == LIVE else REPLAY)
            return
        regions, diameter = self.regions.get(), self.diameter.get()
        self._build_cards(tuple(f.profile for f in frames))
        self.initial_map.show(initial, regions=regions, diameter=diameter)
        caption = (f"Nhóm {init['map_group_seed']} · map {init['map_id']:02d}" if init["source"] == "frozen_pool"
                   else f"Seed {init['map_seed']} · p(trống) {init['empty_probability']:.3f}")
        if self.map_caption.cget("text") != caption:
            self.map_caption.configure(text=caption)
            self.request_layout()
        for frame in frames:
            self.cards[frame.profile].show(frame, regions, diameter, self.phase(frame))
        if self.mode == LIVE:
            step = "40,96" if self.active_setup and self.active_setup.checkpoint_step == MILESTONES[1] else "20,48"
            if self.active_setup:
                self.mode_label.configure(text=f"{LIVE} · CPU · seed {self.active_setup.model_seed} · {step} triệu")
        self.update_timeline(frames, self.live["tick"] if self.mode == LIVE else self.replay_tick)

    def phase(self, frame):
        if frame is None:
            return "Lỗi" if self.error_visible else ""
        if self.running:
            return "Đang chạy"
        return "Tạm dừng" if frame.step else "Sẵn sàng"

    def update_timeline(self, frames, tick):
        self.seek_sync = True
        try:
            if self.mode == REPLAY:
                end = max((t.steps for t in self.replays.values()), default=0)
                label = f"{tick} / {end}"
            else:
                end = max((frame.max_iterations for frame in frames), default=1)
                label = f"Bước {tick:,.0f}".replace(",", ".")
            self.slider.configure(to=max(1, end))
            self.slider.set(tick)
            self.slider_label.configure(text=label)
        finally:
            self.seek_sync = False

    def prepare(self, autoplay=False):
        if self.mode != LIVE or self.closing:
            return
        self.pause(quiet=True)
        try:
            setup = self.settings()
        except ValueError as error:
            self.failure(str(error))
            return
        self.deferred_setup = (setup, autoplay)
        self.service_prepare()
        self._controls()

    def service_prepare(self):
        if self.request is not None or self.deferred_setup is None or self.mode != LIVE:
            return
        setup, autoplay = self.deferred_setup
        self.deferred_setup = None
        self.status("Đang nạp và kiểm tra checkpoint…")
        self.loading(True)
        self.send("prepare", setup, (setup, autoplay))

    def send(self, command, arguments=None, context=None):
        try:
            if self.client is None:
                self.client = WorkerClient(self.output)
            self.request = (self.client.send(command, arguments), command, context)
        except (OSError, RuntimeError, Full) as error:
            self.failure(str(error))
        self._controls()

    def failure(self, message):
        self.running = False
        self.loading(False)
        self.status(f"Lỗi · {brief_error(message)}", error=True)
        self.last_error = message
        self._controls()

    def poll(self):
        if self.closing:
            return
        if self.client is not None:
            for _ in range(12):
                try:
                    response = self.client.replies.get_nowait()
                except Empty:
                    break
                self.receive(*response)
            if not self.client.process.is_alive():
                result = self.client.cleanup()
                self.client = None
                self.request = None
                self.live = None
                self.active_setup = None
                if self.mode == LIVE:
                    self.render()
                    self.failure(f"Tiến trình suy luận đã thoát, mã {result['exitcode']}.")
            if self.request is None:
                self.service_prepare()
        self.poll_job = self.root.after(15, self.poll)

    def receive(self, request_id, kind, payload):
        if self.request is None or request_id != self.request[0]:
            return
        _, command, context = self.request
        if kind == "progress":
            if self.mode == LIVE:
                payload = present_record(payload)
                self.status(payload)
            return
        self.request = None
        if kind == "error":
            if command != "save":
                self.active_setup = None
                self.live = None
            if self.mode == LIVE:
                self.render()
                self.failure(payload["message"])
            self.last_error = payload["traceback"]
        elif command == "prepare":
            self.active_setup, autoplay = context
            self.live = payload
            if self.mode == LIVE and self.deferred_setup is None:
                self.loading(False)
                self.status("Sẵn sàng suy luận.")
                self.render()
                if autoplay and self.matches_setup():
                    self.start()
        elif command == "advance":
            self.live.update(payload)
            if self.mode == LIVE and self.deferred_setup is None:
                self.render()
                if payload["ended"]:
                    self.running = False
                    self.last_export = payload.get("saved")
                    self.status("Đã kết thúc suy luận. Ảnh và trace đã lưu.")
                else:
                    phase = "Đang chạy" if self.running else "Tạm dừng"
                    self.status(f"{phase} tại bước {payload['tick']}.")
                    if self.running:
                        self.schedule()
        elif command == "save" and self.mode == LIVE:
            self.last_export = payload
            self.status("Đã lưu ảnh và trace. Vị trí lưu nằm trong Thông tin kỹ thuật.")
        self._controls()

    def matches_setup(self):
        try:
            return self.active_setup == self.settings()
        except ValueError:
            return False

    def start(self):
        if self.closing or self.running:
            return
        if self.mode == LIVE:
            if self.request is not None:
                return
            if not self.live or not self.matches_setup():
                self.prepare(autoplay=True)
                return
            if self.live["ended"]:
                self.status("Bấm Đặt lại để bắt đầu một phiên mới.")
                return
        elif not self.replays or self.replay_tick >= max(t.steps for t in self.replays.values()):
            return
        self.running = True
        self.status("Đang chạy bản phát lại." if self.mode == REPLAY else "Đang chạy suy luận.")
        self.schedule(0)
        self._controls()

    def pause(self, quiet=False):
        self.running = False
        if self.play_job is not None:
            self.root.after_cancel(self.play_job)
            self.play_job = None
        if self.deferred_setup is not None:
            self.deferred_setup = self.deferred_setup[0], False
        if self.request is not None and self.request[1] == "prepare":
            rid, command, (setup, _) = self.request
            self.request = rid, command, (setup, False)
        if not quiet:
            text = "Tạm dừng sau bước đang xử lý." if self.mode == LIVE and self.request else "Đã tạm dừng."
            self.status(text)
        self._controls()

    def schedule(self, delay=None):
        if self.running and self.play_job is None:
            milliseconds = round(1000 / int(self.speed.get())) if delay is None else delay
            self.play_job = self.root.after(milliseconds, self.play_tick)

    def play_tick(self):
        self.play_job = None
        if self.running and not self.closing:
            self.take_step()

    def take_step(self):
        if self.mode == LIVE:
            if self.request is None and self.live and self.matches_setup() and not self.live["ended"]:
                self.send("advance")
        elif self.replays:
            end = max(t.steps for t in self.replays.values())
            self.replay_tick = min(self.replay_tick + 1, end)
            self.render()
            if self.replay_tick == end:
                self.running = False
                self.status("Đã kết thúc phát lại.")
                self._controls()
            else:
                self.schedule()

    def step(self):
        self.pause(quiet=True)
        self.take_step()
        if self.mode == REPLAY and self.replays and self.replay_tick < max(t.steps for t in self.replays.values()):
            self.status(f"Tạm dừng tại frame {self.replay_tick}.")

    def reset(self):
        if self.mode == LIVE:
            self.prepare()
        else:
            self.pause(quiet=True)
            self.replay_tick = 0
            self.render()
            self.status("Sẵn sàng phát lại ở frame đầu.")
            self._controls()

    def seek(self, value):
        if self.seek_sync or self.mode != REPLAY or not self.replays:
            return
        self.pause(quiet=True)
        self.replay_tick = round(float(value))
        if self.seek_job is None:
            self.seek_job = self.root.after_idle(self.finish_seek)

    def finish_seek(self):
        self.seek_job = None
        if self.mode != REPLAY or self.closing:
            return
        self.render()
        ended = self.replays and self.replay_tick == max(t.steps for t in self.replays.values())
        self.status("Đã kết thúc phát lại." if ended else f"Tạm dừng tại frame {self.replay_tick}.")
        self._controls()

    def save(self):
        self.pause(quiet=True)
        if self.mode == LIVE:
            if self.live and self.request is None:
                self.send("save")
        elif self.replays:
            first = next(iter(self.replays.values()))
            try:
                session = new_session(self.output, {"mode": "replay", "source_group": first.metadata["selection_group"],
                                                     "source_map": first.metadata["map_init"]},
                                      first.arrays["initial"], first.arrays["cursors_xy"][0])
                result = snapshot(session, self.replays, self.replay_tick)
                self.last_export = str(result)
                self.status("Đã lưu ảnh và trace. Vị trí lưu nằm trong Thông tin kỹ thuật.")
            except OSError as error:
                self.failure(str(error))

    def _controls(self):
        pending = self.request is not None
        view = self.live if self.mode == LIVE else self.replays
        ended = (bool(self.live and self.live["ended"] and self.matches_setup()) if self.mode == LIVE
                 else bool(self.replays and self.replay_tick >= max(t.steps for t in self.replays.values())))
        blocked = pending and self.mode == LIVE
        idle = not (self.running or blocked)
        can_run = idle and not ended and (self.mode == LIVE or bool(view))
        can_step = idle and bool(view) and not ended and (self.mode == REPLAY or self.matches_setup())
        preparing = blocked and self.request[1] == "prepare"
        can_reset = bool(view) if self.mode == REPLAY else not preparing and self.deferred_setup is None
        controls = ((self.run_button, can_run), (self.step_button, can_step), (self.reset_button, can_reset),
                    (self.pause_button, self.running or preparing), (self.save_button, idle and bool(view)),
                    (self.prepare_button, idle))
        for button, enabled in controls:
            button.state(["!disabled" if enabled and not self.closing else "disabled"])
        self.slider.state(["!disabled" if self.mode == REPLAY and view and not self.closing else "disabled"])
        for card in self.cards.values():
            card.set_phase(self.phase(card.frame))

    def technical(self):
        window = tk.Toplevel(self.root)
        window.title("Thông tin kỹ thuật · Binary PCGRL")
        window.geometry(f"{min(860, self.root.winfo_screenwidth()-30)}x{min(570, self.root.winfo_screenheight()-90)}")
        display = tk.Text(window, font=("Consolas", 10), wrap="word", padx=10, pady=9, bg="white", foreground=MUTED)
        bar = ttk.Scrollbar(window, orient="vertical", command=display.yview)
        bar.pack(side="right", fill="y")
        display.configure(yscrollcommand=bar.set)
        display.pack(side="left", fill="both", expand=True)
        display.insert("end", architecture_text())
        if self.mode == REPLAY and self.replays:
            data = {p: trace.metadata for p, trace in self.replays.items()}
            display.insert("end", self.library.rule + "\n")
        else:
            keys = ("session", "map_init", "models", "device", "prepare_ms", "worker_ms", "times")
            data = {key: self.live[key] for key in keys if self.live and key in self.live}
        if self.last_export:
            data["last_export"] = self.last_export
        frames, _, _ = self.active_view()
        data["frames"] = [{"profile": frame.profile, "step": frame.step, "cursor": frame.cursor,
                           "last_action": frame.action, "action_detail": action_text(frame.profile, frame.action, frame.target),
                           "target": frame.target, "changed": frame.changed, "stop_reasons": frame.reasons}
                          for frame in frames]
        display.insert("end", present_record(json.dumps(data, ensure_ascii=False, indent=2)))
        if self.last_error:
            display.insert("end", "\n\nLỗi gần nhất\n" + present_record(self.last_error))
        display.configure(state="disabled")

    def metric_help(self):
        window = tk.Toplevel(self.root)
        window.title("Giải thích chỉ số · Binary PCGRL")
        window.geometry(f"{min(830, self.root.winfo_screenwidth()-50)}x{min(710, self.root.winfo_screenheight()-100)}")
        window.columnconfigure(0, weight=1)
        window.rowconfigure(0, weight=1)
        text = tk.Text(window, wrap="word", font=("Segoe UI", 11), padx=15, pady=10,
                       background="white", foreground=MUTED, borderwidth=0)
        text.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(window, orient="vertical", command=text.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        text.configure(yscrollcommand=scrollbar.set)
        text.tag_configure("heading", font=("Segoe UI", 12, "bold"), spacing1=9, spacing3=4)
        text.tag_configure("body", spacing3=8)
        for heading, body in metric_help(self.target_growth):
            text.insert("end", heading + "\n", "heading")
            text.insert("end", body + "\n", "body")
        text.configure(state="disabled")
        ttk.Button(window, text="Đóng", command=window.destroy).grid(row=1, column=0, columnspan=2, sticky="e", padx=12, pady=8)
        window.bind("<Escape>", lambda _event: window.destroy())

    def close(self):
        if self.closing:
            return
        self.pause(quiet=True)
        self.closing = True
        self._controls()
        for job in (self.poll_job, self.startup_job, self.seek_job, self.layout_job):
            if job is not None:
                self.root.after_cancel(job)
        self.loading(False)
        if self.client is None:
            self.root.destroy()
            return
        self.status("Đang lưu phiên và đóng tiến trình suy luận…")
        self.client.begin_close()
        self.close_deadline = monotonic() + 6
        self.wait_close()

    def wait_close(self):
        if self.client.process.is_alive():
            if monotonic() > self.close_deadline:
                self.client.process.terminate()
                self.close_deadline = float("inf")
                print("PCGRL demo worker did not close within 6 seconds", file=sys.stderr)
            self.root.after(25, self.wait_close)
            return
        self.client.cleanup()
        self.client = None
        self.root.destroy()


def create_root():
    if sys.platform == "win32":
        from ctypes import windll

        windll.user32.SetProcessDPIAware()
    return tk.Tk()


def main():
    root = create_root()
    app = DemoApp(root)
    try:
        root.mainloop()
    finally:
        if app.client is not None:
            app.client.close()
