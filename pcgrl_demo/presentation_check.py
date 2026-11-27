"""Exercise real Tk geometry, replay navigation, and a short live run on Windows."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np

from .app import DemoApp, LIVE, ONE_MODEL, REPLAY, create_root
from .catalog import GROUPS, HERE, PROFILES, require, sha256
from .geometry import exact_geometry
from .presentation import METRICS
from .records import unique, write_json


VIEWPORTS = ((1920, 1080, 1800, 984), (1366, 768, 1326, 677))


def until(root, ready, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        root.update()
        if ready():
            return
        time.sleep(.01)
    raise TimeoutError("Tk did not reach the expected state")


def settle(root):
    end = time.monotonic() + .10
    until(root, lambda: time.monotonic() >= end)


def inside(widget, clip, *, preferred=False):
    require(widget.winfo_ismapped(), f"Unmapped widget: {widget}")
    x = widget.winfo_rootx() - clip.winfo_rootx()
    y = widget.winfo_rooty() - clip.winfo_rooty()
    w, h = widget.winfo_width(), widget.winfo_height()
    require(min(x, y) >= 0 and x + w <= clip.winfo_width() and y + h <= clip.winfo_height(),
            f"Clipped in parent: {widget} rect={x,y,w,h} parent={clip.winfo_width(),clip.winfo_height()}")
    if preferred:
        require(w >= widget.winfo_reqwidth() and h >= widget.winfo_reqheight(), f"Text clipped: {widget}")


def check_viewports(root, app):
    measurements = []
    for display_w, display_h, width, height in VIEWPORTS:
        root.deiconify()
        root.geometry(f"{width}x{height}+12+12")
        until(root, lambda: (root.winfo_width(), root.winfo_height()) == (width, height), timeout=4)
        settle(root)
        require((root.winfo_width(), root.winfo_height()) == (width, height),
                f"Wrong viewport: actual={root.winfo_width()}×{root.winfo_height()}, expected={width}×{height}, "
                f"minimum={root.minsize()}, mode={app.mode}")
        for widget in (app.goal, app.help_button, app.notebook, app.map_heading, app.map_caption, app.legend, app.status_label,
                       app.run_button, app.pause_button, app.step_button, app.reset_button, app.save_button, app.technical_button,
                       app.speed_box, app.play_note,
                       *app.overlays.winfo_children()):
            inside(widget, root, preferred=True)
        inside(app.slider, root)
        inside(app.initial_map, root)
        require(app.initial_map.size >= 4, "Initial map too small")
        inside(app.prepare_button if app.mode == LIVE else app.replay_caption, app.live_tab if app.mode == LIVE else app.replay_tab,
               preferred=True)
        sizes = {card.map.size for card in app.cards.values()}
        require(len(sizes) == 1 and min(sizes) >= 8,
                f"Result map tiles {sizes}, board grid {app.boards.winfo_width()}×{app.boards.winfo_height()}, "
                f"sidebar {app.rail.winfo_width()}, viewport {width}×{height}")
        for card in app.cards.values():
            for widget in (card.heading, card.stage, card.counts, card.map, card.details):
                inside(widget, card, preferred=widget is card.counts)
            for label in (card.facts, card.threshold, *card.measure_names, *card.values, *card.results, card.reason):
                inside(label, card.details, preferred=True)
            require(card.heading.winfo_rootx() + card.heading.winfo_width() <= card.stage.winfo_rootx()
                    or card.heading.winfo_rooty() + card.heading.winfo_height() <= card.stage.winfo_rooty(), "State overlaps title")
            require(card.counts.winfo_rootx() + card.counts.winfo_width() <= card.stage.winfo_rootx(), "State overlaps counters")
            require(card.font.metrics("linespace") >= 16, "Metrics font too small")
        measurements.append({"display_reference": [display_w, display_h], "viewport": [width, height], "mode": app.mode,
                             "models": len(app.cards),
                             "tile_px": min(sizes), "initial_tile_px": app.initial_map.size, "sidebar_px": app.rail.winfo_width(),
                             "metrics_below": next(iter(app.cards.values())).below, "toolbar_one_row": app.bar_wide,
                             "metric_line_px": next(iter(app.cards.values())).font.metrics("linespace")})
    return measurements


def check_caption_wrapping(root, app):
    card = next(iter(app.cards.values()))
    label = card.measure_names[0]
    original = str(label.cget("wraplength"))
    single_line_height = label.winfo_height()
    prefix_width = card.font.measure(METRICS[0].split(" (", 1)[0])
    wrap_px = (prefix_width + card.font.measure(METRICS[0])) // 2
    distance = f"{wrap_px / root.winfo_fpixels('1p'):.4f}p"
    try:
        # Use a Tk screen distance so the regression exercises conversion as well as layout.
        label.configure(wraplength=distance)
        app.render()
        settle(root)
        inside(label, card.details, preferred=True)
        height = label.winfo_height()
        require(height >= 2 * card.font.metrics("linespace") and height > single_line_height,
                "Estimated diameter caption did not wrap into two visible lines")
        return {"tk_distance": distance, "width_px": label.winfo_pixels(label.cget("wraplength")),
                "height_before_px": single_line_height, "height_wrapped_px": height}
    finally:
        label.configure(wraplength=original)
        app.render()
        settle(root)
        require(label.winfo_height() == single_line_height, "Caption did not return to its initial height")


def check_current_overlays(canvas):
    frame = canvas.frame
    require(len(canvas.find_all()) == 196 + 6, "Canvas item count grew across frames")
    expected = {"cursor": (frame.cursor if frame else None, .11),
                "wide_target": (frame.target if frame and PROFILES[frame.profile][1] == "wide" else None, None),
                "changed": (frame.changed if frame else None, .26)}
    for tag, (position, inset) in expected.items():
        items = canvas.find_withtag(tag)
        require(len(items) == 1, f"More than one {tag} overlay")
        item = items[0]
        visible = canvas.itemcget(item, "state") == "normal"
        require(visible == (position is not None), f"Stale or missing {tag} on frame")
        if position is not None:
            padding = 1 if inset is None else canvas.size * inset
            require(np.allclose(canvas.coords(item), canvas.box(*position, padding)), f"Wrong frame coordinates for {tag}")
    visible_path = canvas.itemcget(canvas.diameter_line, "state") == "normal"
    geometry = exact_geometry(canvas.board.tobytes()) if canvas.board is not None and canvas.diameter else None
    path = geometry.path_xy if geometry else ()
    require(visible_path == (len(path) > 1), "Stale diameter path")
    expected_ends = len(set((path[0], path[-1]))) if path else 0
    require(sum(canvas.itemcget(item, "state") == "normal" for item in canvas.endpoints) == expected_ends,
            "Stale diameter endpoints")


def assert_frame(frame, trace, tick):
    a = trace.arrays
    step = min(tick, trace.steps)
    fields = {"regions": "regions", "upstream": "path_upstream", "upstream_gain": "gain_upstream",
              "diameter": "diameter_bfs", "diameter_gain": "gain_bfs", "edits": "cumulative_edits",
              "total_reward": "cumulative_reward", "upstream_goal": "upstream_goal", "bfs_goal": "bfs_goal"}
    require(frame.step == step and np.array_equal(frame.board, a["maps"][step])
            and all(getattr(frame, field) == a[array][step] for field, array in fields.items())
            and frame.ended == bool(a["terminated"][step] or a["truncated"][step]), "Displayed frame differs from trace")
    if step == trace.steps:
        require("+".join(frame.reasons) == trace.metadata["stop_reasons"], "Stop reason differs from trace")


def replay_check(root, app):
    require(app.client is None, "Replay started a live worker")
    app.step_button.invoke()
    require(app.replay_tick == 1 and not app.running, "Single step advanced more than one frame")
    app.run_button.invoke()
    until(root, lambda: app.replay_tick >= 3)
    require(app.step_button.instate(["disabled"]) and app.run_button.instate(["disabled"]), "Playback controls not gated")
    app.pause_button.invoke()
    held = app.replay_tick
    settle(root)
    require(app.replay_tick == held and not app.running, "Paused replay advanced")
    terminal_count = 0
    for label in GROUPS.values():
        app.group.set(label)
        app.load_replay()
        end = max(t.steps for t in app.replays.values())
        app.slider.set(end)
        until(root, lambda: app.seek_job is None and app.replay_tick == end)
        for p, trace in app.replays.items():
            assert_frame(app.cards[p].frame, trace, end)
            frame = trace.frame(end)
            require(str(frame.upstream - frame.upstream_gain + app.target_growth) in app.cards[p].threshold.cget("text"),
                    "Threshold not based on this episode's initial map")
            check_current_overlays(app.cards[p].map)
            terminal_count += 1
        require(app.run_button.instate(["disabled"]) and app.reset_button.instate(["!disabled"]), "Wrong terminal controls")
    app.group.set(GROUPS["mixed"])
    app.load_replay()
    app.slider.set(60)
    until(root, lambda: app.seek_job is None and app.replay_tick == 60)
    early = app.cards["wide_fullyconv2"].frame
    app.step_button.invoke()
    require(early.ended and np.array_equal(early.board, app.cards["wide_fullyconv2"].frame.board)
            and app.cards["wide_fullyconv2"].frame.step == early.step < app.replay_tick, "Early result did not stay fixed")
    for toggle in app.overlays.winfo_children():
        toggle.invoke()
    canvas = app.cards["wide_fullyconv2"].map
    require(canvas.regions and canvas.diameter and len(canvas.find_withtag("overlay")) > 2, "Missing overlays")
    for toggle in app.overlays.winfo_children():
        toggle.invoke()
    require(not canvas.regions and not canvas.diameter, "Overlays did not turn off")
    for tick in (0, 1, 8, 41, 59, 60, 120, 250, 316, 2, 1, 0):
        app.slider.set(tick)
        until(root, lambda: app.seek_job is None and app.replay_tick == tick)
        for card in app.cards.values():
            check_current_overlays(card.map)
    for toggle in app.overlays.winfo_children():
        toggle.invoke()
    for card in app.cards.values():
        check_current_overlays(card.map)
    app.slider.set(max(t.steps for t in app.replays.values()))
    settle(root)
    sizes = check_viewports(root, app)
    wrapping = check_caption_wrapping(root, app)
    app.help_button.invoke()
    settle(root)
    help_windows = [w for w in root.winfo_children() if w.winfo_class() == "Toplevel"]
    require(len(help_windows) == 1, "Help dialog did not open")
    help_windows[0].destroy()
    app.save_button.invoke()
    require(app.last_export and (app.output / app.last_export / "COMMITTED.json").is_file(), "Export not committed")
    app.reset_button.invoke()
    require(app.replay_tick == 0 and app.client is None, "Replay reset did not return to frame zero")
    for card in app.cards.values():
        check_current_overlays(card.map)
    return sizes, {"terminal_frames_checked": terminal_count, "caption_wrapping": wrapping}


def live_check(root, app):
    from .verify import exchange, verify_live_snapshot

    reference = app.replays
    app.notebook.select(app.live_tab)
    until(root, lambda: app.live is not None and app.request is None, timeout=75)
    require(app.mode == LIVE and app.slider.instate(["disabled"]), "Live timeline allows seeking")
    sizes = check_viewports(root, app)
    client = app.client
    models = app.live["models"]
    before, _ = exchange(client, "describe")
    expected_signatures = {p: {key: models[p][key] for key in ("weights", "optimizer")} for p in PROFILES}
    require(before["tick"] == 0 and before["current_signatures"] == expected_signatures,
            "Loaded signatures differ from checkpoint before inference")
    app.step_button.invoke()
    until(root, lambda: app.live["tick"] == 1 and app.request is None)
    for p in PROFILES:
        assert_frame(app.cards[p].frame, reference[p], 1)
    app.run_button.invoke()
    until(root, lambda: app.live["tick"] >= 3)
    app.pause_button.invoke()
    until(root, lambda: app.request is None)
    held = app.live["tick"]
    settle(root)
    require(not app.running and app.live["tick"] == held, "Paused inference advanced")
    app.notebook.select(app.replay_tab)
    until(root, lambda: app.mode == REPLAY and app.replay_tick == 0)
    app.step_button.invoke()
    require(app.replay_tick == 1, "Replay did not step during paused live session")
    app.notebook.select(app.live_tab)
    until(root, lambda: app.mode == LIVE)
    require(app.client is client and not app.running and app.live["tick"] == held,
            "Returning to live view interrupted the paused episode")
    for p, trace in reference.items():
        assert_frame(app.cards[p].frame, trace, held)
    app.run_button.invoke()
    until(root, lambda: app.live["tick"] > held)
    app.speed.set("30")
    until(root, lambda: app.live["ended"] and app.request is None, timeout=55)
    for p in PROFILES:
        assert_frame(app.cards[p].frame, reference[p], reference[p].steps)
        check_current_overlays(app.cards[p].map)
    after, _ = exchange(client, "describe")
    require(after["current_signatures"] == before["current_signatures"], "Inference changed weights or optimizer state")
    matched = verify_live_snapshot(Path(app.live["saved"]), reference)
    app.reset_button.invoke()
    until(root, lambda: app.live["tick"] == 0 and app.request is None)
    app.run_button.invoke()
    until(root, lambda: app.live["tick"] > 0)
    app.reset_button.invoke()
    until(root, lambda: app.live["tick"] == 0 and app.request is None)
    require(app.client is client and all(model["cache_hit"] for model in app.live["models"].values()), "Reset replaced the worker or model")
    for p in PROFILES:
        assert_frame(app.cards[p].frame, reference[p], 0)
    app.layout.set(ONE_MODEL)
    app.budget.set("0%")
    app.prepare_button.invoke()
    until(root, lambda: app.request is None and len(app.cards) == 1)
    frame = app.cards["narrow_cnn2"].frame
    require(frame.max_changes == 1 and frame.max_iterations == 196 and app.client is client, "Single or 0% setup changed semantics")
    sizes += check_viewports(root, app)
    if app.setup_toggle.winfo_ismapped():
        app.setup_toggle.invoke()
        until(root, app.live_options.winfo_ismapped)
        inside(app.prepare_button, root, preferred=True)
        inside(app.initial_map, root)
        app.setup_toggle.invoke()
        until(root, lambda: not app.live_options.winfo_ismapped())
    app.map_id.set("01")
    app.prepare_button.invoke()
    until(root, lambda: app.request is None and app.live["tick"] == 0)
    first = app.cards["narrow_cnn2"].frame
    require(first.upstream != first.diameter, "Fixture must exercise different initial diameter measurements")
    app.step_button.invoke()
    until(root, lambda: app.request is None and app.live["tick"] == 1)
    current = app.cards["narrow_cnn2"].frame
    require(current.upstream - current.upstream_gain == first.upstream
            and current.diameter - current.diameter_gain == first.diameter, "Mixed up initial diameter references")
    expected = f"{first.diameter} → {current.diameter} ({current.diameter_gain:+d})"
    require(app.cards["narrow_cnn2"].values[1].cget("text") == expected, "Displayed BFS baseline uses another measurement")
    return sizes, {"replay_tab_round_trip_checked": True, "matched_traces": matched,
                   "checkpoint_sha256": {p: models[p]["checkpoint_sha256"] for p in PROFILES},
                   "before": before["current_signatures"], "after": after["current_signatures"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dpi", type=int, help="Exercise font layout with this DPI. Omit to use native DPI.")
    parser.add_argument("--live", action="store_true", help="Also load the four real checkpoints and step the live view.")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    ui_sources = {name: sha256(HERE / name) for name in ("app.py", "widgets.py", "presentation.py", "presentation_check.py")}
    output = HERE / "validation" / f"presentation_{unique()}"
    output.mkdir(parents=True)
    root = create_root()
    callback_errors = []

    def callback_error(kind, value, traceback):
        callback_errors.append(f"{kind.__name__}: {value}")
        print(callback_errors[-1], flush=True)

    root.report_callback_exception = callback_error
    if args.dpi:
        root.tk.call("tk", "scaling", args.dpi / 72)
    app = DemoApp(root, output=output)
    root.title("Binary PCGRL Demo · Kiểm tra giao diện")
    screen = [root.winfo_screenwidth(), root.winfo_screenheight()]
    dpi = root.winfo_fpixels("1i")
    print(f"Tk screen={screen}, dpi={dpi:.1f}", flush=True)
    try:
        until(root, lambda: app.mode == REPLAY and len(app.replays) == 4)
        measurements, replay = replay_check(root, app)
        live = None
        if args.live:
            sizes, live = live_check(root, app)
            measurements += sizes
    finally:
        root.tk.call(root.protocol("WM_DELETE_WINDOW"))
        try:
            until(root, lambda: not root.winfo_exists(), timeout=8)
        except Exception as error:
            if "application has been destroyed" not in str(error):
                raise
        require(app.client is None, "Worker was not closed")
    require(not callback_errors, f"Tk callback failures: {callback_errors}")
    report = {"status": "PASS", "native_screen_px": screen, "tk_dpi": dpi, "requested_dpi": args.dpi,
              "measurements": measurements, "three_groups_checked": True, "short_live_checked": args.live,
              "full_live_episode_per_profile": args.live, "current_frame_overlays_checked": True,
              "weights_and_optimizer_unchanged": args.live,
              "different_initial_diameter_references_checked": args.live,
              "worker_closed": True, "ui_sources_sha256": ui_sources, "replay": replay, "live": live}
    write_json(output / "layout.json", report)
    print(f"PASS {output / 'layout.json'}", flush=True)


if __name__ == "__main__":
    main()
