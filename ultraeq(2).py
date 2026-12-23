import numpy as np
import sounddevice as sd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.widgets import Button, TextBox
import queue
import time


# ================= AUDIO SETTINGS =================
SAMPLE_RATE  = 48000       # Hz — audio sample rate
BLOCK_SIZE   = 2048        # samples per FFT block
DEVICE_INDEX = None        # None = system default input device
CHANNEL      = 0           # channel index to read (0 = first/mono)

SMOOTHING               = 0.5    # EMA coefficient — lower = faster decay between blows
ULTRA_MIN_FREQ          = 6000  # Hz — lower bound of detection band
ULTRA_MAX_FREQ          = 8000  # Hz — upper bound of detection band
DETECTION_RATIO_THRESHOLD = 7.0  # adaptive: peak must be N x mean to trigger
HYSTERESIS_RATIO        = 0.4    # signal must drop to this fraction of threshold before re-arming

ADAPTIVE_THRESHOLD    = True
FIXED_THRESHOLD_LEVEL = 0.018   # used when adaptive is off

DOUBLE_WHISTLE_WINDOW = 3.0    # seconds — max gap between two whistles for "double"
WHISTLE_COOLDOWN      = 0.4    # seconds — min gap before detection re-arms after a blow

# ================= DEFAULT GAME SETTINGS =================
DEFAULT_GAME_MINUTES     = 15
DEFAULT_HALFTIME_MINUTES = 5
MAX_ROUNDS               = 3

# ================= DEFAULT TEAM ABBREVIATIONS =================
DEFAULT_DARK_ABBR  = "DAR"
DEFAULT_LIGHT_ABBR = "LIT"

# ================= THEMES =================
DARK_THEME = {
    "bg":       "#0d0d0d",
    "panel":    "#1a1a2e",
    "accent":   "#e94560",
    "accent2":  "#0f3460",
    "text":     "#e0e0e0",
    "subtext":  "#888888",
    "green":    "#00e676",
    "red":      "#ff1744",
    "btn_bg":   "#16213e",
    "grid":     "#2a2a4a",
    "score_dark_panel":  "#111122",
    "score_light_panel": "#1a1a1a",
    "score_dark_edge":   "#0f3460",
    "score_light_edge":  "#555555",
}
LIGHT_THEME = {
    "bg":       "#f4f4f8",
    "panel":    "#ffffff",
    "accent":   "#c0392b",
    "accent2":  "#2980b9",
    "text":     "#1a1a2e",
    "subtext":  "#666677",
    "green":    "#27ae60",
    "red":      "#e74c3c",
    "btn_bg":   "#dde3f0",
    "grid":     "#ccccdd",
    "score_dark_panel":  "#2c3e50",
    "score_light_panel": "#ecf0f1",
    "score_dark_edge":   "#2980b9",
    "score_light_edge":  "#bdc3c7",
}

# Active themes — start both dark
t  = DARK_THEME   # control window
td = DARK_THEME   # match display

# =========================================================
# HELPERS
# =========================================================
def safe_float(text, default):
    """Parse text as float; return default on failure."""
    try:
        return float(text)
    except (ValueError, TypeError):
        return default


def ordinal(n):
    """Return ordinal string for any positive integer."""
    if 11 <= (n % 100) <= 13:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


audio_queue = queue.Queue(maxsize=5)

# =========================================================
# GAME STATE — single dict, no scattered globals
# =========================================================
freqs = np.fft.rfftfreq(BLOCK_SIZE, d=1 / SAMPLE_RATE)

state = {
    "round_number":           1,
    "mode":                   "READY",
    "dark_score":             0,
    "light_score":            0,
    "dark_abbr":              DEFAULT_DARK_ABBR,
    "light_abbr":             DEFAULT_LIGHT_ABBR,
    "time_remaining":         DEFAULT_GAME_MINUTES * 60.0,
    "end_time":               0.0,
    "last_whistle_time":      0.0,
    "pending_single_whistle": False,
    "previous_detected":      False,
    "prev_fft":               np.zeros(len(freqs)),
    "ultra_band":             np.where(
                                  (freqs >= ULTRA_MIN_FREQ) &
                                  (freqs <= ULTRA_MAX_FREQ)
                              )[0],
    "adaptive":               ADAPTIVE_THRESHOLD,
    "fixed_threshold":        FIXED_THRESHOLD_LEVEL,
    "dirty":                  True,
    "theme_ctrl":             "dark",
    "theme_display":          "dark",
    # --- whistle detection state ---
    "detection_armed":        True,   # True = ready to detect a new blow
    "last_trigger_time":      0.0,    # when the last blow was confirmed
        # --- penalties ---
    "dark_penalties": [],   # list of remaining seconds
    "light_penalties": [],
    # --- timeout ---
    "timeout_active": False,
    "timeout_team": None,        # "dark" or "light"
    "timeout_duration": 60.0,    # default 60 seconds
    "timeout_end_time": 0.0,
    "saved_mode": None,          # to restore after timeout
    "saved_time_remaining": 0.0,
    "last_penalty_update": time.time(),

}

# =========================================================
# AUDIO CALLBACK
# =========================================================
def audio_callback(indata, frames, time_info, status):
    try:
        audio_queue.put_nowait(indata[:, CHANNEL].copy())
    except queue.Full:
        pass

# =========================================================
# WINDOW 1 — FFT + CONTROLS
# =========================================================
plt.rcParams.update({
    "figure.facecolor":  t["bg"],
    "axes.facecolor":    t["panel"],
    "axes.edgecolor":    t["accent2"],
    "axes.labelcolor":   t["text"],
    "xtick.color":       t["subtext"],
    "ytick.color":       t["subtext"],
    "text.color":        t["text"],
    "grid.color":        t["grid"],
    "grid.linestyle":    "--",
    "grid.alpha":        0.4,
})

fig1, ax = plt.subplots(figsize=(14, 8))
plt.subplots_adjust(left=0.06, right=0.77, top=0.93, bottom=0.48)
fig1.canvas.manager.set_window_title("Ultrasonic Match Control")
fig1.patch.set_facecolor(t["bg"])

# FFT line + filled area for depth
fill_poly = ax.fill_between(freqs, np.zeros(len(freqs)), alpha=0.15, color=t["accent"])
line, = ax.plot(freqs, np.zeros(len(freqs)), color=t["accent"], linewidth=1.5, alpha=0.95)

ax.set_xlim(0, SAMPLE_RATE / 2)
ax.set_ylim(0, 3.0)
ax.set_title("Live Ultrasonic Spectrum", color=t["text"], fontsize=13, pad=10, fontweight="bold")
ax.set_xlabel("Frequency (Hz)", color=t["subtext"], fontsize=9)
ax.grid(True)

# Detection band
ax.axvspan(ULTRA_MIN_FREQ, ULTRA_MAX_FREQ, alpha=0.10, color=t["green"])
ax.axvline(ULTRA_MIN_FREQ, linestyle="--", color=t["green"], linewidth=1.0, alpha=0.7)
ax.axvline(ULTRA_MAX_FREQ, linestyle="--", color=t["green"], linewidth=1.0, alpha=0.7)
detection_zone_label = ax.text(
    (ULTRA_MIN_FREQ + ULTRA_MAX_FREQ) / 2, 0.96,
    "DETECTION ZONE",
    ha="center", va="top", fontsize=7, color=t["green"],
    alpha=0.8, transform=ax.get_xaxis_transform()
)

threshold_line = ax.axhline(0, linestyle=":", linewidth=1.5, color=t["accent"], alpha=0.7)

detect_text = ax.text(0.02, 0.93, "[*] ULTRASOUND: OFF",
                      transform=ax.transAxes, fontsize=12,
                      color=t["red"], fontweight="bold")

period_text = ax.text(0.02, 0.84, "STATUS: READY",
                      transform=ax.transAxes, fontsize=10, color=t["subtext"])

# -------- Helper: styled button --------
def make_btn(rect, label, color=None, text_color=None, fontsize=9):
    c = color if color is not None else t["btn_bg"]
    tc = text_color if text_color is not None else t["text"]
    bax = plt.axes(rect, facecolor=c)
    btn = Button(bax, label, color=c, hovercolor=t["accent"])
    btn.label.set_color(tc)
    btn.label.set_fontsize(fontsize)
    btn.label.set_fontweight("bold")
    return btn

def make_textbox(rect, label, initial):
    bax = plt.axes(rect, facecolor=t["panel"])
    tb = TextBox(bax, label, initial=initial,
                 color=t["panel"], hovercolor=t["btn_bg"])
    tb.label.set_color(t["subtext"])
    tb.label.set_fontsize(8)
    tb.text_disp.set_color(t["text"])
    return tb

def fig_label(x, y, text, size=7.5, color=None, bold=False):
    """Add a section header label directly on fig1 in figure coords."""
    c = color if color is not None else t["subtext"]
    fw = "bold" if bold else "normal"
    return fig1.text(x, y, text, fontsize=size, color=c,
                     fontweight=fw, va="bottom")

# -------- Right-panel background --------
right_bg = fig1.add_axes([0.785, 0.02, 0.20, 0.90], facecolor=t["panel"], zorder=0)
right_bg.set_xticks([])
right_bg.set_yticks([])
for sp in right_bg.spines.values():
    sp.set_edgecolor(t["accent2"])
    sp.set_linewidth(0.8)

# -------- Section headers --------
lbl_control  = fig_label(0.06,  0.455, "GAME CONTROL",  bold=True)
lbl_score    = fig_label(0.06,  0.355, "SCORE",         bold=True)
lbl_timing   = fig_label(0.06,  0.235, "TIMING",        bold=True)
lbl_teams    = fig_label(0.06,  0.145, "TEAMS",         bold=True)
lbl_settings = fig_label(0.792, 0.895, "SETTINGS",      bold=True)
lbl_theme    = fig_label(0.792, 0.635, "THEME",         bold=True)

# -------- Row 1: main control buttons --------
start_btn = make_btn([0.06, 0.375, 0.155, 0.075], "START",
                     color=t["accent2"], text_color=t["text"], fontsize=10)
pause_btn = make_btn([0.225, 0.375, 0.155, 0.075], "PAUSE", fontsize=10)
reset_btn = make_btn([0.39,  0.375, 0.155, 0.075], "RESET", fontsize=10)
next_btn  = make_btn([0.555, 0.375, 0.175, 0.075], "NEXT ROUND", fontsize=9)

# -------- Row 2: score buttons --------
# +1 buttons slightly brighter (accent2), -1 buttons dimmer (btn_bg)
dark_btn      = make_btn([0.06,  0.275, 0.135, 0.072], "DARK  +1",  color=t["accent2"])
dark_sub_btn  = make_btn([0.205, 0.275, 0.135, 0.072], "DARK  -1",  color=t["btn_bg"])
light_btn     = make_btn([0.395, 0.275, 0.135, 0.072], "LIGHT  +1", color=t["score_dark_edge"])
light_sub_btn = make_btn([0.54,  0.275, 0.135, 0.072], "LIGHT  -1", color=t["btn_bg"])

# -------- Row 3: penalty buttons --------
dark_pen2_btn = make_btn([0.06,  0.205, 0.135, 0.060], "DARK +2M", color=t["accent2"])
dark_pen5_btn = make_btn([0.205, 0.205, 0.135, 0.060], "DARK +5M", color=t["accent2"])

light_pen2_btn = make_btn([0.395, 0.205, 0.135, 0.060], "LIGHT +2M", color=t["score_dark_edge"])
light_pen5_btn = make_btn([0.54,  0.205, 0.135, 0.060], "LIGHT +5M", color=t["score_dark_edge"])

# -------- Row 4: timeouts --------
dark_timeout_btn  = make_btn([0.06,  0.13, 0.135, 0.055], "DARK TIMEOUT",  color=t["accent2"])
light_timeout_btn = make_btn([0.395, 0.13, 0.135, 0.055], "LIGHT TIMEOUT", color=t["score_dark_edge"])


# -------- Right panel: Adaptive + Settings --------
adaptive_btn = make_btn([0.795, 0.855, 0.165, 0.055], "Adaptive: ON", color=t["accent2"])

threshold_input_box = make_textbox([0.795, 0.795, 0.165, 0.048], "Threshold", str(FIXED_THRESHOLD_LEVEL))
ultra_min_box       = make_textbox([0.795, 0.735, 0.165, 0.048], "Min Hz",    str(ULTRA_MIN_FREQ))
ultra_max_box       = make_textbox([0.795, 0.675, 0.165, 0.048], "Max Hz",    str(ULTRA_MAX_FREQ))

# -------- Theme toggles --------
theme_btn         = make_btn([0.795, 0.595, 0.165, 0.052], "Ctrl: Light",    color=t["btn_bg"])
display_theme_btn = make_btn([0.795, 0.530, 0.165, 0.052], "Display: Light", color=t["btn_bg"])

# -------- Bottom TextBoxes --------
game_box = make_textbox([0.06,  0.155, 0.165, 0.062], "Game Min", str(DEFAULT_GAME_MINUTES))
half_box = make_textbox([0.245, 0.155, 0.165, 0.062], "Half Min", str(DEFAULT_HALFTIME_MINUTES))


dark_abbr_box  = make_textbox([0.06,  0.065, 0.155, 0.062], "Dark Team",  DEFAULT_DARK_ABBR)
light_abbr_box = make_textbox([0.235, 0.065, 0.155, 0.062], "Light Team", DEFAULT_LIGHT_ABBR)

# =========================================================
# WINDOW 2 — MATCH DISPLAY
# =========================================================
fig2 = plt.figure(figsize=(11, 7))
fig2.patch.set_facecolor(t["bg"])
fig2.canvas.manager.set_window_title("Match Display")

display_ax = fig2.add_axes([0, 0, 1, 1])
display_ax.set_facecolor(t["bg"])
display_ax.axis("off")

# Top bar (taller, two-layer for depth)
bar_shadow = mpatches.FancyBboxPatch((0.0, 0.895), 1.0, 0.105,
                               boxstyle="square,pad=0",
                               facecolor=t["accent"], edgecolor="none", alpha=0.25,
                               transform=display_ax.transAxes, clip_on=False)
bar = mpatches.FancyBboxPatch((0.0, 0.905), 1.0, 0.095,
                               boxstyle="square,pad=0",
                               facecolor=t["accent2"], edgecolor="none",
                               transform=display_ax.transAxes, clip_on=False)
display_ax.add_patch(bar_shadow)
display_ax.add_patch(bar)

round_text = display_ax.text(0.5, 0.952, "1st Round",
                             ha="center", va="center",
                             fontsize=60, color=t["text"], fontweight="bold",
                             transform=display_ax.transAxes)

# Timer section
timer_bg = mpatches.FancyBboxPatch((0.19, 0.55), 0.62, 0.32,
                                    boxstyle="round,pad=0.02",
                                    facecolor=t["panel"], edgecolor=t["accent2"],
                                    linewidth=1.5,
                                    transform=display_ax.transAxes, alpha=0.6)
display_ax.add_patch(timer_bg)

time_label = display_ax.text(0.5, 0.875, "TIME",
                             ha="center", va="center",
                             fontsize=9, color=t["subtext"],
                             fontweight="bold", transform=display_ax.transAxes)

timer_text = display_ax.text(0.5, 0.68, "00:00",
                             ha="center", va="center",
                             fontsize=300, color=t["text"], fontweight="bold",
                             transform=display_ax.transAxes,
                             fontfamily="monospace")

# Score panels
dark_panel = mpatches.FancyBboxPatch((0.10, 0.10), 0.30, 0.30,
                                      boxstyle="round,pad=0.02",
                                      facecolor=t["score_dark_panel"],
                                      edgecolor=t["score_dark_edge"], linewidth=2,
                                      transform=display_ax.transAxes)
light_panel = mpatches.FancyBboxPatch((0.60, 0.10), 0.30, 0.30,
                                       boxstyle="round,pad=0.02",
                                       facecolor=t["score_light_panel"],
                                       edgecolor=t["score_light_edge"], linewidth=2,
                                       transform=display_ax.transAxes)
display_ax.add_patch(dark_panel)
display_ax.add_patch(light_panel)

# Team name labels inside panels (top)
dark_abbr_text = display_ax.text(0.24, 0.35, DEFAULT_DARK_ABBR,
                                  ha="center", va="center",
                                  fontsize=20, color=t["text"], fontweight="bold",
                                  transform=display_ax.transAxes)
light_abbr_text = display_ax.text(0.76, 0.35, DEFAULT_LIGHT_ABBR,
                                   ha="center", va="center",
                                   fontsize=20, color=t["text"], fontweight="bold",
                                   transform=display_ax.transAxes)

# Separator lines inside panels
dark_sep  = display_ax.axhline(0, color=t["score_dark_edge"],  linewidth=0.8, alpha=0.5)
light_sep = display_ax.axhline(0, color=t["score_light_edge"], linewidth=0.8, alpha=0.5)
# (positioned via transform in apply_display_theme; set initial data coords)
dark_sep.set_data([0.05, 0.44], [0.45, 0.45])
light_sep.set_data([0.57, 0.96], [0.45, 0.45])
dark_sep.set_transform(display_ax.transAxes)
light_sep.set_transform(display_ax.transAxes)

# Score micro-labels
dark_score_label  = display_ax.text(0.24, 0.43, "SCORE",
                                     ha="center", va="center",
                                     fontsize=7, color=t["subtext"],
                                     fontweight="bold", transform=display_ax.transAxes)
light_score_label = display_ax.text(0.76, 0.43, "SCORE",
                                     ha="center", va="center",
                                     fontsize=7, color=t["subtext"],
                                     fontweight="bold", transform=display_ax.transAxes)

# Score numbers
dark_score_text = display_ax.text(0.24, 0.2, "0",
                                   ha="center", va="center",
                                   fontsize=180, color=t["text"], fontweight="bold",
                                   transform=display_ax.transAxes)
light_score_text = display_ax.text(0.76, 0.2, "0",
                                    ha="center", va="center",
                                    fontsize=180, color=t["text"], fontweight="bold",
                                    transform=display_ax.transAxes)

dash_text = display_ax.text(0.5, 0.295, "VS",
                            ha="center", va="center",
                            fontsize=18, color=t["subtext"], fontweight="bold",
                            transform=display_ax.transAxes)

# Status badge (pill at bottom center)
status_bg = mpatches.FancyBboxPatch((0.43, 0.025), 0.14, 0.04,
                                     boxstyle="round,pad=0.01",
                                     facecolor=t["btn_bg"], edgecolor=t["accent2"],
                                     linewidth=1.2,
                                     transform=display_ax.transAxes)
display_ax.add_patch(status_bg)
status_text = display_ax.text(0.5, 0.04, "READY",
                              ha="center", va="center",
                              fontsize=20, color=t["subtext"], fontweight="bold",
                              transform=display_ax.transAxes)
# -------- Penalty displays --------
dark_penalty_texts = [
    display_ax.text(0.08, 0.83 - i*0.12, "",
        ha="center", va="center",
        fontsize=90, color=t["red"],
        fontweight="bold",
        transform=display_ax.transAxes)
    for i in range(3)
]

light_penalty_texts = [
    display_ax.text(0.92, 0.83 - i*0.12, "",
        ha="center", va="center",
        fontsize=90, color=t["red"],
        fontweight="bold",
        transform=display_ax.transAxes)
    for i in range(3)
]


plt.show(block=False)

# =========================================================
# DISPLAY UPDATE
# =========================================================
def update_display():
    s = state
    th = DARK_THEME if s["theme_display"] == "dark" else LIGHT_THEME
    if s["mode"] == "HALFTIME":
        round_text.set_text("HALFTIME")
    else:
        round_text.set_text(f"{ordinal(s['round_number'])} Round".upper())

    if s["timeout_active"]:
        remaining = max(s["timeout_end_time"] - time.time(), 0)
        mins = int(remaining // 60)
        secs = int(remaining % 60)
        timer_text.set_text(f"{mins:02d}:{secs:02d}")
        round_text.set_text(f"{s['timeout_team'].upper()} TIMEOUT")
    else:
        mins = int(s["time_remaining"] // 60)
        secs = int(max(s["time_remaining"], 0) % 60)
        timer_text.set_text(f"{mins:02d}:{secs:02d}")

    dark_score_text.set_text(str(s["dark_score"]))
    light_score_text.set_text(str(s["light_score"]))

    dark_abbr_text.set_text(s["dark_abbr"].upper())
    light_abbr_text.set_text(s["light_abbr"].upper())

    if s["mode"] == "GAME":
        status_text.set_text("LIVE")
        status_text.set_color(th["green"])
        status_bg.set_edgecolor(th["green"])
    elif s["mode"] == "HALFTIME":
        status_text.set_text("HALFTIME")
        status_text.set_color(th["accent"])
        status_bg.set_edgecolor(th["accent"])
    elif s["mode"] == "PAUSED":
        status_text.set_text("PAUSED")
        status_text.set_color(th["subtext"])
        status_bg.set_edgecolor(th["accent2"])
    else:
        status_text.set_text(s["mode"])
        status_text.set_color(th["subtext"])
        status_bg.set_edgecolor(th["accent2"])

    # Keep period_text on control window in sync
    period_text.set_text(f"STATUS: {s['mode']}")

    # ---- penalties ----
    def fmt(sec):
        m = int(sec // 60)
        s = int(sec % 60)
        return f"{m}:{s:02d}"

    for i in range(3):
        if i < len(s["dark_penalties"]):
            dark_penalty_texts[i].set_text(fmt(s["dark_penalties"][i]))
        else:
            dark_penalty_texts[i].set_text("")

        if i < len(s["light_penalties"]):
            light_penalty_texts[i].set_text(fmt(s["light_penalties"][i]))
        else:
            light_penalty_texts[i].set_text("")


    fig2.canvas.draw()
    fig2.canvas.flush_events()
    s["dirty"] = False

# =========================================================
# THEME APPLY
# =========================================================
def apply_ctrl_theme():
    """Repaint the control/settings window (fig1) only."""
    global t
    t = DARK_THEME if state["theme_ctrl"] == "dark" else LIGHT_THEME

    fig1.patch.set_facecolor(t["bg"])
    ax.set_facecolor(t["panel"])

    for spine in ax.spines.values():
        spine.set_edgecolor(t["accent2"])
    ax.tick_params(colors=t["subtext"])
    ax.xaxis.label.set_color(t["subtext"])
    ax.title.set_color(t["text"])

    line.set_color(t["accent"])
    threshold_line.set_color(t["accent"])
    detect_text.set_color(t["red"] if "OFF" in detect_text.get_text() else t["green"])
    period_text.set_color(t["subtext"])
    detection_zone_label.set_color(t["green"])

    # Right-panel background
    right_bg.set_facecolor(t["panel"])
    for sp in right_bg.spines.values():
        sp.set_edgecolor(t["accent2"])

    # Section labels
    for lbl in [lbl_control, lbl_score, lbl_timing, lbl_teams, lbl_settings, lbl_theme]:
        lbl.set_color(t["subtext"])

    for btn, clr in [
        (start_btn,         t["accent2"]),
        (pause_btn,         t["btn_bg"]),
        (reset_btn,         t["btn_bg"]),
        (next_btn,          t["btn_bg"]),
        (dark_btn,          t["accent2"]),
        (dark_sub_btn,      t["btn_bg"]),
        (light_btn,         t["score_dark_edge"]),
        (light_sub_btn,     t["btn_bg"]),
        (adaptive_btn,      t["accent2"]),
        (theme_btn,         t["btn_bg"]),
        (display_theme_btn, t["btn_bg"]),
    ]:
        btn.ax.set_facecolor(clr)
        btn.color = clr
        btn.hovercolor = t["accent"]
        btn.label.set_color(t["text"])

    for tb in [threshold_input_box, ultra_min_box, ultra_max_box,
               game_box, half_box, dark_abbr_box, light_abbr_box]:
        tb.ax.set_facecolor(t["panel"])
        tb.color = t["panel"]
        tb.hovercolor = t["btn_bg"]
        tb.label.set_color(t["subtext"])
        tb.text_disp.set_color(t["text"])

    state["dirty"] = True


def apply_display_theme():
    """Repaint the match display window (fig2) only."""
    global td
    td = DARK_THEME if state["theme_display"] == "dark" else LIGHT_THEME

    fig2.patch.set_facecolor(td["bg"])
    display_ax.set_facecolor(td["bg"])

    # Top bar
    bar.set_facecolor(td["accent2"])
    bar_shadow.set_facecolor(td["accent"])

    # Timer area
    timer_bg.set_facecolor(td["panel"])
    timer_bg.set_edgecolor(td["accent2"])
    time_label.set_color(td["subtext"])
    timer_text.set_color(td["text"])
    round_text.set_color(td["text"])

    # Score panels
    dark_panel.set_facecolor(td["score_dark_panel"])
    dark_panel.set_edgecolor(td["score_dark_edge"])
    light_panel.set_facecolor(td["score_light_panel"])
    light_panel.set_edgecolor(td["score_light_edge"])

    # Separators
    dark_sep.set_color(td["score_dark_edge"])
    light_sep.set_color(td["score_light_edge"])

    # Score text
    for txt in [dark_score_text, light_score_text, dark_abbr_text, light_abbr_text]:
        txt.set_color(td["text"])
    for txt in [dash_text, dark_score_label, light_score_label]:
        txt.set_color(td["subtext"])

    # Status badge
    status_bg.set_facecolor(td["btn_bg"])
    status_bg.set_edgecolor(td["accent2"])
    status_text.set_color(td["subtext"])

    state["dirty"] = True


def toggle_ctrl_theme(event):
    state["theme_ctrl"] = "light" if state["theme_ctrl"] == "dark" else "dark"
    theme_btn.label.set_text(
        "Ctrl: Dark" if state["theme_ctrl"] == "light" else "Ctrl: Light"
    )
    apply_ctrl_theme()


def toggle_display_theme(event):
    state["theme_display"] = "light" if state["theme_display"] == "dark" else "dark"
    display_theme_btn.label.set_text(
        "Display: Dark" if state["theme_display"] == "light" else "Display: Light"
    )
    apply_display_theme()


# =========================================================
# BUTTON / INPUT ACTIONS
# =========================================================
def toggle_adaptive(event):
    state["adaptive"] = not state["adaptive"]
    adaptive_btn.label.set_text(
        "Adaptive: ON" if state["adaptive"] else "Adaptive: OFF"
    )

def start(event=None):
    if state["mode"] in ("READY", "PAUSED"):
        state["mode"] = "GAME"
        state["end_time"] = time.time() + state["time_remaining"]
    state["dirty"] = True

def pause(event=None):
    if state["mode"] == "GAME":
        state["time_remaining"] = state["end_time"] - time.time()
        state["mode"] = "PAUSED"
    state["dirty"] = True

def reset(event=None):
    state["round_number"]   = 1
    state["dark_score"]     = 0
    state["light_score"]    = 0
    state["mode"]           = "READY"
    state["time_remaining"] = safe_float(game_box.text, DEFAULT_GAME_MINUTES) * 60
    state["dirty"] = True
    state["dark_penalties"].clear()
    state["light_penalties"].clear()


def next_round(event=None):
    if state["round_number"] < MAX_ROUNDS:
        state["round_number"] += 1
        state["mode"] = "READY"
        state["time_remaining"] = safe_float(game_box.text, DEFAULT_GAME_MINUTES) * 60
    state["dirty"] = True

def dark_goal(event):
    state["dark_score"] += 1
    state["dirty"] = True

def dark_goal_sub(event):
    state["dark_score"] = max(0, state["dark_score"] - 1)
    state["dirty"] = True

def light_goal(event):
    state["light_score"] += 1
    state["dirty"] = True

def light_goal_sub(event):
    state["light_score"] = max(0, state["light_score"] - 1)
    state["dirty"] = True

def update_threshold(text):
    val = safe_float(text, None)
    if val is not None:
        state["fixed_threshold"] = val

def update_dark_abbr(text):
    state["dark_abbr"] = text.strip()
    state["dirty"] = True

def update_light_abbr(text):
    state["light_abbr"] = text.strip()
    state["dirty"] = True

def update_ultra_min(text):
    val = safe_float(text, None)
    if val is not None:
        state["ultra_band"] = np.where(
            (freqs >= val) & (freqs <= safe_float(ultra_max_box.text, ULTRA_MAX_FREQ))
        )[0]

def update_ultra_max(text):
    val = safe_float(text, None)
    if val is not None:
        state["ultra_band"] = np.where(
            (freqs >= safe_float(ultra_min_box.text, ULTRA_MIN_FREQ)) & (freqs <= val)
        )[0]
# =========================================================
# PENALTIES
# =========================================================
MAX_PENALTIES = 3

def add_penalty(team, minutes):
    key = "dark_penalties" if team == "dark" else "light_penalties"
    if len(state[key]) < MAX_PENALTIES:
        state[key].append(minutes * 60.0)
        state["dirty"] = True

def dark_pen2(event): add_penalty("dark", 2)
def dark_pen5(event): add_penalty("dark", 5)
def light_pen2(event): add_penalty("light", 2)
def light_pen5(event): add_penalty("light", 5)

# =========================================================
# TIMEOUTS
# =========================================================

TIMEOUT_SECONDS = 60  # change to 30 if needed

def start_timeout(team):
    if state["timeout_active"]:
        return  # ignore if already running

    if state["mode"] not in ("GAME", "PAUSED"):
        return  # only allow during active game

    state["timeout_active"] = True
    state["timeout_team"] = team
    state["timeout_duration"] = TIMEOUT_SECONDS
    state["timeout_end_time"] = time.time() + TIMEOUT_SECONDS

    # Save current game state
    state["saved_mode"] = state["mode"]
    state["saved_time_remaining"] = (
        state["end_time"] - time.time()
        if state["mode"] == "GAME"
        else state["time_remaining"]
    )

    state["mode"] = "TIMEOUT"
    state["dirty"] = True


def end_timeout():
    state["timeout_active"] = False

    # Restore previous state
    state["mode"] = state["saved_mode"]
    state["time_remaining"] = state["saved_time_remaining"]

    if state["mode"] == "GAME":
        state["end_time"] = time.time() + state["time_remaining"]

    state["dirty"] = True

# =========================================================
# CONNECT BUTTONS / INPUTS
# =========================================================
start_btn.on_clicked(start)
pause_btn.on_clicked(pause)
reset_btn.on_clicked(reset)
next_btn.on_clicked(next_round)
dark_btn.on_clicked(dark_goal)
dark_sub_btn.on_clicked(dark_goal_sub)
light_btn.on_clicked(light_goal)
light_sub_btn.on_clicked(light_goal_sub)
adaptive_btn.on_clicked(toggle_adaptive)
theme_btn.on_clicked(toggle_ctrl_theme)
display_theme_btn.on_clicked(toggle_display_theme)
threshold_input_box.on_submit(update_threshold)
dark_abbr_box.on_submit(update_dark_abbr)
light_abbr_box.on_submit(update_light_abbr)
ultra_min_box.on_submit(update_ultra_min)
ultra_max_box.on_submit(update_ultra_max)
dark_pen2_btn.on_clicked(dark_pen2)
dark_pen5_btn.on_clicked(dark_pen5)
light_pen2_btn.on_clicked(light_pen2)
light_pen5_btn.on_clicked(light_pen5)
dark_timeout_btn.on_clicked(lambda e: start_timeout("dark"))
light_timeout_btn.on_clicked(lambda e: start_timeout("light"))


update_display()

# =========================================================
# MAIN LOOP
# =========================================================
try:
    with sd.InputStream(device=DEVICE_INDEX,
                        channels=1,
                        samplerate=SAMPLE_RATE,
                        blocksize=BLOCK_SIZE,
                        callback=audio_callback):

        while plt.fignum_exists(fig1.number) and plt.fignum_exists(fig2.number):

            if not audio_queue.empty():
                audio = audio_queue.get()

                fft = np.abs(np.fft.rfft(audio))
                fft = SMOOTHING * state["prev_fft"] + (1 - SMOOTHING) * fft
                state["prev_fft"] = fft
                line.set_ydata(fft)
                # Update filled area under FFT line (remove previous fill, add new)
                if state.get("fft_fill") is not None:
                    try:
                        state["fft_fill"].remove()
                    except Exception:
                        pass
                state["fft_fill"] = ax.fill_between(freqs, fft, alpha=0.15, color=t["accent"])

                band_fft   = fft[state["ultra_band"]]
                mean_fft   = np.mean(fft)
                peak_ultra = np.max(band_fft) if len(band_fft) > 0 else 0.0

                if state["adaptive"]:
                    threshold_value = DETECTION_RATIO_THRESHOLD * mean_fft
                else:
                    threshold_value = state["fixed_threshold"]

                detected = peak_ultra > threshold_value

                threshold_line.set_ydata([threshold_value, threshold_value])
                detect_text.set_text(
                    "[*] ULTRASOUND: DETECTED" if detected else "[*] ULTRASOUND: OFF")
                detect_text.set_color(t["green"] if detected else t["red"])

                now = time.time()

                # --- Hysteresis re-arm logic ---
                # After a detection, the detector is disarmed.
                # It re-arms only when:
                #   (a) enough time has passed (WHISTLE_COOLDOWN), AND
                #   (b) the signal has dropped below hysteresis level
                hysteresis_level = threshold_value * HYSTERESIS_RATIO
                cooldown_elapsed = (now - state["last_trigger_time"]) > WHISTLE_COOLDOWN

                if not state["detection_armed"]:
                    if cooldown_elapsed and peak_ultra < hysteresis_level:
                        state["detection_armed"] = True

                # --- Rising-edge trigger (only when armed) ---
                if state["detection_armed"] and detected:
                    state["detection_armed"] = False
                    state["last_trigger_time"] = now

                    if (state["pending_single_whistle"] and
                            (now - state["last_whistle_time"]) < DOUBLE_WHISTLE_WINDOW):
                        # Second blow within window — double whistle confirmed
                        pause()
                        state["pending_single_whistle"] = False
                    else:
                        # First blow — start waiting for a second
                        state["pending_single_whistle"] = True
                    state["last_whistle_time"] = now

                # --- Single whistle timeout → start game ---
                if (state["pending_single_whistle"] and
                        (time.time() - state["last_whistle_time"]) > DOUBLE_WHISTLE_WINDOW):
                    start()
                    state["pending_single_whistle"] = False
                # ---- Timeout countdown ----
            if state["timeout_active"]:
                if time.time() >= state["timeout_end_time"]:
                    end_timeout()
                state["dirty"] = True


            # ---- Timer tick ----
            if state["mode"] in ("GAME", "HALFTIME") and not state["timeout_active"]:
                            # ---- penalty countdown ----
                if state["mode"] == "GAME":
                    current_time = time.time()
                    elapsed = current_time - state.get("last_penalty_update", current_time)
                    state["last_penalty_update"] = current_time

                    for key in ("dark_penalties", "light_penalties"):
                        updated = []
                        for p in state[key]:
                            p -= elapsed
                            if p > 0:
                                updated.append(p)
                        state[key] = updated

                state["time_remaining"] = state["end_time"] - time.time()
                state["dirty"] = True

                if state["time_remaining"] <= 0:
                    if state["mode"] == "GAME":
                        state["mode"] = "HALFTIME"
                        state["time_remaining"] = safe_float(
                            half_box.text, DEFAULT_HALFTIME_MINUTES) * 60
                        state["end_time"] = time.time() + state["time_remaining"]
                    elif state["mode"] == "HALFTIME":
                        state["mode"] = "READY"
                        if state["round_number"] < MAX_ROUNDS:
                            state["round_number"] += 1
                        state["time_remaining"] = safe_float(
                            game_box.text, DEFAULT_GAME_MINUTES) * 60
                    state["dirty"] = True

            # ---- Only redraw when something changed ----
            if state["dirty"]:
                update_display()

            fig1.canvas.draw()
            fig1.canvas.flush_events()
            fig2.canvas.flush_events()

except KeyboardInterrupt:
    print("\nExiting.")
