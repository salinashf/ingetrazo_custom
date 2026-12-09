# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Marco Sumari Tellez and IngeTrazo contributors.
"""Gamepad navigation — the device-free half.

A gamepad has two sticks and two analog triggers; this module turns one
reading of them into a camera move, exactly as :mod:`core.ndof` does for a
SpaceMouse. The drivers that deliver the readings live in
``views/gamepad_input.py`` (XInput on Windows, SDL2 through pygame
elsewhere or for DirectInput mode).

The default mapping follows the same «you hold the model» convention as the
3D mouse, so both devices feel alike:

* left stick right/left   → the model swings right/left (orbit);
* left stick up/down      → the eye rises/falls over the model (orbit);
* right stick right/left  → the model slides right/left (pan);
* right stick up/down     → the model slides up/down (pan);
* RT                      → zoom in; LT → zoom out;
* D-pad                   → pan steps (move the model), repeated while
  it is held — a fine nudge beside the sticks.

Every axis and every button is configurable (Preferences ▸ Gamepad), and the
whole map is stored in QSettings by :mod:`views.gamepad_input`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from core.ndof import shape

#: Which driver reads the pad (Preferences ▸ Gamepad):
#: ``auto`` prefers the platform's native path (XInput on Windows), ``xinput``
#: and ``sdl`` force one.
BACKENDS = ("auto", "xinput", "sdl")

#: The physical analog axes, in the order the settings table shows them.
AXES = ("left_x", "left_y", "right_x", "right_y",
        "left_trigger", "right_trigger")

#: What an axis may drive. The same vocabulary as the 3D mouse, plus the
#: two triggers sharing ``zoom`` (one pushes, the other pulls).
AXIS_ACTIONS = ("orbit_x", "orbit_y", "pan_x", "pan_y", "zoom", "orbit_z",
                "disabled")

#: The default: sticks move the view, triggers zoom.
DEFAULT_MAPPING = {
    "left_x": "orbit_x",
    "left_y": "orbit_y",
    "right_x": "pan_x",
    "right_y": "pan_y",
    # LT pulls out of the screen, RT pushes into it; the inversion below
    # turns the left trigger's 0…1 into 0…-1 so the two add up as one axis.
    "left_trigger": "zoom",
    "right_trigger": "zoom",
}
DEFAULT_INVERSION = {axis: axis == "left_trigger" for axis in AXES}

#: The buttons every pad in the settings table can be mapped from, in the
#: canonical order the backends normalise to (SDL's game-controller order).
BUTTONS = ("dpad_up", "dpad_down", "dpad_left", "dpad_right" ,"a", "b", "x", "y", "lb", "rb", "back", "start",
           "left_stick", "right_stick"
           )

#: What a button may do. The camera actions are carried out by the window
#: (``views/main_window.py``), which knows the standard views and Zoom
#: Extents; this module only says which name means what.
BUTTON_ACTIONS = ("none", "fit", "top", "bottom", "front", "back", "left",
                  "right", "iso", "projection", "two_point", "zoom_in",
                  "zoom_out", "pan_left", "pan_right", "pan_up", "pan_down",
                  "turn_left", "turn_right", "tilt_up", "tilt_down",
                  "roll_left", "roll_right")

#: A useful default: A frames the model, B swaps perspective, X and Y give
#: the two views a modeller reaches for, LB and RB the other two. The D-pad
#: nudges the model in steps (held, it repeats in the window), so it does
#: what the sticks do NOT: it is the fine placement beside them.
DEFAULT_BUTTON_ACTIONS = {
    "a": "fit",
    "b": "projection",
    "x": "top",
    "y": "iso",
    "lb": "front",
    "rb": "right",
    "dpad_left": "pan_left",
    "dpad_right": "pan_right",
    "dpad_up": "pan_up",
    "dpad_down": "pan_down",
}

#: Full-deflection speeds, at sensitivity 1 — the 3D mouse's own, so a stick
#: and a cap move the camera at the same pace.
ORBIT_RAD_PER_S = 2.0          # about 115°/s
PAN_VIEWS_PER_S = 1.0          # one viewport height per second
ZOOM_STEPS_PER_S = 8.0         # eight wheel notches per second

#: Readings older than this (a pad that stopped reporting, a machine that
#: stalled) move the camera as if only this much time had passed.
MAX_DT = 0.1


def default_axis_mapping():
    return DEFAULT_MAPPING.copy()


def default_axis_inversion():
    return DEFAULT_INVERSION.copy()


def default_axis_sensitivity():
    return {axis: 1.0 for axis in AXES}


def default_button_actions():
    return DEFAULT_BUTTON_ACTIONS.copy()


@dataclass
class GamepadSample:
    """One reading of the pad, in the user's frame.

    ``left_x``, ``left_y``, ``right_x`` and ``right_y`` run in
    [−1, 1] with right and up positive; both triggers run 0…1 at rest…full.
    """

    left_x: float = 0.0
    left_y: float = 0.0
    right_x: float = 0.0
    right_y: float = 0.0
    left_trigger: float = 0.0
    right_trigger: float = 0.0

    def is_idle(self) -> bool:
        return not any((self.left_x, self.left_y, self.right_x,
                        self.right_y, self.left_trigger, self.right_trigger))


@dataclass
class GamepadSettings:
    """What the Gamepad page of the preferences holds."""

    enabled: bool = True
    backend: str = "auto"          # auto / xinput / sdl
    sensitivity: float = 1.0       # 0.25 … 4
    deadzone: float = 0.12         # sticks do not rest at zero
    axis_mapping: dict = field(default_factory=default_axis_mapping)
    axis_inversion: dict = field(default_factory=default_axis_inversion)
    axis_sensitivity: dict = field(default_factory=default_axis_sensitivity)
    button_actions: dict = field(default_factory=default_button_actions)


#: Button actions that move the camera one step per press — the window
#: repeats them while the button is held.
STEP_ACTIONS = ("zoom_in", "zoom_out", "pan_left", "pan_right", "pan_up",
                "pan_down", "turn_left", "turn_right", "tilt_up",
                "tilt_down", "roll_left", "roll_right")

#: One press of a pan button slides the model by this much of the viewport
#: height; one orbit step turns or tilts 15° (a comfortable mouse drag);
#: one zoom press is three wheel notches.
PAN_STEP = 0.05
ORBIT_STEP_DEG = 15.0
ZOOM_STEP = 3.0


def apply_button_step(camera, action: str, viewport_h: int) -> bool:
    """Carry out one step action on *camera*; True when it moved.

    The window calls this for a button press (and again on every repeat
    while it is held), so the numbers above have one home and can be
    checked without a window.
    """
    if action not in STEP_ACTIONS:
        return False
    h = max(int(viewport_h), 1)
    if action == "zoom_in":
        camera.zoom(ZOOM_STEP)
        return True
    if action == "zoom_out":
        camera.zoom(-ZOOM_STEP)
        return True
    if action in ("pan_left", "pan_right", "pan_up", "pan_down"):
        step = h * PAN_STEP
        dx = -step if action == "pan_left" else step if action == "pan_right" \
            else 0.0
        # camera.pan grabs the model: +dy carries it DOWN, so "up" is −dy.
        dy = -step if action == "pan_up" else step if action == "pan_down" \
            else 0.0
        camera.pan(dx, dy, h)
        return True
    # Orbit steps: camera.orbit takes pixels at π radians per view height.
    step = h * math.radians(ORBIT_STEP_DEG) / math.pi
    if action == "turn_left":
        camera.orbit(-step, 0.0, h)
    elif action == "turn_right":
        camera.orbit(step, 0.0, h)
    elif action == "tilt_up":
        camera.orbit(0.0, step, h)
    elif action == "tilt_down":
        camera.orbit(0.0, -step, h)
    elif action in ("roll_left", "roll_right"):
        roll = getattr(camera, "roll", None)
        if roll is not None:
            sign = 1.0 if action == "roll_right" else -1.0
            roll(sign * math.radians(ORBIT_STEP_DEG))
    return True


def mapped_movements(sample: GamepadSample,
                     settings: GamepadSettings) -> dict:
    """Six camera actions from six physical axes; duplicates add up.

    Each axis goes through the dead zone and the fine-control curve
    (:func:`core.ndof.shape`), then its own inversion and speed, so a user
    can make one stick gentler without touching the other.
    """
    outputs = {action: 0.0 for action in AXIS_ACTIONS if action != "disabled"}
    for axis in AXES:
        action = settings.axis_mapping.get(axis,
                                           DEFAULT_MAPPING.get(axis, "disabled"))
        if action not in outputs:
            continue
        value = shape(getattr(sample, axis, 0.0), settings.deadzone)
        if settings.axis_inversion.get(axis, False):
            value = -value
        value *= settings.axis_sensitivity.get(axis, 1.0)
        outputs[action] += value
    return {key: max(-1.0, min(1.0, value))
            for key, value in outputs.items()}


def apply_gamepad(camera, sample: GamepadSample, dt: float, viewport_h: int,
                  settings: GamepadSettings | None = None) -> bool:
    """Move *camera* (an :class:`core.camera.OrbitCamera`) by one reading
    held for *dt* seconds. Returns True when the camera changed.

    Signs are the 3D mouse's, checked against the model's place on screen:
    a stick pushed right carries the model right, one pushed up lifts the
    eye over it, and the right trigger closes in.
    """
    st = settings or GamepadSettings()
    if not st.enabled or not isinstance(sample, GamepadSample):
        return False
    dt = max(0.0, min(float(dt), MAX_DT))
    if dt <= 0.0:
        return False
    k = st.sensitivity * dt
    h = max(int(viewport_h), 1)
    movements = mapped_movements(sample, st)
    right, up = movements["pan_x"], movements["pan_y"]
    zoom = movements["zoom"]
    orbit_x, orbit_y = movements["orbit_x"], movements["orbit_y"]
    orbit_z = movements["orbit_z"]
    moved = False
    if right or up:
        # camera.pan GRABS the model: +dx carries it right and +dy (screen
        # down) carries it down — so a stick pushed up is −dy.
        px = PAN_VIEWS_PER_S * h * k
        camera.pan(right * px, -up * px, h)
        moved = True
    if zoom:
        # camera.zoom: positive steps come closer, negative back away.
        camera.zoom(zoom * ZOOM_STEPS_PER_S * k)
        moved = True
    if orbit_x or orbit_y:
        # camera.orbit takes pixels at π radians per viewport height and,
        # like a drag, grabs the model: +dx swings it right, +dy tips its
        # top toward you (the eye rises over it).
        px = ORBIT_RAD_PER_S * k * h / math.pi
        camera.orbit(orbit_x * px, orbit_y * px, h)
        moved = True
    if orbit_z:
        # Orbit Z rolls the picture about the sight line (the 3D mouse's
        # «Roll», Camera ▸ Camera Settings ▸ Roll), as an angle in radians.
        roll = getattr(camera, "roll", None)
        if roll is not None:
            roll(orbit_z * ORBIT_RAD_PER_S * k)
            moved = True
    return moved
