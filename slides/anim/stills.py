"""Vector stills of the animations: the last frame of each section of tasks.py, as SVG.

Run from slides/anim/: python stills.py OUT_DIR Shuffle TimeScales BikesToEEG.
Files are named like the sections of ``manim --save_sections``: <Scene>_<index>_<name>.svg.
Animations are skipped, and each frame that manim would draw on its pixel buffer is drawn on an SVG surface.
"""
import re
import sys
from pathlib import Path

import cairo
from manim import Scene, config
from manim.utils.color import ManimColor

import tasks

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
config.save_last_frame, config.write_to_movie, config.disable_caching = True, False, True


def dump(scene, path):
    """Draw the current mobjects of ``scene`` on an SVG surface, with the camera's pixel transform."""
    camera = scene.renderer.camera
    matrix = type(camera).get_cairo_context(camera, camera.pixel_array).get_matrix()
    surface = cairo.SVGSurface(str(path), camera.pixel_width, camera.pixel_height)
    ctx = cairo.Context(surface)
    ctx.set_source_rgb(*ManimColor(config.background_color).to_rgb()[::-1])
    ctx.paint()
    ctx.set_matrix(matrix)
    camera.get_cairo_context = lambda pixel_array: ctx
    try:
        camera.capture_mobjects(scene.mobjects)
    finally:
        del camera.get_cairo_context
    surface.finish()
    # manim draws on a BGRA buffer, so its colours reach cairo with red and blue swapped
    svg = re.sub(r"rgb\(([^,]+), ([^,]+), ([^)]+)\)", r"rgb(\3, \2, \1)", path.read_text())
    path.write_text(svg)


def next_section(self, name="unnamed", **kwargs):
    # The section that ends now gets its still; the one manim opens before the first call has none
    if getattr(self, "_still_names", None) is not None:
        dump(self, out / f"{type(self).__name__}_{len(self._still_names) - 1:04d}_{self._still_names[-1]}.svg")
    else:
        self._still_names = []
    self._still_names.append(name)
    original_next_section(self, name, **kwargs)


def tear_down(self):
    dump(self, out / f"{type(self).__name__}_{len(self._still_names) - 1:04d}_{self._still_names[-1]}.svg")
    original_tear_down(self)


original_next_section, original_tear_down = Scene.next_section, Scene.tear_down
Scene.next_section, Scene.tear_down = next_section, tear_down
for name in sys.argv[2:]:
    getattr(tasks, name)().render()
