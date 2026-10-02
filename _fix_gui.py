"""Fail clearly when OpenCV cannot open a window.

opencv-python-headless deliberately omits imshow, and it is the right build for a
headless Pi - the alternative drags in the whole Mesa/LLVM/Vulkan stack for a
window nothing can display. But the omission is silent until the moment a preview
is asked for, and then it surfaces as `AttributeError: module 'cv2' has no
attribute 'imshow'` in the middle of the capture loop, which reads like a bug in
the code rather than a property of the build.

This makes it a sentence in plain English at the point of use.
"""

import pathlib
import sys

# --------------------------------------------------------------------------- #
# 1. a shared helper
# --------------------------------------------------------------------------- #
path = pathlib.Path("soundvision/camera/capture.py")
text = path.read_text(encoding="utf-8")

# Put it next to the other cv2 helpers, before the backend table.
anchor = "_BACKEND_PREFERENCE"
if anchor not in text:
    print("capture.py anchor missing")
    sys.exit(1)

helper = '''def gui_available(cv2_module) -> bool:
    """Whether this OpenCV build can actually open a window.

    The headless wheels leave imshow out entirely, which is a build property, not
    a fault. Checking for it here means callers can say so instead of raising an
    AttributeError from inside a render loop.
    """
    return hasattr(cv2_module, "imshow") and hasattr(cv2_module, "waitKey")


GUI_UNAVAILABLE_MESSAGE = (
    "This OpenCV build cannot open windows (opencv-python-headless).\\n"
    "  The camera preview and the control panel need the GUI build.\\n"
    "  Everything else works headless: use --no-ui, --no-show, or save frames\\n"
    "  with tools/grab_frames.py."
)


'''
text = text.replace(anchor, helper + anchor, 1)
path.write_text(text, encoding="utf-8", newline="\n")
print("  capture.py: gui_available + message")

# --------------------------------------------------------------------------- #
# 2. runtime.py - the debug window
# --------------------------------------------------------------------------- #
path = pathlib.Path("soundvision/runtime.py")
text = path.read_text(encoding="utf-8")
old = "            if show:\n                _show_debug_window(pipeline, cv2_module())"
new = """            if show:
                cv2 = cv2_module()
                if not gui_available(cv2):
                    # Say so once, then stop asking - the run continues fine.
                    print()
                    print(GUI_UNAVAILABLE_MESSAGE)
                    print()
                    show = False
                else:
                    _show_debug_window(pipeline, cv2)"""
if old not in text:
    print("runtime.py anchor missing")
    sys.exit(1)
text = text.replace(old, new, 1)
text = text.replace("from .camera.capture import", "from .camera.capture import gui_available,", 1)
path.write_text(text, encoding="utf-8", newline="\n")
print("  runtime.py: guarded")

# --------------------------------------------------------------------------- #
# 3. calibration.py - the preview loop
# --------------------------------------------------------------------------- #
path = pathlib.Path("soundvision/camera/calibration.py")
text = path.read_text(encoding="utf-8")
old = '    def run(self) -> int:'
new = '''    def run(self) -> int:
        if not gui_available(cv2):
            print()
            print("This OpenCV build cannot open windows "
                  "(opencv-python-headless), so the preview cannot be shown.")
            print("Install the GUI build, or calibrate on a machine that has it.")
            print()
            return 1'''
if old not in text:
    print("calibration.py anchor missing")
    sys.exit(1)
text = text.replace(old, new, 1)
path.write_text(text, encoding="utf-8", newline="\n")
print("  calibration.py: guarded")
