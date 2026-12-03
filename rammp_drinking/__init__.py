"""Robot-assisted drinking on the RAMMP Kinova Gen3, on rammp_feeding's arm, scene and config.

The development overlay (rammp-feeding's docs/session-kit.md): where <state_dir>/dev/rammp_drinking/ holds this
package's source (RAMMP_DEV_DIR overrides <state_dir>/dev; state_dir is RAMMP_STATE_DIR, else /config, the folder
shared with rammp-feeding), every module of this package is imported from there instead of the installed one. No such
folder: nothing changes. In use it says so on stderr at every start (the node's log). rammp_feeding's own overlay
(<state_dir>/dev/rammp_feeding) applies here too: this package imports it. Off: `rammp-dev off` on the robot.
"""

import os as _os
import sys as _sys

DEV = None


def _dev_overlay():
    root = _os.environ.get("RAMMP_DEV_DIR") or _os.path.join(_os.environ.get("RAMMP_STATE_DIR") or "/config", "dev")
    pkg = _os.path.join(root, "rammp_drinking")
    try:
        if _os.environ.get("RAMMP_NO_DEV") or not _os.path.isfile(_os.path.join(pkg, "config.py")):
            return None
        if _os.path.realpath(pkg) == _os.path.realpath(_os.path.dirname(__file__)):
            return None
    except OSError:
        return None
    __path__.insert(0, pkg)                         # noqa: F821  (the package's own search path: the overlay first)
    _sys.stderr.write("!!! rammp_drinking: DEVELOPMENT CODE from %s -- not the published image; `rammp-dev off` "
                      "returns to it\n" % pkg)
    return dict(dir=pkg)


DEV = _dev_overlay()
