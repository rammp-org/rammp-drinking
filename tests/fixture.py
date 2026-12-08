"""The drinking tests' site, set up before rammp_drinking is imported: a temporary state_dir with the arm poses
(tests/poses, from tests/make_poses.py), the wrist camera's mount as rammp_feeding's calibrate-wrist leaves it (rammp_feeding's
test D405), the site's values (the table, the cup) and the run record beside it. RAMMP_TEST_SITE=tilt30: rammp_feeding's
tilt30 site instead (the arm leaning 30 deg, its OAK-D Pro and mount, a low table, the user to the arm's right, the cup's
handle facing the arm's left; tests/poses_tilt30, its home the one captured on that robot). rammp_feeding's own test pieces (its
fake robot and face, the arm's model) come from its source, in the image at /module_ws/src/rammp_feeding (FEEDING_SRC)."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FEEDING = Path(os.environ.get("FEEDING_SRC", "/module_ws/src/rammp_feeding"))
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(FEEDING), str(FEEDING / "tests")]
WORK = Path(tempfile.mkdtemp(prefix="rammp_drink_test_"))
STATE = WORK / "state"
STATE.mkdir(parents=True)
SITE = os.environ.get("RAMMP_TEST_SITE", "level")      # rammp_feeding's tests/fixture.py: level, or tilt30
POSES = ROOT / "tests" / ("poses_tilt30" if SITE == "tilt30" else "poses")
for p in POSES.glob("*.json"):
    shutil.copy(p, STATE / p.name)
if SITE == "tilt30":                                     # rammp_feeding's tilt30 site: its mount, the low table
    (STATE / "wrist_mount.json").write_text(json.dumps(dict(
        camera="oak_d_pro", utensil="fork", camera_in_tool_m=[0.00565, 0.07312, -0.10241],
        rotation_quat_xyzw=[-0.003915, 0.010272, 0.999934, 0.003192], tip_px=[357.7, 308.5],
        image_region_px=[313, 291, 401, 400])))
    SITE_SET = ("profiles.camera=oak_d_pro,workspace.table_extent_m.x=[0.50, 1.00],"
                "workspace.table_extent_m.y=[-0.60, 0.40],workspace.table_height_m=0.095,")
else:
    (STATE / "wrist_mount.json").write_text(json.dumps(dict(
        camera="realsense_d405", utensil="fork", camera_in_tool_m=[0.0, 0.075, -0.125],
        rotation_quat_xyzw=[0.0, 0.0, 1.0, 0.0], tip_px=[456, 374], image_region_px=[280, 365, 660, 480])))
    SITE_SET = "workspace.table_extent_m.x=[0.30, 0.95],workspace.table_extent_m.y=[-0.30, 0.80],"
MUG = dict(tip_in_tool_m=[0.07, 0.10, 0.18], radius_m=0.04, height_m=0.10, handle_centre_above_bottom_m=0.05,
           handle_to_axis_m=0.06)
os.environ.update(RAMMP_NO_LOCAL="1", RAMMP_STATE_DIR=str(STATE),
                  RAMMP_SET=SITE_SET + ",".join("drinking.mug.%s=%s" % kv for kv in MUG.items()) + ","
                            "drinking.vessel=%s," % os.environ.get("RAMMP_TEST_VESSEL", "mug") +
                            # (the mug's tests: the cup with a handle; tests/unit_can.py sets can)
                            "drinking.sip_s=0.5,drinking.delivery.pre_approach_wait_s=0.05,"
                            # (the fake wrist camera is placed exactly: none of Snorlax's 6 mm projection error)
                            "drinking.grasp.centre_check.camera_offset_m=0.0,"
                            "deployment.runs_dir=%s,record.enabled=true,"
                            "planner.world_file=%s,planner.world_file_in_planner=" % (WORK / "runs", STATE / "drink_world.yaml")
                            + ("," + os.environ["RAMMP_TEST_SET"] if os.environ.get("RAMMP_TEST_SET") else ""))
# (RAMMP_TEST_SET: keys for one run on top of the site's, e.g. planner.world_via=update_scene)
