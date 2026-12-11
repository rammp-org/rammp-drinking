# rammp-drinking

Robot-assisted drinking on the Kinova Gen3 + Robotiq 2F-85, built as a RAMMP capability engine (`engine_id: drinking`):
it locates a drink on the table with the wrist camera, picks it up cleanly around the fork stand, carries it level to
the user's open mouth for a sip, and sets it back down.

- **Latest release (`0.2.52`):** `ghcr.io/rammp-org/rammp-drinking:0.2.52` (GHCR, `arm64`; also `:latest` and `:sha-<commit>`).
- **Standalone image:** CPU-only container on `rammp-base:2.4.0-jp6` that vendors `rammp-feeding` at the Dockerfile's pinned `FEEDING_REF` — feeding and drinking builds stay decoupled while sharing `/srv/rammp_feeding/{config,runs}` on the robot, with lazy `/scene_camera` subscriptions (zero idle camera load while `/reachability_overlay` has no viewers).
- **Dual vessel support (`drinking.vessel`):**
  - **`can` (default since `0.2.44`):** Round drinks (12 oz soda cans or cups as wide at grip height). Found via wrist-camera `SAM3` + depth-bias-immune tangent-ray silhouette fitting (`round_fit`), pushed at `0.045 m/s` (`inside_m: 0.050`), gripped from the side with a closing squeeze (`squeeze_to: 0.35`, `force: 0.0`) at `max(70% H, 80 mm)` (capped `H - 25 mm`), lifted `220 mm` clear of the fork holder, and presented **`15 cm` short and `6 cm` below (`aim_dz_m: -0.06`)** the user's open mouth.
  - **`mug` (optional site override):** Cup with a rigid handle (`drinking.vessel: mug`). Found via local ONNX + SAM3 (`model_sam3`) with close-up square-on `pre_recal` and optional touchscreen alignment nudge, locked by opening fingers (`0.0`) inside the handle opening.
- **`meal_mode` integration (`0.2.49`–`0.2.52`):** Accepts `meal_direct` handoffs from `rammp-feeding`'s `meal_mode` (skipping `home`, `drink_scan`, and chair alignment when a live can pose is provided), and under `drinking.sip.panel.use` simplifies touchscreen drink buttons to show only **`drink`** when the gripper is empty (`give_sip` / `put_down_drink` appear only while holding).

> See [cheatsheet.md](cheatsheet.md) for the quick operator command reference, [docs/interface.md](docs/interface.md) for the ROS 2 contract, [docs/porting.md](docs/porting.md) for site setup, and [docs/ui-runbook.md](docs/ui-runbook.md) for touchscreen operation.

---

## Architecture

![rammp-drinking System and ROS 2 Architecture](docs/assets/architecture.svg)

All free-space transfers push drinking's live collision boxes (table, vessel, fork stand, user) via `/rammp_curobo/update_scene` (`RAMMP-CuRobo 2.2.0`), carry vessels under `HOLD_LEVEL` tilt constraints, retrace return paths to prevent wrist-camera cable windup, and restore the shared planner world via `/reset` when each action ends.

---

## How a Drink Goes

![rammp-drinking End-to-End Pipeline](docs/assets/pipeline.svg)

Run via the orchestrator (`pick_up_drink` → `give_sip` → `put_down_drink`, or one-shot `drink`), or step-by-step from the `rammp-drink` CLI:

| Step | CLI Command | What it does (`can` default / `mug` mode) |
| --- | --- | --- |
| 1 | `rammp-drink detect-drink` | Move to `drink_scan` (or `drink_gaze`), run `SAM3` + `round_fit` (or `model_sam3` handle), check stand-clear approach (`can.reach`), save pick plan |
| 2 | `rammp-drink pickup-drink` | Plan `above (+20 cm)` → straight `pre` → close `can.centre_check` (`≤60 mm`) → guarded reach `in` (`0.045 m/s`, `15 N`) → squeeze (`0.35` at force `0.0` for can / open `0.0` for mug) → lift (`+22 cm`) → `HOLD_LEVEL` carry to `drink_hold` |
| 3 | `rammp-drink face-user` | `HOLD_LEVEL` swing from `drink_hold` to `drink_deliver` facing the user |
| 4 | `rammp-drink detect-mouth` | MediaPipe open-mouth detection + 3D lip depth saved to `last_mouth.json` |
| 5 | `rammp-drink approach-drink` | Straight approach toward mouth, stopping `drinking.delivery.stop_m` (`15 cm`) short and `aim_dz_m` (`6 cm`) below mouth centre |
| 6 | `rammp-drink sip-wait` | Hold steady at mouth for `drinking.sip_s` (`5.0 s`) |
| 7 | `rammp-drink retract-drink` | Straight back to `drink_deliver` and retrace to `drink_hold` |
| 8 | `rammp-drink place-drink` | `HOLD_LEVEL` carry back over pick spot and lower straight onto table |
| 9 | `rammp-drink release-drink` | Release (`open 0.0` for can / `close 1.0` for mug), back straight out, rise `+20 cm`, return `home` |

- **Combine steps 8 + 9:** `rammp-drink putdown-drink` (or `rammp-drink put-down`).
- **One-command full cycle:** `rammp-drink drink`.
- **Stage slicing:** `rammp-drink pick|sip|put-down [--start-at S] [--stop-after S]`.

---

## Can Grasp Geometry & `round_fit`

![rammp-drinking Can Grasp Geometry](docs/assets/can_grasp_geometry.svg)

- **Grip height floor (`80 mm`):** `max(70% of measured height, 80 mm)` capped at `height - 25 mm`, keeping the Robotiq 2F-85 underside safely above the table even on `122–130 mm` cans (and overridable per site via `drinking.can.grip_from_top_frac` / `grip_min_m` in `local.yaml`).
- **Depth-bias immunity at close range (`can_pre`):** Under `0.40 m`, OAK-D Pro stereo depth reads shiny cans ~25% too far; `round_fit` switches to the silhouette's tangent half-angle `α` with known radius `r = 32.5 mm` along the bisector (`L = s + r`).
- **Fork-stand avoidance:** `can.reach()` reads `utensil_state.json` from `/config`, rejects approach bearings whose `±55 mm × 200 mm` corridor intersects the fork holder, and lifts `220 mm` before the `HOLD_LEVEL` carry so the can clears the `190 mm` holder + `20 mm` cuRobo padding.

---

## Getting Started

On a robot already calibrated for `rammp-feeding`:

1. **Site config:** Add the `drinking:` block from [`config/machines/template.yaml`](config/machines/template.yaml) to `/srv/rammp_feeding/config/local.yaml` and confirm `workspace.table_height_m` is set.
2. **Capture poses (with fork removed):**
   - `rammp-drink capture drink_scan` — high overview of the table (used by default for `can` mode).
   - `rammp-drink capture drink_gaze` — close fallback gaze over the drink zone (also primary for `mug` mode).
   - `rammp-drink capture drink_hold` and `rammp-drink capture drink_deliver` — upright carry and user-facing delivery poses (auto-leveled).
3. **Verify:** Run `rammp-drink check` (read-only), then test `rammp-drink detect-drink` → `pickup-drink` → `sip` → `putdown-drink`.

---

## Docs

| Page | Contents |
| --- | --- |
| [cheatsheet.md](cheatsheet.md) | **Operator cheatsheet:** e-stop, Can vs Mug quick ref, 1-command-per-step CLI, ROS 2 actions, pose capture |
| [docs/interface.md](docs/interface.md) | ROS 2 actions, topics, parameters, and orchestrator contract |
| [docs/porting.md](docs/porting.md) | Deployment checklist for a new robot or table setup |
| [docs/snorlax-site.md](docs/snorlax-site.md) | Snorlax Gen 1.5 live site parameters and verified values |
| [docs/ui-runbook.md](docs/ui-runbook.md) | Operating drinking from the RAMMP touchscreen UI |

---

## Repository Layout

```text
rammp_drinking/
  engine.py         CapabilityEngine node (/drinking/execute_action, /drinking/status)
  cli.py            rammp-drink CLI & step aliases
  actions.py        pick_up, give_sip, put_down, HOLD_LEVEL carries & retries
  can.py            Round-vessel find/measure/reach/centre/squeeze (default vessel: can)
  round_fit.py      Tangent-ray silhouette cylinder fitter (far depth + near angle-only)
  handle.py         Legacy mug handle finder (model_sam3 + close-up pre_recal)
  vessel.py         Active vessel dispatch (can vs mug settings, grip height, release)
  mug.py            Collision shapes (Gripper, Mug, table, fork stand) & cuRobo world
  gaze.py           Tracked-cup gaze planning & retry looks
  pick_checks.py    Arm-shape seed search & straight-line world/link verification
  planner_wait.py   Waits out shared cuRobo "planner busy" answers cleanly
config/
  drinking.yaml     All tuned defaults (can, mug, grasp, delivery, planner)
  machines/         Site config templates
docs/
  assets/           Vector SVGs (architecture.svg, pipeline.svg, can_grasp_geometry.svg)
tests/              Offline unit/scenario suite (offline.sh) + cuRobo sweeps (can_sweep.sh)
```

---

## Build and Test

```bash
# Offline unit tests & full fake-robot drink scenarios (level + tilt30 + update_scene + can):
bash tests/offline.sh
python3 tests/unit_can_reach.py

# ARM64 Docker build (Jetson host):
docker build -t rammp_drinking:dev .
docker run --rm -v "$PWD:/work" -w /work rammp_drinking:dev bash tests/offline.sh

# Parallel cuRobo workspace sweep on a CUDA host (isolated ROS domain, nothing moves):
ROBOT=<rammp-deployments>/december_2026/config/robots/gen_1_5 SITE=<site_copy> tests/can_sweep.sh

# Full end-to-end ROS 2 test against real description & cuRobo planner:
ROBOT=<rammp-deployments>/december_2026/config/robots/gen_1_5 tests/test_e2e.sh
```

To release: bump `<version>` in `package.xml` (and `setup.py`) and merge to `main`. GitHub Actions publishes `ghcr.io/rammp-org/rammp-drinking:<version>` and `:latest`.
