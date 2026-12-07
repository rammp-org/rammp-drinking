"""The action's UI goal kept through the UI bridge's accept/execute window: rammp_feeding 0.8.18's fix (its engine.py,
Feeding._ui_on_update_response / _ui_update_again), as a mixin over capability_engine's CapabilityEngine.

The bridge answers a RequestUserInput goal's accept before its execute callback has made the goal its active one
(rammp-UI-bridge ui_bridge_node.py: _on_request_user_input_goal accepts, _on_request_user_input_execute sets
_active_input_goal). The library flushes the panel to the goal the moment it is accepted (_ui_on_goal_response); an
UpdateUserInputPanel that lands in between is refused "no active RequestUserInput goal", and the library then drops
the goal it holds and opens another, which the bridge rejects ("another engine's goal is already active": the
engine's own first one). From then on the engine holds no goal, RunUI re-sends every second and each is rejected, and
the screen keeps the first panel for the rest of the action, the failure notice included (Snorlax 2026-12-07: "update
refused, reopening: no active RequestUserInput goal", then "RequestUserInput goal rejected" once a second until the
orchestrator reclaimed ui_control). Here a refusal of that kind against the goal still held is sent again to that goal
(UI_UPDATE_RETRY_S) before the library's own reopen.

No ROS imports here; `super()` is CapabilityEngine's (Drinking(UiGoalRetry, CapabilityEngine)).
"""

from __future__ import annotations

import json
import logging
import threading
import types

log = logging.getLogger("rammp")

# an UpdateUserInputPanel refused "no active RequestUserInput goal" against the goal just accepted is sent again after
# each of these (s) before the library's own reopen
UI_UPDATE_RETRY_S = (0.1, 0.2, 0.4, 0.8)


def ui_rejected(ctx) -> int:
    """How many of this run's panel goals the UI bridge has rejected (UiGoalRetry._ui_on_goal_response); 0 unknown."""
    return int(getattr(getattr(ctx, "_run", None), "drinking_ui_rejected", 0) or 0)


class UiGoalRetry:
    def _ui_on_goal_response(self, run, send_future) -> None:
        super()._ui_on_goal_response(run, send_future)
        try:
            handle = send_future.result()
        except Exception:  # noqa: BLE001  (a send that failed: not a rejection)
            return
        if handle is None or not getattr(handle, "accepted", True):
            run.drinking_ui_rejected = int(getattr(run, "drinking_ui_rejected", 0)) + 1

    def _ui_on_update_response(self, run, token, goal_handle, future) -> None:
        try:
            response = future.result()
        except Exception:  # noqa: BLE001  (the library logs it)
            response = None
        tries = getattr(run, "drinking_ui_retry", (None, 0))
        tries = tries[1] if tries[0] is goal_handle else 0
        if response is not None and not response.accepted and "no active" in str(getattr(response, "message", "")) \
                and tries < len(UI_UPDATE_RETRY_S):
            with run.ui_lock:
                ours = not run.ui_closed and run.ui_goal_handle is goal_handle
            if ours:
                run.drinking_ui_retry = (goal_handle, tries + 1)
                log.info("  UI: the panel's update refused (%s) just after its goal was accepted: sent again in "
                         "%.1f s, the goal kept", response.message, UI_UPDATE_RETRY_S[tries])
                timer = threading.Timer(UI_UPDATE_RETRY_S[tries], self._ui_update_again, (run, goal_handle))
                timer.daemon = True
                timer.start()
                return
        super()._ui_on_update_response(run, token, goal_handle, future)

    def _ui_update_again(self, run, goal_handle) -> None:
        """The run's whole panel sent again by the library's own update (_ui_update_panel): to the goal it holds, its
        answer back to _ui_on_update_response; or, where that goal has ended meanwhile (a button), in a fresh goal, as
        the library's reopen would have."""
        with run.ui_lock:
            if run.ui_closed or run.ui_goal_handle not in (goal_handle, None):
                return                                       # (the run over, or a newer goal already holds the panel)
            state = dict(run.ui_desired_state)
        panel = json.loads(state["panel_json"]) if "panel_json" in state else None
        self._ui_update_panel(types.SimpleNamespace(_run=run), panel_json=panel, objects=state.get("objects"),
                              selected_instance_id=state.get("selected_instance_id"))
