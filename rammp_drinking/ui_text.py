"""What the drinking actions' final notices on the UI say: Done, or what went wrong, in plain words, with where the cup
is and what to do next. The log and the run record keep the run's own message (the raw error, engine.Drinking's
`failed` line and event); the panel never shows stage names, parameter names or CLI commands.

Text only: nothing here decides anything. No ROS imports (the offline tests load it); capability_ui.wording (the engine
library's shared words for the arm driver's and the planner's failures) is imported where it is installed.
"""

from __future__ import annotations

import re

try:
    from capability_ui import wording as W
except ImportError:                                          # (offline tests without the engine library: tests stub it)
    W = None

HELD = "The cup is still in the gripper."
NOTHING_MOVED = "Nothing moved."
CHECK_CUP = "Check where the cup is before the next try. If it still hangs from the fingers, take it out by hand."
CUP_HELD_NEAR = "The arm is near your face. When you are ready, tap Put the drink down: it will back away from you first and return the cup to the table."
CUP_HELD_AWAY = "When you are ready, tap Put the drink down to return the cup to the table."
AT_MOUTH = "Holding the drink at your mouth. Tap Done sipping when you are ready."
REPEAT_HINT = "That has failed %d times in a row: the cup may need to be moved closer or turned so its handle faces the arm."

# error_code (engine.CODES and execute's own) -> (what happened, what to do). None: not said.
WORDS = {
    "not_set_up": ("Drinking isn't set up on this robot yet.",
                   "Ask an operator to finish setting up drinking on this robot."),
    "no_session_token": ("The touchscreen session wasn't ready for this drink.",
                         "Press Start again."),
    "unknown_action": ("The robot was asked for a drinking action it doesn't have.", None),
    "already_holding": ("The gripper is already holding the cup.", "Use Take a sip or Put the drink down."),
    "not_holding": ("The gripper isn't holding the cup.", "Use Pick up the drink first."),
    "cup_not_found": ("The camera couldn't find the cup's handle.",
                      "Make sure the cup is standing on the table in view of the arm's camera, then try again."),
    "pickup_failed": ("The arm couldn't pick up the cup.", "Try again."),
    "delivery_failed": ("The arm couldn't bring the drink to you.", "Try again."),
    "presentation_refused": ("The arm couldn't see your mouth, so it didn't bring the drink closer.",
                             "Face the arm's camera, then try Take a sip again."),
    "putdown_failed": ("The arm couldn't put the cup down.", "Check where the arm and the cup are, then try again."),
    "move_failed": ("The arm couldn't finish its move.", "Check where the arm is, then try again."),
    "robot_unavailable": ("Part of the robot's software didn't respond.",
                          "Check that the arm driver, planner and cameras are running, then try again."),
}

# Drinking's own failures, by what the raw message says (actions.py, handle.py): (pattern, what happened, what to do).
# The first match wins; they go before the shared rules and the code's words, which they are more exact than.
OWN = (
    (r"missed the handle",
     "The fingers missed the cup's handle. The gripper closed again and the arm backed away.",
     "Check the cup is standing with its handle in view, then try again."),
    (r"not seated in the handle \(too deep\)", "The fingers went too far into the cup's handle. The gripper closed "
     "again and the arm backed away.", "Check the cup is standing where it was, then try again."),
    (r"not seated in the handle \(too shallow\)", "The fingers didn't go far enough into the cup's handle. The gripper "
     "closed again and the arm backed away.", "Check the cup is standing where it was, then try again."),
    (r"not seated in the handle \(flank\)", "The fingers caught the side of the cup's handle. The gripper closed again "
     "and the arm backed away.", "Check the cup is standing where it was, then try again."),
    (r"not seated in the handle", "The fingers pushed up on the cup's handle. The gripper closed again and the arm "
     "backed away.", "Check the cup is standing where it was, then try again."),
    (r"met the handle on the way in", "The fingers bumped the cup's handle on the way in, so the arm stopped and "
     "backed away.", "Check the cup is standing where it was, then try again."),
    (r"not lined up with the handle's window", "The arm couldn't line the fingers up with the cup's handle, so it "
     "didn't reach in.", "Check the cup's blue handle faces the arm, then try again."),
    (r"the cup is not held", "The cup slipped in the gripper or fell out of it.", CHECK_CUP),
    (r"the gripper holds the fork", "The arm is holding the fork.", "Tap Done eating to put the fork back, then "
     "pick up the drink."),
    (r"the cup let go where it stands", "The cup was too close to something to lift it, so the arm let go of it and "
     "backed away. The cup is still on the table.", "Move the cup, then try again."),
    (r"the cup cannot be lifted where it stands", "The cup is too close to something to lift it safely.",
     "Move the cup, then try again."),
    (r"out of the arm's reach", "The cup is out of the arm's reach.",
     "Move the cup nearer the front of the arm, then try again."),     # (failure(): the raw message's own Turn/Move)
    (r"the sip STOPPED", "The arm felt a push at your mouth and stopped the sip.", None),
    (r"STOPPED: .* the way down", "The arm felt something under the cup on its way down and stopped.",
     "Check that nothing is under or beside the cup's place, then try again."),
    (r"nothing took the cup's weight", "The table wasn't where the arm expected, so it stopped lowering the cup.",
     "Check the table, then try again."),
    (r"did not rise with the fingers|its weight not felt", "The cup didn't lift with the fingers.",
     "Check the cup is standing free on the table, then try again."),
    (r"nothing met .* up from the handle", "The fingers didn't find the top of the cup's handle.", "Try again."),
    (r"the cup still on the fingers\?", "The cup may still be on the fingers after letting go.", CHECK_CUP),
    (r"where the cup was picked up is not known", "The arm doesn't know where the cup was picked up.",
     "Take the cup out of the gripper by hand."),
    (r"handle's face is (level|nearly edge-on)|no opening like the handle", "The camera couldn't make out the cup's "
     "handle.", "Turn the cup so its handle faces the arm, then try again."),
)


def _sentence(text):
    text = " ".join(str(text or "").split()).strip()
    text = text[:1].upper() + text[1:]
    return text if not text or text.endswith((".", "!", "?", "...")) else text + "."


def _join(reason, state=None, todo=None):
    if W is not None:
        return W.failure_text(reason, state, todo)
    return " ".join(p for p in (_sentence(reason), _sentence(state), _sentence(todo)) if p)


def _shared(raw):
    """The engine library's plain words for an arm driver's or planner's failure in `raw`, or None where no shared
    rule knows it (explain() then returns the message itself)."""
    if W is None:
        return None
    reason, todo = W.explain(raw)
    return None if reason == W.clean(raw) else (reason, todo)


def failure(error_code, message, held=False, moved=True, near_user=None):
    """The failed notice for an EngineError (`error_code`, its raw `message`): drinking's own words for the message
    where it says what went wrong, else the shared rules' (an e-stop, a planner failure), else the code's own. `held`:
    the session still holds the cup after the run. `moved`: False for a refusal before anything moved. `near_user`:
    True when the arm stopped near the user's face."""
    raw = " ".join(str(message or "").split())
    reason, todo = WORDS.get(error_code, (None, None))
    own = next(((r, t) for p, r, t in OWN if re.search(p, raw)), None)
    shared = None if own else _shared(raw)
    if own:
        reason, todo = own
    elif shared:
        reason, todo = shared[0], shared[1] or todo
    told = re.search(r"((?:Move|Turn) the cup about [^.]*\.)", raw)   # (which way and how far, as the engine worked it
                                                                       # out)
    if told:
        todo = told.group(1)[:-1] + ", then try again."
    if reason is None:                                       # (a code with no words of its own: the message, cleaned)
        reason = W.clean(raw) if W is not None else (_sentence(raw) or "Something went wrong.")
    state = NOTHING_MOVED if not moved else HELD if held else None
    if held and moved and near_user is not None and error_code != "already_holding" and todo != CHECK_CUP:
        todo = CUP_HELD_NEAR if near_user else CUP_HELD_AWAY
    return _join(reason, state, todo)


def unexpected(error, held=False, near_user=None):
    """The failed notice for an exception that is not an EngineError (a bug, a lost service)."""
    shared = _shared("%s: %s" % (type(error).__name__, error))
    reason, todo = shared if shared else ("Something went wrong in the drinking program.", None)
    if held:
        todo = CUP_HELD_NEAR if near_user else CUP_HELD_AWAY
    return _join(reason, HELD if held else None, todo or "Check where the arm and the cup are before the next try.")


def stopped_note(held: bool, near_user: bool | None = None) -> str | None:
    """Extra text on RunUI.motion's Stopped notice when the user taps Stop."""
    if not held:
        return None
    return _join(HELD, None, CUP_HELD_NEAR if near_user else CUP_HELD_AWAY)


ALREADY_DOWN = "The cup is already on the table. Nothing moved."


def pick_retry(error_code, message, tries: int = 1, repeat_at: int = 3) -> str:
    """In-action retry question after a clean pick-up miss (gripper empty, arm backed clear)."""
    raw = " ".join(str(message or "").split())
    own = next((r for p, r, _ in OWN if re.search(p, raw)), None)
    reason = _sentence(own) if own else _sentence(WORDS.get(error_code, ("The arm couldn't pick up the cup.", None))[0])
    extra = (" " + (REPEAT_HINT % tries)) if tries >= repeat_at else ""
    return reason + extra + " Try picking up the cup again, or cancel?"


def sip_failed(message):
    """What went wrong with a sip that ended with the cup back at drink_hold, in plain words (drinking's own words for
    the raw `message`, else the shared rules', else delivery_failed's)."""
    raw = " ".join(str(message or "").split())
    own = next((r for p, r, _ in OWN if re.search(p, raw)), None)
    if own:
        return _sentence(own)
    if re.search(r"out of reach|IK fails", raw):
        return "The arm couldn't reach your mouth from where the chair is."
    shared = _shared(raw)
    return _sentence(shared[0] if shared else WORDS["delivery_failed"][0])


def sip_choice(last=None, failed=None):
    """give_sip's question on its own panel (engine.Drinking._ask_sip): before the first sip (`last` None), after one
    ("sip"), after one the user cancelled ("cancelled"), after one the user did not open their mouth for ("declined"),
    or after one that failed with the cup taken back ("failed", its raw message `failed`)."""
    if last == "failed":
        return sip_failed(failed) + " The arm took the drink back. " + HELD + " Try the sip again, or put the cup down?"
    if last == "cancelled":
        return "Sip cancelled; the arm took the drink back. " + HELD + " Would you like another sip, or should the arm put the cup down?"
    if last == "declined":
        return ("No open mouth was seen in time, so the drink was taken back. " + HELD +
                " Try another sip, or put the cup down?")
    if last == "sip":
        return "Would you like another sip, or should the arm put the cup down?"
    return "The cup is in the gripper. Would you like a sip, or should the arm put the cup down?"


def done(action_id, result, choice=False):
    """The Done notice for `action_id`'s `result` (engine.Drinking.execute's). `choice`: drinking.sip.choice.use (Take a
    sip then asks for a sip or the cup put down)."""
    result = result or {}
    if result.get("home") is False and result.get("put_down"):   # (actions.put_down: the way home refused, cup down)
        return ("The cup is back on the table and the arm has let go of it. The arm could not go home from there: "
                "it is stopped beside the cup.")
    if action_id == "pick_up_drink":
        if choice:
            return "The cup is in the gripper. Tap Take a sip next: it asks whether you want a sip or the cup put down."
        return "The cup is in the gripper. Tap Take a sip when you are ready."
    if action_id == "give_sip":
        if result.get("put_down"):
            down = "The cup is back on the table and the arm is home."
            return sip_failed(result["sip_failed"]) + " " + down if result.get("sip_failed") else down
        if result.get("declined"):
            return "No open mouth was seen in time, so the drink was taken back. " + HELD
        return "Done. The arm has taken the drink back and still holds the cup."
    if action_id == "put_down_drink":
        return "The cup is back on the table and the arm is home."
    if action_id == "drink":
        sips = result.get("sips")
        if result.get("put_down"):
            down = "The cup is back on the table and the arm is home."
            if sips is not None and sips > 0:
                return f"Done ({sips} {'sip' if sips == 1 else 'sips'}). {down}"
            if result.get("declined"):
                return "No open mouth was seen in time, so no sip was given. " + down
            if not result.get("sip_given", True):
                return "No sip was given. " + down
            return "Done. " + down
        if result.get("declined"):
            return "No open mouth was seen in time, so no sip was given."
        if not result.get("sip_given", True):
            return "No sip was given."
        return "Done."
    return "Done."
