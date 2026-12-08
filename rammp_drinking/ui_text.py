"""What the drinking actions' panels on the UI say: Done, and every failure, refusal, Stop and retry question.

A failure, a refusal, a Stop and a retry question all say the same five things, each on its own line (failure()):

    what happened                 one plain sentence, for the person in the chair
    Source: <part of the stack>   from SOURCES, by where the error was raised (source_of: the error's own `source`, set
                                  where it is raised (tag), else its class, else the error code, else the stage) --
                                  never by reading the message
    During: <step>. <state>       which step it stopped in, whether anything moved, whether the arm is near the person's
                                  face and whether the cup is still held (safety: always said when true)
    Details: <key facts>          the one or two numbers that matter, with the limit they broke, the setting that
                                  decides it, the planner's own status (facts(): tidied from the raw message), the code
    what to do next               one sentence, for the person in the chair

The log, the run record and the action result keep the raw message whole: engine.Drinking logs it with its source and
stage, the run's events record it (action_failed, pick_retry_prompt, sip_failed), and the failed result's payload carries
{source, stage, detail}.

The same SOURCES keys and labels as rammp_feeding.ui_text (0.8.54), kept here so this works against any feeding pin:
an error feeding tags (rammp_feeding.ui_text.tag, ros.RobotError.of) is read by its `source` all the same.

Text only: nothing here decides anything. No ROS imports.
"""

from __future__ import annotations

import re

HELD = "The cup is still in the gripper."
NOTHING_MOVED = "Nothing moved."
CHECK_CUP = "Check where the cup is before the next try; if it hangs from the fingers, take it out by hand."
CUP_HELD_NEAR = "Tap Put the drink down: the arm backs away from you first, then puts the cup on the table."
CUP_HELD_AWAY = "Tap Put the drink down to return the cup to the table."
AT_MOUTH = "Holding the drink at your mouth. Tap Done sipping when you are ready."
REPEAT_HINT = "That has failed %d times in a row: the cup may need moving closer or turning so its handle faces the arm."
GENERIC = "Something went wrong and I stopped."
CHECK_ARM = "Check where the arm and the cup are, then try again."

# The parts of the stack a failure can come from: key (the result's payload, the log, the events) -> what the panel
# says after "Source: ". A fixed list: source_of() only ever returns one of these keys.
SOURCES = {
    "planner": "motion planner (cuRobo)",
    "arm_driver": "arm driver",
    "force_guard": "force guard (/ee_state observer)",
    "torque_guard": "contact guard (joint torques)",
    "estop": "emergency stop",
    "gripper": "gripper",
    "camera": "camera / SAM3 segmentation",
    "face": "face tracking",
    "orchestrator": "orchestrator / object tracker",
    "held_record": "held-object record",
    "site_config": "site config / calibration",
    "engine_check": "drinking engine check",
    "engine": "drinking engine",
    "user": "Stop button (on the screen)",
    "unknown": "unknown (see the node log)",
}

# By the error's class (its own or a base's, the first in its MRO named here).
CLASS_SOURCES = {
    "PlanError": "planner",                  # rammp_feeding.arm.PlanError: the planner gave no path
    "CupLost": "gripper",                    # actions.CupLost: the fingers read as not holding the cup
    "Unsettled": "force_guard",              # rammp_feeding.force.Unsettled
    "FileNotFoundError": "site_config",      # a captured pose or a calibration missing (config.captured)
    "RobotError": "unknown",                 # without its own source (feeding before 0.8.54): which node, the log
}
# By the error code, where neither the error nor its cause says more.
CODE_SOURCES = {
    "no_session_token": "orchestrator", "unknown_action": "orchestrator", "not_set_up": "site_config",
    "already_holding": "held_record", "not_holding": "held_record", "fork_held": "held_record",
    "cup_not_found": "camera", "presentation_refused": "face", "cup_placement": "engine_check",
}
# By the stage, last.
STAGE_SOURCES = {"find": "camera", "look": "face"}

# Which step, as "During: ..." says it (engine.CODES' stages, and the run's own).
STAGES = {
    "starting": "starting", "setup": "getting the arm ready", "gaze": "looking for the cup",
    "find": "finding the cup's handle", "grasp": "gripping the cup handle", "hold": "lifting the cup",
    "swing": "bringing the drink over", "present": "bringing the drink to your mouth",
    "look": "looking for your mouth", "wait": "waiting before the approach", "approach": "moving the drink to your mouth",
    "sip": "holding the drink for a sip", "back": "taking the drink back", "place": "putting the cup down",
    "home": "going home", "pick_retry": "picking up the cup", "choice": "waiting for a choice",
}

# error_code (engine.CODES and execute's own) -> (what happened, what to do). None: not said.
WORDS = {
    "not_set_up": ("Drinking isn't set up on this robot yet.", "Ask the team to finish setting up drinking."),
    "no_session_token": ("The drink didn't start: the screen wasn't linked to it.", "Press Start again."),
    "unknown_action": ("The robot was asked for a drinking action it doesn't have.", "Ask the team."),
    "already_holding": ("The gripper is already holding the cup.", "Use Take a sip or Put the drink down."),
    "not_holding": ("The gripper isn't holding the cup.", "Use Pick up the drink first."),
    "fork_held": ("The arm is holding the fork.", "Tap Done eating to put the fork back, then pick up the drink."),
    "cup_not_found": ("I couldn't find the cup's handle.",
                      "Make sure the cup stands on the table in view of the arm's camera, then try again."),
    "cup_placement": ("The cup is too close to something to lift it safely.", "Move the cup, then try again."),
    "pickup_failed": ("I couldn't pick up the cup.", "Try again."),
    "delivery_failed": ("I couldn't bring the drink to you.", "Try again."),
    "presentation_refused": ("I couldn't see your mouth, so I didn't bring the drink closer.",
                             "Face the arm's camera, then try Take a sip again."),
    "putdown_failed": ("I couldn't put the cup down.", CHECK_ARM),
    "move_failed": ("The arm couldn't finish its move.", CHECK_ARM),
    "robot_unavailable": ("Part of the robot's software didn't answer.",
                          "Check the arm driver, planner and cameras are running, then try again."),
}

# Drinking's own failures, by what the raw message says (actions.py, handle.py): (pattern, what happened, what to do).
# The first match wins; more exact than the code's words. (The words only: the source never comes from the message.)
OWN = (
    # the soda can's own (rammp_drinking/can.py: drinking.vessel can)
    (r"missed the can: .*wider than the can", "The fingers stopped on something wider than the can.",
     "Check the can stands upright on its own, clear of other things, then try again."),
    (r"missed the can", "I missed the can.", "Check the can stands upright where it was, then try again."),
    (r"the can not lined up", "I couldn't line the fingers up with the can.",
     "Check the can stands upright where it was, then try again."),
    (r"SAM3 found no can|not a \d+ x \d+ mm can|the can's mask", "I couldn't make out the can.",
     "Check the can stands upright on the table in view of the arm's camera, then try again."),
    (r"the can is not held", "The can slipped in the gripper or fell out of it.", None),
    (r"the tracker gave no place for the tapped cup", "I couldn't find the cup you tapped: the object tracker had no "
     "place for it, and it wasn't at its usual place either.", "Tap the cup on the screen again, then try again."),
    (r"no handle seen from \d+ views round the tapped cup", "I couldn't see the cup's handle from {n} views around the "
     "cup you tapped.", "Turn the cup so its blue handle faces the arm, then try again."),
    (r"doesn't look like the cup: it is too short", "That doesn't look like the cup: it is too short. Nothing moved.",
     "Tap the cup itself on the screen; if it is hidden, move it into clear view, then try again."),
    (r"doesn't look like the cup: it is the fork's holder", "That looks like the fork's holder, not the cup. Nothing "
     "moved.", "Tap the cup itself on the screen; if it stands against the holder, move it away, then try again."),
    (r"out of the arm's reach for a pick", "The cup you tapped is out of the arm's reach for a pick. Nothing moved.",
     "Move the cup nearer the front of the arm, then try again."),     # (failure(): the raw message's own Move)
    (r"missed the handle", "I missed the cup handle.", "Check the cup stands with its handle facing the arm, then try "
     "again."),
    (r"not seated in the handle \(too deep\)", "The fingers went too far into the cup handle.",
     "Check the cup is standing where it was, then try again."),
    (r"not seated in the handle \(too shallow\)", "The fingers didn't go far enough into the cup handle.",
     "Check the cup is standing where it was, then try again."),
    (r"not seated in the handle \(flank\)", "The fingers caught the side of the cup handle.",
     "Check the cup is standing where it was, then try again."),
    (r"not seated in the handle", "The fingers didn't seat in the cup handle.",
     "Check the cup is standing where it was, then try again."),
    (r"met the handle on the way in", "The fingers bumped the cup handle on the way in.",
     "Check the cup is standing where it was, then try again."),
    (r"not lined up with the handle's window", "I couldn't line the fingers up with the cup handle.",
     "Turn the cup so its blue handle faces the arm, then try again."),
    (r"the cup is not held", "The cup slipped in the gripper or fell out of it.", CHECK_CUP),
    (r"the gripper holds the fork", "The arm is holding the fork.", "Tap Done eating to put the fork back, then "
     "pick up the drink."),
    (r"the cup let go where it stands", "The cup was too close to something to lift, so I let go of it.",
     "Move the cup, then try again."),
    (r"the cup cannot be lifted where it stands", "The cup is too close to something to lift it safely.",
     "Move the cup, then try again."),
    (r"out of the arm's reach", "The cup is out of the arm's reach.",
     "Move the cup nearer the front of the arm, then try again."),     # (failure(): the raw message's own Turn/Move)
    (r"the sip STOPPED", "I felt a push at your mouth and stopped the sip.", None),
    (r"STOPPED: .* the way down", "I felt something under the cup on the way down and stopped.",
     "Check nothing is under or beside the cup's place, then try again."),
    (r"nothing took the cup's weight", "The table wasn't where I expected, so I stopped lowering the cup.",
     "Check the table, then try again."),
    (r"did not rise with the fingers|its weight not felt", "The cup didn't lift with the fingers.",
     "Check the cup is standing free on the table, then try again."),
    (r"nothing met .* up from the handle", "The fingers didn't find the top of the cup handle.", "Try again."),
    (r"the cup still on the fingers\?", "The cup may still be on the fingers after letting go.", CHECK_CUP),
    (r"where the cup was picked up is not known", "I don't know where the cup was picked up.",
     "Take the cup out of the gripper by hand."),
    (r"handle's face is (level|nearly edge-on)|no opening like the handle|SAM3 found no handle",
     "I couldn't make out the cup handle.", "Turn the cup so its handle faces the arm, then try again."),
)

# What to do by the source, where the code and the message have nothing of their own.
SOURCE_TODO = {
    "estop": "Release the emergency stop, then try again.",
    "arm_driver": "Check nothing is holding the arm and clear the arm's fault, then try again.",
    "planner": "Try again; if it repeats, move the cup a little nearer the arm.",
    "camera": "Check the camera can see the cup, then try again.",
    "site_config": "Ask the team to finish setting up drinking.",
    "orchestrator": "Try again from the start.",
}
# What has to be cleared before the arm moves again (the put-down's step after an e-stop or a driver fault).
CLEAR_FIRST = {"estop": "Release the emergency stop",
               "arm_driver": "Check nothing is holding the arm and clear the arm's fault"}
# What the arm did, by the source: a refusal before the move, or a stop where it was.
STOPPED_WHERE = ("force_guard", "torque_guard", "estop", "arm_driver", "gripper")


def tag(error, source):
    """`error` with its `source` (a SOURCES key) set where it is raised: raise tag(MoveError(...), "gripper")."""
    error.source = source
    return error


def at(source, cls):
    """`cls` raised with its source: raise at("gripper", MoveError)("...") (tag, for a raise over several lines)."""
    return lambda *args, **kw: tag(cls(*args, **kw), source)


def _chain(error):
    seen = []
    while error is not None and error not in seen and len(seen) < 8:
        seen.append(error)
        error = error.__cause__ or error.__context__
    return seen


def source_of(error_code=None, error=None, stage=None) -> str:
    """The SOURCES key a failure came from: the error's (or its cause's) own `source`, set where it was raised; else
    its class's; else the error code's; else the stage's; else "unknown"."""
    chain = _chain(error)
    for e in chain:
        s = getattr(e, "source", None)
        if s in SOURCES:
            return s
    for e in chain:
        for cls in type(e).__mro__:
            s = CLASS_SOURCES.get(cls.__name__)
            if s is not None and s != "unknown":
                return s
    return CODE_SOURCES.get(error_code) or STAGE_SOURCES.get(stage) or "unknown"


def stage_words(stage) -> str:
    stage = str(stage or "starting")
    return STAGES.get(stage, stage.replace("_", " "))


def _num(v):
    try:
        f = float(v)
    except ValueError:
        return v
    return ("%.3f" % f).rstrip("0").rstrip(".") if abs(f) < 10 else "%.1f" % f


# The key facts in a raw message: (pattern, how it is said). In this order; at most MAX_FACTS.
_FACTS = (
    (r"\b([A-Z]{2,}(?:_[A-Z]+)+)\b", lambda m: ("arm driver %s" if m.group(1) == "CONTACT_STOP" else
                                                "planner status %s") % m.group(1)),
    (r"joint[ _](\d+) to (-?[\d.]+) deg, ([\d.]+) deg from its limit[^(]*\(([\d.]+) deg, ([\w.]+)\)",
     lambda m: "joint %s would be %s deg from its limit (needs %s deg, %s)" % (
         m.group(1), _num(m.group(3)), _num(m.group(4)), m.group(5))),
    (r"joint[ _](\d+) is ([\d.]+) rad from its position limit", lambda m: "joint %s %s rad from its limit" % (
        m.group(1), _num(m.group(2)))),
    (r"(\d+(?:\.\d+)?) deg from every joint'?s? limit", lambda m: "no arm shape keeps %s deg from every joint limit"
     % _num(m.group(1))),
    (r"joint (\d+) torque stepped (-?[\d.]+) -> (-?[\d.]+) N\.m", lambda m: "joint %s torque jumped %s to %s N.m" % (
        m.group(1), m.group(2), m.group(3))),
    (r"([\d.]+) N ([a-z ]{0,40}?)\(at most ([\d.]+)", lambda m: "force %s N %s(limit %s N)" % (
        m.group(1), (m.group(2).strip() + " ") if m.group(2).strip() else "", m.group(3))),
    (r"fingers (?:stopped at|opened fully \(|are at) ?([\d.]+)\)?(?:[^(]*\(seated is ([\d.]+)-([\d.]+)\))?",
     lambda m: "fingers at %s" % m.group(1) + (" (seated is %s-%s)" % (m.group(2), m.group(3)) if m.group(2) else "")),
    (r"\((\d+) shapes", lambda m: "%s arm shapes tried" % m.group(1)),
    (r"at \((-?\d+\.\d+), (-?\d+\.\d+)(?:, (-?\d+\.\d+))?\)", lambda m: "at x %s m, y %s m" % (m.group(1), m.group(2))),
    (r"(SAM3 found no \w+) \(", lambda m: m.group(1)),
    (r"\b([a-z_]+_state\.json|last_mouth\.json)\b", lambda m: "record %s" % m.group(1)),
    (r"\b((?:drinking|planner|guards|force|delivery)\.[a-z_]+(?:\.[a-z_]+)*)\b", lambda m: "setting %s" % m.group(1)),
)
MAX_FACTS = 4
MAX_CLAUSE = 120


def _clause(raw):
    text = re.split(r" -- |; ", raw, maxsplit=1)[0].strip(" :;-")
    return text if len(text) <= MAX_CLAUSE else text[:MAX_CLAUSE - 3].rsplit(" ", 1)[0] + "..."


def facts(raw, error_code=None, error=None) -> str:
    """The key facts in `raw` for the Details line: the numbers that matter with their limits, the setting that
    decides it, the planner's status; else (none known) the message's first clause, the error's type before it when it
    is not an EngineError; the error code last."""
    raw = " ".join(str(raw or "").split())
    said, out = set(), []
    for pattern, say in _FACTS:
        for m in re.finditer(pattern, raw):
            text = say(m)
            key = text.split(" (")[0]
            name = text[len("setting "):] if text.startswith("setting ") else None
            if text and key not in said and not any(key in o or (name and name in o) for o in out):
                said.add(key)
                out.append(text)
            if len(out) >= MAX_FACTS:
                break
        if len(out) >= MAX_FACTS:
            break
    if any("from its limit (needs" in o for o in out):
        out = [o for o in out if not o.endswith("rad from its limit")]
    if not out and raw:
        kinds = [type(e).__name__ for e in _chain(error) if type(e).__name__ != "EngineError"]
        out.append("%s: %s" % (kinds[-1], _clause(raw)) if kinds else _clause(raw))
    if error_code:
        out.append("code %s" % error_code)
    return "; ".join(out) if out else "none recorded"


def _sentence(text):
    text = " ".join(str(text or "").split()).strip()
    if not text:
        return ""
    text = text[0].upper() + text[1:]
    return text if text.endswith((".", "!", "?", "...")) else text + "."


def panel(happened, source, during, details, todo) -> str:
    """The five lines, each its own paragraph on the panel (RunUI.wrap keeps them)."""
    return "\n".join((_sentence(happened), "Source: %s" % SOURCES.get(source, source), _sentence(during),
                      "Details: %s" % details, _sentence(todo)))


def state_line(stage, moved=None, held=False, near_user=None, extra=None) -> str:
    """The During line: the step, what the arm did (`moved`: a sentence or None), the cup held and the arm near the
    face (safety: always said when true)."""
    parts = ["During: %s." % stage_words(stage)]
    for p in (moved, extra):
        if p:
            parts.append(_sentence(p))
    if near_user:
        parts.append("The arm is near your face.")
    if held:
        parts.append(HELD)
    return " ".join(parts)


def _own(raw):
    """(what happened, what to do) for the raw message, {n} filled with the number of views it names."""
    got = next(((r, t) for p, r, t in OWN if re.search(p, raw)), None)
    if got and "{n}" in got[0]:
        m = re.search(r"from (\d+) views", raw)
        got = (got[0].replace("{n}", m.group(1) if m else "several"), got[1])
    return got


def failure(error_code, message, held=False, moved=True, near_user=None, stage=None, error=None, source=None):
    """The failed notice for an EngineError (`error_code`, its raw `message`), five lines (the module's doc). `held`:
    the session still holds the cup after the run. `moved`: False for a refusal before anything moved. `near_user`:
    True when the arm stopped near the user's face. `error`: the exception (its source: source_of), or `source` given."""
    raw = " ".join(str(message or "").split())
    reason, todo = WORDS.get(error_code, (None, None))
    own = _own(raw)
    if own:
        reason, todo = own[0], own[1] or todo
    src = source if source in SOURCES else source_of(error_code, error, stage)
    told = re.search(r"((?:Move|Turn) the (?:cup|can) about [^.]*\.)", raw)   # (which way and how far, as the engine worked it
    if told:                                                           # out)
        todo = told.group(1)[:-1] + ", then try again."
    reason = reason or GENERIC
    todo = (SOURCE_TODO.get(src) if src in ("estop", "arm_driver") and todo in (None, CHECK_ARM, "Try again.")
            else todo) or SOURCE_TODO.get(src) or CHECK_ARM   # (the e-stop's and the driver's own step before ours)
    if not moved:
        did = NOTHING_MOVED
    elif src == "planner":
        did = "The planned move was refused before it started."
    elif src in STOPPED_WHERE:
        did = "The arm stopped where it was."
    else:
        did = None
    if held and moved and near_user is not None and error_code != "already_holding" and todo != CHECK_CUP:
        todo = CUP_HELD_NEAR if near_user else CUP_HELD_AWAY
        if src in CLEAR_FIRST:                       # (the put-down cannot move until that is cleared)
            todo = "%s, then tap Put the drink down." % CLEAR_FIRST[src]
    during = state_line(stage, did, held=held, near_user=bool(near_user) and held)
    return panel(reason, src, during, facts(raw, error_code, error), todo)


def unexpected(error, held=False, near_user=None, stage=None):
    """The failed notice for an exception that is not an EngineError (a bug, a lost service): the same five lines,
    the exception's type in the details, the source unknown unless it was tagged where it was raised."""
    return failure("exception", str(error), held=held, near_user=near_user, stage=stage, error=error)


def stopped_note(held: bool, near_user: bool | None = None, stage=None) -> str:
    """What RunUI.motion's "Stopped. The arm is holding still where it was." adds after a Stop on the screen: the
    source, the step with the cup held and the arm near the face, the details, what to do."""
    todo = (CUP_HELD_NEAR if near_user else CUP_HELD_AWAY) if held else "Start again when you are ready."
    during = state_line(stage, held=held, near_user=bool(near_user))
    return "\n" + "\n".join(("Source: %s" % SOURCES["user"], during, "Details: Stop pressed on the screen",
                             _sentence(todo)))


ALREADY_DOWN = "The cup is already on the table. Nothing moved."
PICK_AGAIN = "Try picking up the cup again, or cancel?"


def pick_retry(error_code, message, tries: int = 1, repeat_at: int = 3, stage=None, error=None, source=None) -> str:
    """In-action retry question after a clean pick-up miss (gripper empty, arm backed clear): the five lines, the
    repeat hint after the first from repeat_at tries in a row, the question last."""
    raw = " ".join(str(message or "").split())
    own = _own(raw)
    reason = own[0] if own else WORDS.get(error_code, ("I couldn't pick up the cup.", None))[0]
    if tries >= repeat_at:
        reason = _sentence(reason) + " " + REPEAT_HINT % tries
    src = source if source in SOURCES else source_of(error_code, error, stage)
    during = state_line(stage or "grasp", "The gripper is empty and the arm backed clear of the cup.")
    told = re.search(r"((?:Move|Turn) the (?:cup|can) about [^.]*\.)", raw)
    ask = (told.group(1) + " " + PICK_AGAIN) if told else PICK_AGAIN
    return panel(reason, src, during, facts(raw, error_code, error), ask)


def sip_failed(message):
    """What went wrong with a sip that ended with the cup back at drink_hold, in plain words (drinking's own words for
    the raw `message`, else delivery_failed's)."""
    raw = " ".join(str(message or "").split())
    own = _own(raw)
    if own:
        return _sentence(own[0])
    if re.search(r"out of reach|IK fails", raw):
        return "I couldn't reach your mouth from where the chair is."
    return _sentence(WORDS["delivery_failed"][0])


def sip_choice(last=None, failed=None, source=None, stage=None):
    """give_sip's question on its own panel (engine.Drinking._ask_sip): before the first sip (`last` None), after one
    ("sip"), after one the user cancelled ("cancelled"), after one the user did not open their mouth for ("declined"),
    or after one that failed with the cup taken back ("failed", its raw message `failed`, its `source` and `stage`:
    the five lines, the question last)."""
    if last == "failed":
        src = source if source in SOURCES else "unknown"
        during = state_line(stage or "sip", "I took the drink back.", held=True)
        return panel(sip_failed(failed), src, during, facts(failed, "delivery_failed"),
                     "Try the sip again, or put the cup down?")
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


# ------------------------------------------------------------------ the vessel's word (drinking.vessel)
_CAN_WORDS = ((r"\b[Tt]urn the cup so its (blue )?handle faces the arm", "Check the can stands upright in view of the arm"),
              (r"\bcup handle\b", "can"), (r"\bcup's handle\b", "can"), (r"\bblue handle\b", "can"),
              (r"\bhandles\b", "cans"), (r"\bhandle\b", "can"), (r"\bcups\b", "cans"), (r"\bcup\b", "can"),
              (r"\bCup\b", "Can"), (r"\bthe can's can\b", "the can"), (r"\bits can\b", "it"))


def vessel_words(text):
    """`text` as the user hears it for the vessel in use: with drinking.vessel can, "can" for the cup and its handle
    (the panels' fixed words were written for the mug). Never in the way: as it is where the setting cannot be read."""
    if not isinstance(text, str):
        return text
    try:
        from rammp_drinking import vessel
        if not vessel.is_can():
            return text
    except Exception:  # noqa: BLE001
        return text
    for p, r in _CAN_WORDS:
        text = re.sub(p, r, text)
    return text


def _said_for_vessel(f):
    import functools

    @functools.wraps(f)
    def g(*a, **kw):
        return vessel_words(f(*a, **kw))
    return g


for _name in ("failure", "unexpected", "pick_retry", "sip_choice", "done", "stopped_note", "sip_failed"):
    globals()[_name] = _said_for_vessel(globals()[_name])
