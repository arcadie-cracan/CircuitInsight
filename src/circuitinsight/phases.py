"""Stage names a long computation announces through its note callback.

A lowest-order solve is three computations in a row: a pursuit that
removes reactances, a solve of the pruned model, and a simplification.
Progress units alone cannot say which one is running, and the GUI read
the pursuit's units as a solver's evaluations and everything after them
as its reconstruction (field report: a 13 s Tian combination shown as
"reconstructing" against a projection taken from the pursuit). A note
"phase: <name>" names the stage instead; the GUI shows the name on the
progress bar and logs the change. Units that arrive in the SOLVING
stage, or before any stage is named, are a solver's evaluations; in any
other stage they count that stage's own work.
"""
from __future__ import annotations

PREFIX = "phase: "

PRUNING = "pruning reactances"
SOLVING = "solving"
COMBINING = "combining"
SIMPLIFYING = "simplifying"
STABILITY = "stability conditions"
DESIGNER_FORM = "writing the designer form"


def announce(note, name: str) -> None:
    """Name the stage that starts now, if anyone is listening."""
    if note is not None:
        note(PREFIX + name)


def parse(message: str) -> str | None:
    """The stage a note names, or None for an ordinary note."""
    if isinstance(message, str) and message.startswith(PREFIX):
        return message[len(PREFIX):].strip() or None
    return None
