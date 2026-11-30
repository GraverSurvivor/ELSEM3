"""The Studio's login: who may open the app through its public link.

The shared database has its own password (inside DATABASE_URL), but the app itself had none: anyone with the
gradio.live link could open My models, read the saved questions and delete runs. Now the Studio asks for a login
whenever one is set up, from the environment (Colab / Kaggle secrets), never from the code or the screen:

    FAIRGATE_USERS     "asha:first-password,ravi:second-password"   one login per person, or
    FAIRGATE_PASSWORD  "one-shared-password"                         any name, this password

Passwords are compared in constant time and never printed. The Ship screen's API (/fairgate/v1/...) keeps its own
keys; this login is for the screens.
"""

from __future__ import annotations

import hmac
import os
import secrets
from typing import Callable

MESSAGE = "FairGate Studio: log in with the name and password your team set up."


def _users(spec: str) -> dict[str, str]:
    users = {}
    for entry in (spec or "").split(","):
        name, sep, password = entry.strip().partition(":")
        if sep and name.strip() and password:
            users[name.strip().lower()] = password
    return users


def login_check(environ=None) -> Callable[[str, str], bool] | None:
    """A Gradio `auth` function from the environment, or None when no login is set up."""
    env = os.environ if environ is None else environ
    users, shared = _users(env.get("FAIRGATE_USERS", "")), env.get("FAIRGATE_PASSWORD", "")
    if not users and not shared:
        return None

    def check(username: str, password: str) -> bool:
        name, given = (username or "").strip().lower(), (password or "").encode()
        if users:
            expected = users.get(name)
            # compare against something even for an unknown name, so the time taken doesn't tell names apart
            ok = hmac.compare_digest(given, (expected or "\0").encode())
            return expected is not None and ok
        return bool(name) and hmac.compare_digest(given, shared.encode())

    return check


def describe(check, share: bool) -> str:
    """One start-up line about the login (never the password)."""
    if check is not None:
        return "[login] the app asks for a name and password"
    if share:
        return ("[login] WARNING: no login is set up, so anyone with the public link can open the app, its saved "
                "questions and My models. Set FAIRGATE_PASSWORD (or FAIRGATE_USERS) as a secret.")
    return "[login] none (this computer only)"


def for_launch(share: bool, environ=None) -> tuple[Callable[[str, str], bool] | None, str]:
    """The login the app starts with, and the start-up line about it.

    A public link (--share) always gets a login: from FAIRGATE_USERS / FAIRGATE_PASSWORD when they reached the
    app, otherwise a one-time password made for this session and printed once in the output (only the person
    who started the app sees it), so a missing or misspelt secret can never leave the link open."""
    check = login_check(environ)
    if check is not None or not share:
        return check, describe(check, share)
    password = secrets.token_urlsafe(9)
    return (login_check({"FAIRGATE_PASSWORD": password}),
            "[login] no FAIRGATE_PASSWORD secret reached the app, so this session has its own password.\n"
            f"[login]   log in with any name and the password:  {password}\n"
            "[login]   (to choose your own, add the FAIRGATE_PASSWORD secret with notebook access on, then rerun)")
