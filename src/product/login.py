"""The Studio's login: who may open the app through its public link.

The shared database has its own password (inside DATABASE_URL); this login guards the screens. Set from the
environment (Colab / Kaggle secrets), never from the code or the screen:

    FAIRGATE_USERS     "asha:first-password,ravi:second-password"   one login per person, or
    FAIRGATE_PASSWORD  "one-shared-password"   with FAIRGATE_USERNAME (default "fairgate"): both must match

Both the name and the password are checked, in constant time. After 5 wrong tries for a name, or 20 in all,
logins are refused for 5 minutes, and every wrong try waits a second, so a password can't be guessed by brute
force through the public link. A public link without any secret gets a one-time password, printed once.
Passwords are never printed or written; the Ship screen's API keeps its own keys.
"""

from __future__ import annotations

import hmac
import os
import secrets
import threading
import time
from typing import Callable

MESSAGE = "FairGate Studio: log in with the username and password your team set up."
DEFAULT_USERNAME = "fairgate"
MAX_TRIES_PER_NAME, MAX_TRIES_ALL, WINDOW_S, LOCK_S, FAIL_DELAY_S = 5, 20, 600, 300, 1.0


def _users(spec: str) -> dict[str, str]:
    users = {}
    for entry in (spec or "").split(","):
        name, sep, password = entry.strip().partition(":")
        if sep and name.strip() and password:
            users[name.strip().lower()] = password
    return users


def _same(given: str, expected: str) -> bool:
    return hmac.compare_digest((given or "").encode(), (expected or "").encode())


class _Limiter:
    """Wrong tries per name and in all, in a sliding window; a lock-out after too many."""

    def __init__(self, clock=time.monotonic):
        self.clock, self.lock = clock, threading.Lock()
        self.fails: dict[str, list[float]] = {}
        self.locked_until: dict[str, float] = {}

    def blocked(self, name: str) -> bool:
        now = self.clock()
        with self.lock:
            return any(self.locked_until.get(k, 0) > now for k in (name, "*"))

    def failed(self, name: str) -> None:
        now = self.clock()
        with self.lock:
            for key, limit in ((name, MAX_TRIES_PER_NAME), ("*", MAX_TRIES_ALL)):
                recent = [t for t in self.fails.get(key, []) if now - t < WINDOW_S] + [now]
                self.fails[key] = recent
                if len(recent) >= limit:
                    self.locked_until[key], self.fails[key] = now + LOCK_S, []


def login_check(environ=None, delay: float = FAIL_DELAY_S, clock=time.monotonic) -> Callable[[str, str], bool] | None:
    """A Gradio `auth` function from the environment, or None when no login is set up."""
    env = os.environ if environ is None else environ
    users = _users(env.get("FAIRGATE_USERS", ""))
    shared = env.get("FAIRGATE_PASSWORD", "")
    if not users and not shared:
        return None
    if not users:
        users = {(env.get("FAIRGATE_USERNAME") or DEFAULT_USERNAME).strip().lower(): shared}
    limiter = _Limiter(clock)

    def check(username: str, password: str) -> bool:
        name = (username or "").strip().lower()
        if limiter.blocked(name):
            return False
        expected = users.get(name)
        ok = _same(password, expected if expected is not None else "\0" * 16) and expected is not None
        if not ok:
            limiter.failed(name)
            if delay:
                time.sleep(delay)
        return ok

    return check


def describe(check, share: bool, environ=None) -> str:
    """One start-up line about the login (never the password)."""
    env = os.environ if environ is None else environ
    if check is not None:
        if env.get("FAIRGATE_USERS"):
            return "[login] the app asks for a username and password (one login per person, FAIRGATE_USERS)"
        name = (env.get("FAIRGATE_USERNAME") or DEFAULT_USERNAME).strip()
        weak = len(env.get("FAIRGATE_PASSWORD", "")) < 8
        return (f"[login] the app asks for a username and password: username \"{name}\""
                + ("\n[login] WARNING: FAIRGATE_PASSWORD is shorter than 8 characters; choose a longer one" if weak else ""))
    if share:
        return ("[login] WARNING: no login is set up, so anyone with the public link can open the app. "
                "Set FAIRGATE_PASSWORD (or FAIRGATE_USERS) as a secret.")
    return "[login] none (this computer only)"


def for_launch(share: bool, environ=None) -> tuple[Callable[[str, str], bool] | None, str]:
    """The login the app starts with, and the start-up line about it. A public link always gets one: from the
    secrets when they reached the app, else a one-time password printed once in the output."""
    env = dict(os.environ if environ is None else environ)
    check = login_check(env)
    if check is not None or not share:
        return check, describe(check, share, env)
    password = secrets.token_urlsafe(12)
    env = {"FAIRGATE_PASSWORD": password, "FAIRGATE_USERNAME": env.get("FAIRGATE_USERNAME") or DEFAULT_USERNAME}
    return (login_check(env),
            "[login] no FAIRGATE_PASSWORD secret reached the app, so this session has its own password.\n"
            f"[login]   username: {env['FAIRGATE_USERNAME']}   password: {password}\n"
            "[login]   (to choose your own, add the FAIRGATE_PASSWORD secret with notebook access on, then rerun)")


# Every opening of the link asks again. Gradio keeps a login cookie, so without this a browser that logged in once
# would walk straight in next time. The page's own script keeps a per-tab marker in sessionStorage (it dies with the
# tab): a newly opened tab or window has none, so it signs this browser out (only this session: all_session=false,
# other people stay logged in) and the login box shows. The reload Gradio does right after a login is let through.
LOGIN_EACH_VISIT_HEAD = """<script>
(function () {
  try {
    var key = "fairgate-login", state = sessionStorage.getItem(key);
    var nav = (performance.getEntriesByType && performance.getEntriesByType("navigation")[0]) || {};
    var out = function () {
      sessionStorage.setItem(key, "signing-out");
      window.location.replace((window.location.pathname.replace(/\\/+$/, "") || "") + "/logout?all_session=false");
    };
    // Gradio reloads the page after a login; a newly opened tab never starts with a reload.
    var justLoggedIn = nav.type === "reload" || (document.referrer &&
      new URL(document.referrer).origin === window.location.origin);
    if (state === "signing-out" || state === "in" || justLoggedIn) { sessionStorage.setItem(key, "in"); return; }
    out();
  } catch (e) { /* no sessionStorage: the cookie login still applies */ }
})();
</script>"""
