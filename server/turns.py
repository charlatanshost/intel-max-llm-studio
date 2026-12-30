"""
Who may use the loaded model right now: several chats together, or one task alone.

A compressed model can answer as many chats at once as it was loaded for. Full-size models
answer one. Unloading and the speed check need the model to themselves.
"""

import threading
from contextlib import contextmanager


class Turns:
    def __init__(self):
        self._changed = threading.Condition()
        self._active = {}           # model -> chats being answered
        self._waiting = 0           # chats waiting for their turn
        self._alone = False         # a task has the model to itself
        self._alone_waiting = 0

    @contextmanager
    def chat(self, limit: int = 1, model=None):
        """One chat, next to at most `limit` - 1 others with the same model. May be left from another thread."""
        with self._changed:
            self._waiting += 1
            try:
                # Tasks that need the model alone go first, or new chats could keep them waiting forever.
                self._changed.wait_for(
                    lambda: not self._alone and not self._alone_waiting and self._active.get(model, 0) < max(1, limit))
                self._active[model] = self._active.get(model, 0) + 1
            finally:
                self._waiting -= 1
        try:
            yield
        finally:
            with self._changed:
                self._active[model] -= 1
                if not self._active[model]:
                    del self._active[model]
                self._changed.notify_all()

    @contextmanager
    def alone(self):
        with self._changed:
            self._alone_waiting += 1
            try:
                self._changed.wait_for(lambda: not self._alone and not self._active)
                self._alone = True
            finally:
                self._alone_waiting -= 1
        try:
            yield
        finally:
            with self._changed:
                self._alone = False
                self._changed.notify_all()

    def counts(self) -> dict:
        with self._changed:
            return {"active": sum(self._active.values()), "waiting": self._waiting}
