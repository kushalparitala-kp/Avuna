"""rate_limit.py — counts recent questions so nobody can use up the API quota."""

import threading
import time
from collections import deque


class RateLimiter:
    """Allows at most `limit` questions in any `window` seconds."""

    def __init__(self, limit: int, window: int):
        self.limit = limit
        self.window = window
        self.times = deque()  # when each recent question was asked, oldest first
        self.lock = threading.Lock()  # visitors run in separate threads, so take turns

    def try_add(self) -> int:
        """Count one question and return 0, or return how many seconds to wait."""
        now = time.monotonic()
        with self.lock:
            # Forget questions that are older than the window
            while self.times and now - self.times[0] >= self.window:
                self.times.popleft()
            if len(self.times) >= self.limit:
                return int(self.window - (now - self.times[0])) + 1
            self.times.append(now)
            return 0

    def undo(self):
        """Take back the latest question, if it was counted but never asked."""
        with self.lock:
            if self.times:
                self.times.pop()
