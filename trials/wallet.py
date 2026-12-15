"""A spending limit for work that costs money."""


class Wallet:
    """Stops paid work at a limit. Asks before each call, and counts after it."""

    def __init__(self, limit: float) -> None:
        self.limit, self.spent = limit, 0.0

    def can_spend(self, most: float = 0.0) -> bool:
        return self.spent + most < self.limit

    def pay(self, dollars: float) -> None:
        self.spent += dollars
