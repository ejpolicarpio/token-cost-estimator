from typing import Protocol

from loguru import logger

from src.models.alerts import Alert


class Notifier(Protocol):
    """Where an alert goes once it has been decided to be new."""

    async def send(self, alert: Alert) -> None: ...


class LoggingNotifier:
    """The default. Delivery to Slack, email or a webhook slots in here without
    touching the logic that decides whether to send."""

    async def send(self, alert: Alert) -> None:
        log = logger.error if alert.breached else logger.warning
        log("budget alert: {}", alert.summary())


class CollectingNotifier:
    """For tests, and for asserting on what would have been sent."""

    def __init__(self) -> None:
        self.sent: list[Alert] = []

    async def send(self, alert: Alert) -> None:
        self.sent.append(alert)
