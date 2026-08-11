from datetime import UTC, datetime

from src.models.recording import RecordedUsage, UsageEvent
from src.repositories.prices import PriceRepository
from src.repositories.usage import UsageRepository
from src.services.pricing import cost_of


class RecordingService:
    """Prices a request that has already run, and stores the result.

    The cost is computed once, here, and written to the row. It is deliberately
    not recomputed on read: prices change, and a report of last month that
    changes when a new price is published is not a report.

    The rates used are stored alongside it, so the row can be audited without
    the price sheet -- and so an edited sheet is detectable rather than
    silently rewriting history.
    """

    def __init__(self, prices: PriceRepository, usage: UsageRepository) -> None:
        self._prices = prices
        self._usage = usage

    async def record(self, event: UsageEvent) -> tuple[RecordedUsage, bool]:
        occurred_at = event.occurred_at or datetime.now(UTC)

        # Priced against when the request happened, not when it was recorded.
        price = await self._prices.price_for(event.model, occurred_at.date())
        cost = cost_of(event.usage, price)

        return await self._usage.record(
            RecordedUsage.build(event, price, cost, occurred_at)
        )

    async def get(self, request_id: str) -> RecordedUsage | None:
        return await self._usage.get(request_id)
