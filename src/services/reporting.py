from datetime import datetime

from src.models.reporting import (
    Granularity,
    GroupBy,
    SpendFilter,
    SpendReport,
    SpendSeries,
)
from src.repositories.usage import UsageRepository


class ReportingService:
    """Reads recorded spend. Never recomputes it.

    Costs were priced once, at record time, against the price that applied
    then. Re-pricing here would make a report of last month change whenever a
    new price sheet is published, which is the failure phase 4 exists to
    prevent.

    Amounts are exact Decimals. Rounding each row before summing would
    reintroduce the phase 2 error one layer up: a thousand rows at $0.000065
    is $0.065, and a thousand rows rounded to the cent is $0.00.
    """

    def __init__(self, usage: UsageRepository) -> None:
        self._usage = usage

    async def spend_by(
        self,
        group_by: GroupBy,
        start: datetime,
        end: datetime,
        filters: SpendFilter | None = None,
        limit: int = 50,
    ) -> SpendReport:
        rows, total, requests = await self._usage.spend_by(
            group_by, start, end, filters or SpendFilter(), limit
        )

        return SpendReport(
            group_by=group_by,
            start=start,
            end=end,
            rows=rows,
            total_cost=total,
            total_requests=requests,
        )

    async def spend_over_time(
        self,
        granularity: Granularity,
        start: datetime,
        end: datetime,
        filters: SpendFilter | None = None,
    ) -> SpendSeries:
        buckets = await self._usage.spend_over_time(
            granularity, start, end, filters or SpendFilter()
        )

        return SpendSeries(
            granularity=granularity, start=start, end=end, buckets=buckets
        )
