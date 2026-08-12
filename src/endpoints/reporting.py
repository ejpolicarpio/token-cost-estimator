from datetime import datetime

from fastapi import APIRouter, Query

from src.dependencies.common import ReportingServiceDep
from src.models.reporting import (
    Granularity,
    GroupBy,
    SpendFilter,
    SpendReport,
    SpendSeries,
)

router = APIRouter(tags=["reporting"], prefix="/reports")


@router.get("/spend")
async def spend_by(
    reports: ReportingServiceDep,
    start: datetime,
    end: datetime,
    group_by: GroupBy = GroupBy.CALLER,
    caller: str | None = None,
    endpoint: str | None = None,
    model: str | None = None,
    provider: str | None = None,
    limit: int = Query(default=50, ge=1, le=1000),
) -> SpendReport:
    """Spend broken down one way over [start, end). Most expensive first."""
    return await reports.spend_by(
        group_by,
        start,
        end,
        SpendFilter(caller=caller, endpoint=endpoint, model=model, provider=provider),
        limit,
    )


@router.get("/timeseries")
async def spend_over_time(
    reports: ReportingServiceDep,
    start: datetime,
    end: datetime,
    granularity: Granularity = Granularity.DAY,
    caller: str | None = None,
    endpoint: str | None = None,
    model: str | None = None,
    provider: str | None = None,
) -> SpendSeries:
    return await reports.spend_over_time(
        granularity,
        start,
        end,
        SpendFilter(caller=caller, endpoint=endpoint, model=model, provider=provider),
    )
