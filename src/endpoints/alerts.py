from fastapi import APIRouter, Query

from src.dependencies.common import AlertRepositoryDep
from src.models.alerts import Alert

router = APIRouter(tags=["alerts"], prefix="/alerts")


@router.get("")
async def list_alerts(
    alerts: AlertRepositoryDep, limit: int = Query(default=50, ge=1, le=500)
) -> list[Alert]:
    return await alerts.recent(limit)
