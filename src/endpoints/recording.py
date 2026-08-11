from fastapi import APIRouter, HTTPException, Response, status

from src.dependencies.common import RecordingServiceDep
from src.models.recording import RecordedUsage, RecordResponse, UsageEvent

router = APIRouter(tags=["recording"])


@router.post("/usage", status_code=status.HTTP_201_CREATED)
async def record_usage(
    event: UsageEvent, recorder: RecordingServiceDep, response: Response
) -> RecordResponse:
    recorded, created = await recorder.record(event)

    # 200 rather than 201 on a replay: nothing was created, and a client
    # retrying after a timeout should be able to tell.
    if not created:
        response.status_code = status.HTTP_200_OK

    return RecordResponse(recorded=recorded, created=created)


@router.get("/usage/{request_id}")
async def get_usage(request_id: str, recorder: RecordingServiceDep) -> RecordedUsage:
    recorded = await recorder.get(request_id)

    if recorded is None:
        raise HTTPException(status_code=404, detail=f"No usage for {request_id!r}.")

    return recorded
