from fastapi import APIRouter

from src.dependencies.common import CounterRegistryDep
from src.models.counting import CountRequest, CountResponse

router = APIRouter(tags=["counting"])


@router.post("/count")
async def count_tokens(
    request: CountRequest, counters: CounterRegistryDep
) -> CountResponse:
    counter = counters.for_model(request.model)

    return CountResponse(
        model=request.model, count=counter.count_messages(request.messages)
    )
