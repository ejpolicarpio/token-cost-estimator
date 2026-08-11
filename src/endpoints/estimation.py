from fastapi import APIRouter

from src.dependencies.common import EstimationServiceDep
from src.models.estimation import Estimate, EstimateRequest

router = APIRouter(tags=["estimation"])


@router.post("/estimate")
async def estimate(
    request: EstimateRequest, estimator: EstimationServiceDep
) -> Estimate:
    return await estimator.estimate(
        model=request.model,
        messages=request.messages,
        max_tokens=request.max_tokens,
        expected_completion_tokens=request.expected_completion_tokens,
        as_of=request.as_of,
    )
