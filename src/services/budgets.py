from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from src.models.budgets import (
    Budget,
    BudgetDecision,
    BudgetVerdict,
    Enforcement,
    Outcome,
    Period,
    Scope,
    ScopeType,
)
from src.models.counting import Message
from src.models.estimation import Estimate
from src.repositories.budgets import BudgetRepository
from src.repositories.usage import UsageRepository
from src.services.clock import Clock
from src.services.estimation import EstimationService

#: Worst to best, for combining verdicts.
SEVERITY = {
    Outcome.DENY: 3,
    Outcome.INDETERMINATE: 2,
    Outcome.WARN: 1,
    Outcome.ALLOW: 0,
}


def window_for(period: Period, at: datetime) -> tuple[datetime, datetime]:
    """The half-open [start, end) window `at` falls in, in UTC.

    Half-open so an instant belongs to exactly one window: a request at exactly
    midnight counts once, in the new day, rather than in both or neither.
    """
    moment = at.astimezone(UTC)
    midnight = moment.replace(hour=0, minute=0, second=0, microsecond=0)

    if period is Period.DAILY:
        return midnight, midnight + timedelta(days=1)

    if period is Period.WEEKLY:
        start = midnight - timedelta(days=moment.weekday())
        return start, start + timedelta(days=7)

    start = midnight.replace(day=1)
    # Adding a month means landing in the next one and snapping back to its
    # first, because months have no fixed length.
    end = (start + timedelta(days=32)).replace(day=1)

    return start, end


def judge(
    budget: Budget,
    spent: Decimal,
    projected: Decimal | None,
    window: tuple[datetime, datetime],
) -> BudgetVerdict:
    """Decide one budget's verdict. Pure: no clock, no database.

    `projected` is what this request could add. For a hard limit it must be a
    *ceiling* -- checking against a floor or a forecast would approve requests
    that then blow the budget. A request with no ceiling therefore cannot be
    guaranteed, so a hard limit returns INDETERMINATE rather than pretending.
    """
    limit = budget.limit_amount
    warn_at = limit * budget.warn_at_ratio

    def verdict(outcome: Outcome, reason: str) -> BudgetVerdict:
        return BudgetVerdict(
            budget=budget,
            window_start=window[0],
            window_end=window[1],
            spent=spent,
            projected=projected,
            outcome=outcome,
            reason=reason,
        )

    if projected is None:
        if budget.enforcement is Enforcement.HARD:
            return verdict(
                Outcome.INDETERMINATE,
                "request has no ceiling, so a hard limit cannot be guaranteed; "
                "set max_tokens",
            )

        # A soft limit is advisory, so an unbounded request is judged on what
        # has already been spent.
        return verdict(
            Outcome.WARN if spent >= warn_at else Outcome.ALLOW,
            f"spent {spent} of {limit} so far",
        )

    total = spent + projected

    if total > limit:
        return verdict(
            Outcome.DENY if budget.enforcement is Enforcement.HARD else Outcome.WARN,
            f"{spent} spent plus at most {projected} exceeds the {limit} limit",
        )

    if total >= warn_at:
        return verdict(
            Outcome.WARN,
            f"{total} of {limit} is at or above the {budget.warn_at_ratio} threshold",
        )

    return verdict(Outcome.ALLOW, f"{total} of {limit} used")


def combine(verdicts: Sequence[BudgetVerdict]) -> Outcome:
    """The most restrictive verdict wins.

    A request allowed by the caller's budget and denied by the global one is
    denied: budgets constrain, they do not vote.
    """
    if not verdicts:
        return Outcome.ALLOW

    return max((v.outcome for v in verdicts), key=lambda o: SEVERITY[o])


class BudgetService:
    def __init__(
        self,
        budgets: BudgetRepository,
        usage: UsageRepository,
        estimator: EstimationService,
        clock: Clock,
    ) -> None:
        self._budgets = budgets
        self._usage = usage
        self._estimator = estimator
        self._clock = clock

    async def check(
        self,
        caller: str,
        endpoint: str,
        model: str,
        messages: Sequence[Message],
        max_tokens: int | None = None,
        expected_completion_tokens: int | None = None,
        now: datetime | None = None,
    ) -> BudgetDecision:
        at = now or datetime.now(UTC)

        estimate = await self._estimator.estimate(
            model,
            messages,
            max_tokens=max_tokens,
            expected_completion_tokens=expected_completion_tokens,
            as_of=at.date(),
        )

        applicable = await self._budgets.for_request(caller, endpoint, model)
        verdicts = [
            await self._verdict_for(budget, caller, endpoint, model, estimate, at)
            for budget in applicable
        ]

        return BudgetDecision(
            outcome=combine(verdicts), estimate=estimate, verdicts=verdicts
        )

    async def _verdict_for(
        self,
        budget: Budget,
        caller: str,
        endpoint: str,
        model: str,
        estimate: Estimate,
        at: datetime,
    ) -> BudgetVerdict:
        window = window_for(budget.period, at)
        scope = _resolved_scope(budget.scope, caller, endpoint, model)
        spent = await self._usage.spend(scope, *window)

        return judge(budget, spent, estimate.max_total, window)


def _resolved_scope(scope: Scope, caller: str, endpoint: str, model: str) -> Scope:
    """A budget's scope names a dimension; this fills in the request's value.

    A budget scoped to `caller` with no value applies to every caller
    individually, so the spend query must be filtered to *this* caller rather
    than summed across all of them.
    """
    if scope.value is not None or scope.type is ScopeType.GLOBAL:
        return scope

    value = {
        ScopeType.CALLER: caller,
        ScopeType.ENDPOINT: endpoint,
        ScopeType.MODEL: model,
    }[scope.type]

    return Scope(type=scope.type, value=value)
