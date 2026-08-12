from datetime import UTC, datetime
from decimal import Decimal

from loguru import logger

from src.models.alerts import Alert
from src.models.budgets import Budget
from src.repositories.alerts import AlertRepository
from src.repositories.budgets import BudgetRepository
from src.repositories.usage import UsageRepository
from src.services.budgets import resolved_scope, window_for
from src.services.notifications import Notifier

#: The limit itself is always a threshold; the budget's warn ratio is the other.
LIMIT_RATIO = Decimal(1)


def thresholds_for(budget: Budget) -> list[Decimal]:
    """Ascending, de-duplicated, so a budget whose warn ratio is 1.0 does not
    raise the same alert twice under two names."""
    return sorted({budget.warn_at_ratio, LIMIT_RATIO})


def crossed(spent: Decimal, budget: Budget, threshold: Decimal) -> bool:
    return spent >= budget.limit_amount * threshold


class AlertService:
    """Raises an alert the first time a threshold is crossed in a period.

    The naive version -- notify whenever spend exceeds the threshold -- fires
    on every subsequent request, because spend stays above it for the rest of
    the period. Recording the crossing is what turns a condition that stays
    true into an event that happens once.
    """

    def __init__(
        self,
        budgets: BudgetRepository,
        usage: UsageRepository,
        alerts: AlertRepository,
        notifier: Notifier,
    ) -> None:
        self._budgets = budgets
        self._usage = usage
        self._alerts = alerts
        self._notifier = notifier

    async def evaluate(
        self,
        caller: str,
        endpoint: str,
        model: str,
        at: datetime | None = None,
    ) -> list[Alert]:
        """Check every budget covering this request. Returns only new alerts."""
        moment = at or datetime.now(UTC)
        raised: list[Alert] = []

        for budget in await self._budgets.for_request(caller, endpoint, model):
            raised.extend(
                await self._evaluate_budget(budget, caller, endpoint, model, moment)
            )

        return raised

    async def _evaluate_budget(
        self,
        budget: Budget,
        caller: str,
        endpoint: str,
        model: str,
        at: datetime,
    ) -> list[Alert]:
        window_start, window_end = window_for(budget.period, at)
        scope = resolved_scope(budget.scope, caller, endpoint, model)
        spent = await self._usage.spend(scope, window_start, window_end)

        raised = []

        for threshold in thresholds_for(budget):
            if not crossed(spent, budget, threshold):
                # Ascending order, so nothing above this is crossed either.
                break

            alert = Alert(
                scope=scope,
                period=budget.period,
                window_start=window_start,
                threshold_ratio=threshold,
                budget_name=budget.name,
                limit_amount=budget.limit_amount,
                spent=spent,
                currency=budget.currency,
                triggered_at=at,
            )

            if await self._alerts.raise_once(alert):
                await self._notify(alert)
                raised.append(alert)

        return raised

    async def _notify(self, alert: Alert) -> None:
        """Best effort: the crossing is already recorded, so a failed delivery
        must not make the caller's request fail too."""
        try:
            await self._notifier.send(alert)
        except Exception:
            logger.opt(exception=True).error(
                "alert recorded but not delivered: {}", alert.summary()
            )
