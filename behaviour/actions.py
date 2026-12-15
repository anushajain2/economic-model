"""What a household can choose in each situation, as the language model must answer."""

from typing import Annotated, Self

from pydantic import Field, model_validator
from ripple_engine.conventions import PLAN_QUARTERS, SPELL_QUARTERS, CategoryGroup, Situation
from ripple_engine.types import NonEmpty, Record

DEEPEST_CUT = 0.95  # nobody stops a whole kind of spending
_ROUNDING = 1e-9
Share = Annotated[float, Field(ge=0, le=1)]
Cut = Annotated[float, Field(ge=0, le=DEEPEST_CUT)]
Cuts = Annotated[tuple[Cut, ...], Field(min_length=PLAN_QUARTERS, max_length=PLAN_QUARTERS)]
Plan = Annotated[tuple[Share, ...], Field(min_length=PLAN_QUARTERS, max_length=PLAN_QUARTERS)]
Path = Annotated[tuple[Share, ...], Field(min_length=SPELL_QUARTERS, max_length=SPELL_QUARTERS)]


class CutShare(Record):
    """Share of each kind of spending that is cut, in each of four quarters."""

    eating_out: Cuts
    travel_and_entertainment: Cuts
    big_purchases: Cuts
    other_flexible: Cuts
    groceries: Cuts
    transport: Cuts

    def in_order(self) -> list[Cuts]:
        """By `CategoryGroup`."""
        return [
            getattr(self, group.name.lower())
            for group in CategoryGroup
            if group < CategoryGroup.HOUSING
        ]


class Choice(Record):
    reasoning: Annotated[NonEmpty, Field(max_length=2_500)]


class Waits(Choice):
    """Spending put off or cut."""

    cut_share: CutShare


class Copes(Waits):
    """Less money coming in, and someone else at home who could earn more."""

    partner_more_hours: Share
    partner_start_search: Share


class LosesJob(Copes):
    """An earner is out of work."""

    reservation: Path
    stop_search: Path
    retrain: Share
    move: Share
    early_claim: Share

    @model_validator(mode="after")
    def _never_fussier(self) -> Self:
        if any(
            b > a + _ROUNDING for a, b in zip(self.reservation, self.reservation[1:], strict=False)
        ):
            raise ValueError("the lowest pay accepted can't rise with time out of work")
        return self


class SpendsOnce(Choice):
    """One payment: what is spent of it can't be more than all of it."""

    spend_share: Plan

    @model_validator(mode="after")
    def _at_most_all(self) -> Self:
        if sum(self.spend_share) > 1 + _ROUNDING:
            raise ValueError("shares of one payment can't add up to more than 1")
        return self


class SpendsRegularly(Choice):
    """A payment every month: the share of each quarter's money that is spent in it."""

    spend_share: Plan


# Situations the language model is asked about. Nothing extra happens in the others: refusing a
# job and being able to retrain are part of being out of work, and tax law for households
# doesn't change in any scenario.
ANSWERS: dict[Situation, type[Choice]] = {
    Situation.MAIN_EARNER_LAID_OFF: LosesJob,
    Situation.SECOND_EARNER_LAID_OFF: LosesJob,
    Situation.HOURS_OR_PAY_CUT: Copes,
    Situation.BENEFITS_ENDING: Copes,
    Situation.PRICES_FALL: Waits,
    Situation.ONE_OFF_PAYMENT: SpendsOnce,
    Situation.REGULAR_PAYMENT: SpendsRegularly,
}

_CUTS = (
    f'"cut_share": for each of eating_out, travel_and_entertainment, big_purchases, '
    f"other_flexible, groceries and transport, a list of {PLAN_QUARTERS} numbers from 0 to "
    f"{DEEPEST_CUT}: the share of usual spending cut in the 1st, 2nd, 3rd and 4th quarter. "
    "Housing, insurance, medicine, school costs and debt payments aren't on the list, because "
    "they can't be cut within a year."
)
_PARTNER = (
    '"partner_more_hours": chance from 0 to 1, each quarter, that another adult at home who works '
    "part time takes on more hours. 0 if there is none.\n"
    '"partner_start_search": chance from 0 to 1, each quarter, that another adult at home who '
    "isn't working starts looking for work. 0 if there is none."
)
_SEARCH = (
    f'"reservation": a list of {SPELL_QUARTERS} numbers from 0 to 1, for the 1st to the '
    f"{SPELL_QUARTERS}th quarter out of work: the lowest pay they would accept, as a share of old "
    "pay. It can't rise over time.\n"
    f'"stop_search": a list of {SPELL_QUARTERS} chances from 0 to 1 that they give up looking in '
    "that quarter.\n"
    '"retrain": chance from 0 to 1, each quarter, of starting a training course for another kind '
    "of work, if one is open to them.\n"
    '"move": chance from 0 to 1, each quarter, of moving to another state for work.\n'
    '"early_claim": chance from 0 to 1, each quarter, of claiming a Social Security pension early. '
    "It must be 0 for anyone under 62."
)
ACTIONS: dict[type[Choice], str] = {
    Waits: _CUTS,
    Copes: f"{_CUTS}\n{_PARTNER}",
    LosesJob: f"{_CUTS}\n{_PARTNER}\n{_SEARCH}",
    SpendsOnce: f'"spend_share": a list of {PLAN_QUARTERS} numbers: the share of the payment spent '
    "in the 1st, 2nd, 3rd and 4th quarter. Together at most 1. What isn't spent is saved or "
    "pays off debt.",
    SpendsRegularly: f'"spend_share": a list of {PLAN_QUARTERS} numbers from 0 to 1: the share of '
    "that quarter's extra money that is spent in the 1st, 2nd, 3rd and 4th quarter after it "
    "starts. What isn't spent is saved or pays off debt.",
}
