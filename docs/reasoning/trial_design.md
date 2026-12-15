# How the AI trials are set up

**Parameters:** `trials.time_limit` · `trials.cost_limit`

| Parameter | Central | Range |
| --- | --- | --- |
| Minutes allowed for one attempt | 30 | 15 to 60 |
| Dollars allowed for one attempt | 5 | 2 to 10 |

## Reasoning

1. **Time.** Each sample is meant to take a person between half an hour and two hours. A system that needs longer than half an hour is no faster than the person, so waiting any longer would not change the result.
2. **Cost.** An hour of work costs an employer tens of dollars. AI that costs more than a few dollars for a piece of work saves little money, and a runaway attempt shouldn't use up the budget.
3. **Hitting a limit ends the attempt, and what exists by then is still graded.** That is what would happen at work.

The shares of people's answers mixed into grading (about a tenth), and of outputs people grade as well as an AI (a quarter), balance cost against the chance of missing a grader who is too kind.
