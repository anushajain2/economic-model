# Retraining for another occupation

| Parameter | Value | Range |
| --- | --- | --- |
| `retraining.scarcity` | 0.8 | 0.5 to 0.95 |
| `retraining.quarters` | 4 | 2 to 6 |

## What they mean

People out of work consider retraining only where openings per job-seeker, in the jobs people like them usually move to, are below this share of normal. Retraining then takes this many quarters, and opens up occupations that use similar skills.

## Reasoning

1. **Nobody retrains while their usual jobs are easy to find.** Retraining costs months without pay. So the first value must be below 1.
2. **A fifth fewer openings per job-seeker is clearly worse than usual.** Finding work then takes roughly a quarter longer. Smaller changes happen in ordinary years and are hard to see from one person's search.
3. **The occupations it opens up use similar skills,** so it takes a certificate or a short course, not a degree. A course of one school year is the middle case: two quarters covers short certificates and six covers longer ones.

## Limits

One length covers every occupation. How many people choose to retrain isn't set here: that comes from the household behaviour rules.
