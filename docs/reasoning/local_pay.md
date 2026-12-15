# How pay responds to the job market

**Parameter:** `wages.response` · **Value:** 0.01 · **Range:** 0 to 0.02

## What it means

Each quarter, pay in a state and occupation moves by this much for every 100% change in openings per job-seeker, compared with the same quarter without changes. At 0.01, if there are half as many openings per job-seeker as usual, pay falls 0.5% below where it would have been that quarter. If that lasts a year, it is about 2% lower.

## Reasoning

1. **Pay is set rarely.** Most workers' pay is reviewed about once a year, so only about a quarter of it can move in any one quarter.
2. **Employers seldom cut the pay of people they keep.** It harms effort and goodwill. In a weak market pay mostly rises more slowly than it would have, which limits how fast it can fall behind.
3. **So one year of a very weak market should move pay by a few percent, not by tens of percent.** At 0.05 the same year would lower pay by 10%, and five years by 40%, which contradicts the second point. At 0.01, five years lower it by about 10%.
4. **Zero is possible.** Contracts, minimum wages and national pay scales can stop local pay from moving at all. The top of the range is twice the central value.

## Limits

One value covers every occupation. Minimum wages are applied separately, and a small market's pressure on pay is capped at the equivalent of twice the usual openings per job-seeker. Sensitivity runs show how much this matters.
