# The shape of AI adoption over time

**Parameter:** `adoption.steepness` · **Value:** 8 · **Range:** 4 to 12

## What it means

Adoption rises along an S-curve: slowly at first, fastest in the middle, then slowly again. The scenario chooses how many years the rise takes. This parameter sets its shape: how much faster the busiest moment is than the average. It is the curve's steepness per quarter times the number of quarters to the peak.

| Value | Busiest moment, against the average |
| --- | --- |
| 4 | 1.3 times |
| 8 | 2.1 times |
| 12 | 3.0 times |

## Reasoning

1. **The rise isn't even.** Few companies move first, because they have nobody to copy and the tools are unfamiliar. Once others have shown that it works, many move together. The last ones are held back by contracts, old systems or small size.
2. **The busiest moment is well above the average, but not by many times.** Companies differ in budgets, staff and systems, so they can't all move in the same few months. That rules out a curve that is nearly a single jump.
3. **About twice the average is the middle of what those two points allow.** At a value near zero the rise would be a straight line, which contradicts the first point. Above about 12, most of the change would fall in a third of the time, which strains the second.
4. **The shape doesn't depend on the speed.** A faster rise squeezes the same pattern into less time. With a fixed steepness per quarter, a two-year rise would be almost a straight line and a ten-year rise almost a jump, for no economic reason.

## Limits

This is a judgement, not a measurement. It affects when changes happen within the rise, not how far adoption goes. Sensitivity runs show how much it matters.
