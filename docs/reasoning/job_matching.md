# How job-seekers and openings turn into hires

**Parameter:** `matching.elasticity` · **Value:** 0.5 · **Range:** 0.3 to 0.7

## What it means

In each state and occupation, hires depend on how many people are looking and how many jobs are open. This parameter is the weight on people looking; the rest is the weight on openings. At 0.5, 1% more job-seekers means 0.5% more hires, and so does 1% more openings.

## Reasoning

1. **Both sides matter.** With no openings nobody is hired however many people look, and the other way round. That rules out 0 and 1.
2. **Extra people on either side help less and less.** They compete with each other for the same jobs or the same applicants. So each weight is below 1, and doubling both sides doubles hires: the two weights add up to 1.
3. **Equal weights are the neutral choice.** Nothing in this reasoning says which side is usually harder to find, so neither gets more weight.
4. **The range covers either side mattering about twice as much as the other.**

## Limits

One value covers every occupation and state. How easily people find work overall isn't set here: that is worked out so that normal hiring keeps employment steady when nothing changes.
