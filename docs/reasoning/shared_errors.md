# How far errors go the same way

**Parameters:** `uncertainty.saving_link` · `uncertainty.behaviour_link`

| Parameter | Central |
| --- | --- |
| Link between errors for similar kinds of work | 0.5 |
| Link between errors in reasoned behaviour | 0.5 |

## What they mean

Each uncertainty run draws new values for what AI saves on each activity and for what each kind of household does. With a link of 0, every draw is independent: too high for one is likely to be balanced by too low for another, and the totals hardly move. With a link of 1, all are too high or too low together.

## Reasoning

1. **Errors aren't independent.** The same AI systems and graders test similar activities, so a mistake in how the samples were written or graded carries over. The same language model reasons about every household, so if it makes people too cautious, it does so everywhere.
2. **They aren't identical either.** Each activity has its own samples, and each household its own facts.
3. **Neither extreme is right and nothing here measures the link,** so both values are halfway. Leaving the link out would make the published ranges far too narrow.

These two have no range of their own, because they describe uncertainty and not the economy.
