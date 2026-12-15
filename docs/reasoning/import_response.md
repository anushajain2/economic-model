# How imports respond to US prices

**Parameter:** `imports.price_response` · **Value:** 1.0 · **Range:** 0.5 to 2

## What it means

If an industry's US price rises 1% against the foreign price, the share of US demand met by imports rises by this many percent of itself. At 1.0, an import share of 20% becomes 20.2%.

## Reasoning

1. **It isn't zero.** When a US product gets dearer and the foreign one doesn't, some buyers switch.
2. **It isn't very large.** US and foreign products in the same broad industry are seldom identical. Contracts, delivery times, standards and habit slow switching, and many services are hard to buy from abroad at all. If buyers switched freely, two prices for similar products couldn't last.
3. **1.0 is the neutral case between them.** Imports become 1% cheaper relative to US products, and buyers take about 1% more of them. For small import shares, the split of dollars between home and abroad then stays about the same. Below 1.0, dollars would move towards US sellers when they raise prices; above 1.0, away from them. With no measurement of our own yet, we assume neither.
4. **The range is half to double.** It covers buyers who respond weakly and buyers who respond strongly, and leaves the result free to move both ways. The central value is the most likely, so draws follow a triangular shape.

## Limits

One value covers every industry, though goods are easier to import than most services. It is a starting judgement, not a measurement, and sensitivity runs show how much it matters.
