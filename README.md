# Economic Model

A foundational model of the world economy: how money flows between industries, households, companies, governments and countries, and a simulator for asking "what if?" questions about it.

> **Status:** early concept. This README describes what we are building; nothing is implemented yet.

## What we are building

Two things, layered on top of each other:

1. **A model of the world economy.** A connected map of the economy's main actors and the money that flows between them: wages, spending, taxes, interest, investment, trade, transfers. It starts from real data and gets more detailed over time.
2. **A scenario simulator.** You change something about the world (a policy, a price, a shock) and the model works out how the effects spread through the system over time.

The goal is to make questions like these quick to ask and to answer in a way you can trace step by step:

- If the US central bank raises interest rates by 1 percentage point, what happens to mortgage costs, business investment, unemployment and inflation over the next two years?
- If India adds a 5% tax on sugary drinks, who pays it, how does demand shift, and how much revenue does the government actually collect?
- If oil prices double, which industries and countries are hit hardest, and how does it pass through to consumer prices?
- If a country raises tariffs on imported steel, what happens to domestic steelmakers, to the industries that buy steel, and to trading partners?

## Core ideas

### 1. The economy as a network of money flows

Every actor is a node, and every payment between them is an edge:

| Actor | Examples | Money in | Money out |
|---|---|---|---|
| **Households** | grouped by income, age, region | wages, transfers, interest, dividends | consumption, taxes, savings, rent, loan payments |
| **Firms / industries** | agriculture, manufacturing, energy, tech, finance… | sales to households, other firms, government, exports | wages, inputs from other industries, taxes, investment, interest |
| **Banks & financial sector** | commercial banks, funds | interest, fees | deposits interest, loans |
| **Government** | central, state, local | taxes, borrowing | public spending, transfers, debt interest |
| **Central bank** | Fed, ECB, RBI… | | sets policy rates, money supply |
| **Rest of world** | other countries | exports | imports, capital flows |

Every flow out of one node is a flow into another, so the books always balance (a *stock-flow consistent* model). This makes the model hard to fool: money cannot appear or disappear without a reason.

### 2. Built on real data

The starting picture of the economy comes from public data, for example:

- **Input–output tables** (OECD, WIOD, BEA): how much each industry buys from every other industry
- **National accounts** (World Bank, IMF, national statistics offices): GDP, consumption, investment, government spending
- **Trade data** (UN Comtrade, WTO): who buys what from whom across borders
- **Household surveys**: how income and spending differ across groups
- **Financial and monetary data** (central banks, BIS): interest rates, credit, debt

### 3. Behaviour rules

Data tells us where money flows *today*. To simulate change, each actor also needs rules for how it reacts:

- Households spend less on a good when its price rises, and save more when interest rates rise
- Firms invest less when borrowing gets more expensive, and pass some cost increases on to prices
- Banks lend less when risk goes up
- Governments follow budget and tax rules

These rules start simple (well-known estimates from economic research) and can be swapped for richer versions later, including agent-based or machine-learned behaviour.

### 4. Scenarios

A scenario is a change to the model's inputs:

```yaml
scenario: us_rate_hike
country: US
shock:
  policy_rate: +1.0   # percentage points
start: 2027-Q1
horizon: 8 quarters
```

The simulator runs the economy forward with and without the change, and reports the difference: GDP, jobs, prices, industry output, household income by group, government budget, trade balances, and the chain of effects that led there.

## Planned architecture

```
           ┌──────────────────────┐
           │   Data ingestion     │  public datasets → clean, unified tables
           └──────────┬───────────┘
                      ▼
           ┌──────────────────────┐
           │  World economy graph │  actors, industries, countries, flows
           └──────────┬───────────┘
                      ▼
           ┌──────────────────────┐
           │   Behaviour rules    │  how each actor responds to change
           └──────────┬───────────┘
                      ▼
           ┌──────────────────────┐
           │  Simulation engine   │  steps the economy forward in time
           └──────────┬───────────┘
                      ▼
           ┌──────────────────────┐
           │ Scenarios & results  │  define shocks, compare outcomes, visualise
           └──────────────────────┘
```

## Roadmap

1. **One country, a few sectors.** A small closed economy with households, firms, a government and a central bank. Simulate an interest-rate change and a simple tax change.
2. **Real data for one country.** Load an actual input–output table and national accounts, and check the model against past events.
3. **Many industries.** Expand to a full industry breakdown so effects ripple through supply chains.
4. **Many countries and trade.** Link economies through imports, exports, exchange rates and capital flows.
5. **Household detail.** Split households by income and region to see who wins and who loses.
6. **Scenario interface.** A simple way to describe scenarios (config file, then UI, then plain-language questions) and explore results visually.
7. **Validation.** Backtest against historical episodes (e.g. rate-hike cycles, tax reforms, oil shocks) and publish how well the model does.

## Principles

- **Transparent over black-box.** Every result can be traced back through the chain of flows and rules that produced it.
- **Accounting first.** Money is always conserved; the books always balance.
- **Start simple, add detail.** A small model that works beats a large one that doesn't.
- **Honest about uncertainty.** Results come with ranges and the assumptions behind them, not single confident numbers.
- **Open data.** Built on public data sources wherever possible.

## Disclaimer

This is a research and learning project. Its outputs are simulations based on simplified assumptions, not forecasts or financial advice.
