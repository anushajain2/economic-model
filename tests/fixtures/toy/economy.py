"""A made-up economy of three industries and two occupations, small enough to check by hand.

One unit of output is worth `DOLLARS_PER_UNIT` a quarter. Rows of input tables are suppliers
and columns are buyers.
"""

import numpy as np

INDUSTRIES = ("Farm", "Factory", "Services")
OCCUPATIONS = ("Clerks", "Crafts")
FARM, FACTORY, SERVICES = range(3)
CLERKS, CRAFTS = range(2)

DOLLARS_PER_UNIT = 100_000.0

A = np.array([[0.1, 0.2, 0.0], [0.1, 0.2, 0.1], [0.0, 0.1, 0.2]])
VALUE_ADDED = np.array([0.8, 0.5, 0.7])  # per unit of output

CONSUMPTION = np.array([60.0, 120.0, 240.0])
INVESTMENT = np.array([10.0, 60.0, 20.0])
GOVERNMENT = np.array([0.0, 10.0, 40.0])
EXPORTS = np.array([30.0, 10.0, 0.0])
FINAL_DEMAND = np.array([100.0, 200.0, 300.0])

WORKERS_PER_UNIT = np.array([[0.2, 1.8], [0.5, 1.0], [3.0, 1.0]])  # industry x occupation
HOURLY_WAGE = np.array([30.0, 25.0])
HOURS = 520.0

AI_SAVING = np.array([0.30, 0.0])
AI_COST_SHARE = np.array([0.15, 0.15])
ADOPTION_TODAY = np.array([0.05, 0.10, 0.20])
AI_SUPPLIER = np.array([False, False, True])

NO_IMPORTS = np.zeros(3)
IMPORT_VARIANT_SHARE = 0.1  # of every input, and of demand at home

# Worked out by hand.
OUTPUT = np.array([183.3031, 324.8639, 415.6080])
JOBS_BY_INDUSTRY = np.array([366.61, 487.30, 1662.43])
JOBS_BY_OCCUPATION = np.array([1445.92, 1070.42])
