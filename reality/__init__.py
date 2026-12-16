"""Compare the model with five past events, measured from raw data.

The rules for passing are written here, before any result is seen. A failed comparison stays
in the report, and a release needs a written explanation for it.
"""

EVENTS = {
    "payments": "Payments to households in 2020",
    "lockdown": "Lockdown in April 2020",
    "petrol": "The rise in petrol prices in 2022",
    "washing_machines": "The tariff on washing machines in 2018",
    "tellers": "Cash machines and bank tellers",
}
