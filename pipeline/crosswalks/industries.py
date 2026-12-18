"""Map the standard industry codes (NAICS) onto the 71 industries of the input-output tables."""

import re

import pandas as pd

# The detailed codes each industry covers, from both the 2017 and 2022 editions of the codes.
INDUSTRIES: dict[str, tuple[str, ...]] = {
    "111CA": ("111", "112"),
    "113FF": ("113", "114", "115"),
    "211": ("211",),
    "212": ("212",),
    "213": ("213",),
    "22": ("22",),
    "23": ("23",),
    "321": ("321",),
    "327": ("327",),
    "331": ("331",),
    "332": ("332",),
    "333": ("333",),
    "334": ("334",),
    "335": ("335",),
    "3361MV": ("3361", "3362", "3363"),
    "3364OT": ("3364", "3365", "3366", "3369"),
    "337": ("337",),
    "339": ("339",),
    "311FT": ("311", "312"),
    "313TT": ("313", "314"),
    "315AL": ("315", "316"),
    "322": ("322",),
    "323": ("323",),
    "324": ("324",),
    "325": ("325",),
    "326": ("326",),
    "42": ("42",),
    "441": ("441",),
    "445": ("445",),
    "452": ("452", "455"),
    "4A0": ("442", "443", "444", "446", "447", "448", "449", "451", "453", "454", "456", "457",
            "458", "459"),
    "481": ("481",),
    "482": ("482",),
    "483": ("483",),
    "484": ("484",),
    "485": ("485",),
    "486": ("486",),
    "487OS": ("487", "488", "492"),
    "493": ("493",),
    "511": ("511", "513"),
    "512": ("512",),
    "513": ("515", "516", "517"),
    "514": ("518", "519"),
    "521CI": ("521", "522"),
    "523": ("523",),
    "524": ("524",),
    "525": ("525",),
    "HS": (),  # homes: the few who work here are counted under real estate
    "ORE": ("531",),
    "532RL": ("532", "533"),
    "5411": ("5411",),
    "5415": ("5415",),
    "5412OP": ("5412", "5413", "5414", "5416", "5417", "5418", "5419"),
    "55": ("55",),
    "561": ("561",),
    "562": ("562",),
    "61": ("61",),
    "621": ("621",),
    "622": ("622",),
    "623": ("623",),
    "624": ("624",),
    "711AS": ("711", "712"),
    "713": ("713",),
    "721": ("721",),
    "722": ("722",),
    "81": ("81",),
    "GFGD": ("9281",),
    "GFGN": ("9991",),
    "GFE": ("491",),
    "GSLG": ("92", "9992", "9993"),
    "GSLE": (),
}  # fmt: skip
GOVERNMENT = ("GFGD", "GFGN", "GFE", "GSLG", "GSLE")
# Job counts don't tell these apart: defence from the rest of federal government, and state and
# local enterprises, such as transit, from the rest, and staff of rented homes from the rest of
# real estate. Their jobs are shared out by pay.
POOLED = (("GFGN", "GFGD"), ("GSLG", "GSLE"), ("ORE", "HS"))
# Broad sectors by first two digits, for national totals that need plenty of survey records.
_JOINED = {"21": "11", "45": "44", "49": "48", "53": "52", "55": "54", "56": "54", "62": "61",
           "72": "71"}  # fmt: skip
AI_SUPPLIERS = ("514", "5415")  # data processing and hosting; computer systems design
# Sectors of the business survey and the turnover survey that differ from the codes above.
# Codes of the household survey that join several standard ones, named in its data dictionary.
_SURVEY = {"336M": "3361MV", "52M2": "523", "52M3": "521CI", "53M": "532RL"}
_PREFIXES = {prefix: industry for industry, codes in INDUSTRIES.items() for prefix in codes}


def industry_of(code: str) -> str | None:
    """The industry a code belongs to, by its longest matching start, or None if too broad."""
    digits = re.match(r"\d*", code.strip())
    text = digits.group() if digits else ""
    trimmed = text.rstrip("0") if len(text) == 6 and not text.startswith("999") else text
    if code.strip() in _SURVEY:
        return _SURVEY[code.strip()]
    for length in range(len(trimmed), 1, -1):
        if trimmed[:length] in _PREFIXES:
            return _PREFIXES[trimmed[:length]]
    return None


def naics_to_bea(table: pd.DataFrame) -> pd.DataFrame:
    """Add the column `bea`, empty where a code is too broad or unknown."""
    codes = table["industry"].drop_duplicates()
    lookup = {code: industry_of(code) or "" for code in codes}
    return table.assign(bea=table["industry"].map(lookup))


def sector_of(industry: str) -> str:
    if industry in GOVERNMENT:
        return "government"
    prefix = (INDUSTRIES[industry] or ("531",))[0][:2]
    return "manufacturing" if prefix[0] == "3" else _JOINED.get(prefix, prefix)


# The monthly population survey's major industry groups (its column PRMJIND1), by the first two
# digits of the industry code. Utilities go with transport, as the survey groups them.
# fmt: off
_SURVEY_GROUPS = {"11": 1, "21": 2, "23": 3, "31": 4, "32": 4, "33": 4, "42": 5, "44": 5,
                  "45": 5, "22": 6, "48": 6, "49": 6, "51": 7, "52": 8, "53": 8, "54": 9,
                  "55": 9, "56": 9, "61": 10, "62": 10, "71": 11, "72": 11, "81": 12, "92": 13}
# fmt: on


def survey_group(industry: str) -> int | None:
    """The monthly survey's major group of a private industry; None for government."""
    if industry in GOVERNMENT:
        return None
    return _SURVEY_GROUPS[(INDUSTRIES[industry] or ("531",))[0][:2]]


def covering(industry: str, published: list[str]) -> str | None:
    """The narrowest published code that contains an industry, for tables with few industries.

    Published codes may join ranges, such as 31-33 or 44-45.
    """
    prefixes = INDUSTRIES[industry]
    best, longest = None, 0
    for code in published:
        starts = tuple(expand_range(code))
        fits = bool(prefixes) and all(prefix.startswith(starts) for prefix in prefixes)
        if fits and len(starts[0]) > longest:
            best, longest = code, len(starts[0])
    return best


def expand_range(code: str) -> list[str]:
    """31-33 as 31, 32 and 33; six digits without their closing zeros; others as they are."""
    if match := re.fullmatch(r"(\d{2})-(\d{2})", code.strip()):
        return [str(number) for number in range(int(match[1]), int(match[2]) + 1)]
    text = code.strip()
    return [text.rstrip("0") if len(text) == 6 else text]
