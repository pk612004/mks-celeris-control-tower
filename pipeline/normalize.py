"""Label / key normalisation helpers."""
import re
import pandas as pd

MONTHS = {m: i for i, m in enumerate(
    ["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"], 1)}

REGION_MAP = {
    "india": "India",
    "asia pacific": "Asia Pacific", "apac": "Asia Pacific", "asia-pacific": "Asia Pacific",
    "europe": "Europe", "eu": "Europe",
    "latin america": "Latin America", "latam": "Latin America", "latin-america": "Latin America",
    "north america": "North America", "n. america": "North America", "na": "North America",
    "middle east & africa": "Middle East & Africa", "middle east and africa": "Middle East & Africa",
    "me&a": "Middle East & Africa", "mea": "Middle East & Africa",
}
CHANNEL_MAP = {
    "direct oem": "Direct OEM", "direct-oem": "Direct OEM", "oem direct": "Direct OEM",
    "tier-1 distributor": "Tier-1 Distributor", "tier 1 distributor": "Tier-1 Distributor",
    "t1 distributor": "Tier-1 Distributor",
    "aftermarket": "Aftermarket", "after-market": "Aftermarket",
    "export": "Export",
}

def norm_date(s):
    """Return 'YYYY-MM' or None from many raw formats."""
    if s is None:
        return None
    s = str(s).strip()
    m = re.match(r"^(\d{4})[-/](\d{1,2})(?:[-/]\d{1,2})?$", s)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
    else:
        m = re.match(r"^(\d{1,2})[-/](\d{4})$", s)
        if m:
            mo, y = int(m.group(1)), int(m.group(2))
        else:
            m = re.match(r"^([A-Za-z]{3})[A-Za-z]*[\s\-]+(\d{4})$", s)
            if not m or m.group(1).lower() not in MONTHS:
                return None
            mo, y = MONTHS[m.group(1).lower()], int(m.group(2))
    if not (1 <= mo <= 12):
        return None
    return "%04d-%02d" % (y, mo)

def norm_sku(s):
    s = str(s).strip().upper()
    m = re.match(r"^([A-Z]{3})[-_ ]?(\d{1,3})$", s)
    return "%s-%03d" % (m.group(1), int(m.group(2))) if m else None

def _key(s):
    return re.sub(r"\s+", " ", str(s).strip()).lower()

def norm_region(s):
    return REGION_MAP.get(_key(s))

def norm_channel(s):
    return CHANNEL_MAP.get(_key(s))

def norm_customer(s):
    k = re.sub(r"\s+", " ", str(s).strip())
    k = re.sub(r"\s+(Inc\.?|Ltd\.?|LLC|Corp\.?)$", "", k, flags=re.I)
    return k.title() if k else None

def norm_text(s):
    k = re.sub(r"\s+", " ", str(s).strip())
    return k or None
