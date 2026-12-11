"""Creates YOUR OWN data file for the SewaKini PA.  Usage:  python make_my_data.py <last four digits of your IC>"""
import sys

def master_rent():
    import numpy as np, pandas as pd
    rng = np.random.default_rng(20261007)
    N = 1500
    area = rng.choice(["Cheras", "Kepong", "Petaling Jaya", "Setapak", "Subang Jaya"], N, p=[.24, .16, .24, .14, .22])
    property_type = rng.choice(["Apartment", "Condo", "Service Residence"], N, p=[.34, .40, .26])
    furnishing = rng.choice(["Unfurnished", "Partial", "Full"], N, p=[.28, .40, .32])
    floor_level = rng.choice(["Low", "Mid", "High"], N, p=[.30, .40, .30])
    size_sqft = np.round(np.clip(rng.normal(900, 260, N), 420, 1800), 1)
    bedrooms = np.clip(np.round(size_sqft / 330 + rng.normal(0, 0.6, N)), 1, 5).astype(int)
    age_years = np.clip(rng.gamma(2.2, 5.0, N), 0, 35).astype(int)
    distance_lrt_km = np.round(np.clip(rng.lognormal(0.6, 0.8, N), 0.1, 12.0), 1)
    psf = (np.select([area == "Petaling Jaya", area == "Subang Jaya", area == "Cheras", area == "Setapak"], [2.55, 2.45, 2.00, 1.85], 1.70)
           + np.select([property_type == "Service Residence", property_type == "Condo"], [0.45, 0.20], 0.0))
    rent = size_sqft * psf
    rent = rent * (1 + 0.18 * np.exp(-distance_lrt_km / 1.2))
    rent = rent * np.where(age_years > 20, 0.85, np.where(age_years > 10, 0.94, 1.0))
    rent = rent + np.select([furnishing == "Full", furnishing == "Partial"], [420, 190], 0.0) * (1 + (size_sqft > 1000) * 0.35)
    rent = rent + np.select([floor_level == "High", floor_level == "Mid"], [120, 40], 0.0)
    rent = rent + 55 * np.maximum(bedrooms - 2, 0)
    rent = rent + rng.normal(0, 130, N)
    rent = np.round(np.maximum(rent, 700), 0)
    return pd.DataFrame({"listing_id": [f"L{i:04d}" for i in range(1, N + 1)],
                         "size_sqft": size_sqft, "bedrooms": bedrooms, "age_years": age_years, "distance_lrt_km": distance_lrt_km,
                         "area": area, "property_type": property_type, "furnishing": furnishing, "floor_level": floor_level,
                         "monthly_rent_rm": rent})

MASTER = master_rent
CFG = {'kind': 'reg', 'mode': 'exam', 'id': 'listing_id', 'target': 'monthly_rent_rm', 'file': 'rental_listings.csv', 'brand': 'SewaKini', 'exp': 'SewaKini_Rent', 'reg': 'sewakini_rent', 'db': 'sewakini', 'n_rows': 1200, 'n_estimators': 100}


# Needs a global MASTER (the scenario's master-data function) and a dict CFG.
import io, os, re, sys, json, shutil, tempfile, hashlib, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd


def build_my_data(L4, cfg):
    """The candidate's own copy of the data: a seeded sample of rows and a shuffled column order."""
    df = MASTER()
    rng = np.random.default_rng(int(L4) + 20261007)
    idx = np.sort(rng.choice(len(df), cfg["n_rows"], replace=False))
    df = df.iloc[idx].reset_index(drop=True)
    feats = [c for c in df.columns if c not in (cfg["id"], cfg["target"])]
    order = [feats[i] for i in rng.permutation(len(feats))]
    return df[[cfg["id"]] + order + [cfg["target"]]]




if __name__ == "__main__":
    if len(sys.argv) != 2 or not (len(sys.argv[1]) == 4 and sys.argv[1].isdigit()):
        sys.exit("Usage: python make_my_data.py <last four digits of your IC>   e.g. python make_my_data.py 0731")
    L4 = sys.argv[1]
    mine = build_my_data(L4, CFG)
    mine.to_csv(CFG["file"], index=False)
    print(f"Created {CFG['file']} for IC ending {L4}: {mine.shape[0]} rows x {mine.shape[1]} columns.")
    print("Use THIS file in your notebook. Do not share it: another candidate's file is different.")
