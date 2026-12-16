# 4) UNIT ECONOMICS: funds raised vs running cost per 1,000 monthly active users (MAU).
# Every input is an explicit, adjustable assumption with a range (not a measured fact);
# Monte Carlo gives P10/P50/P90 so judges and shelters can see the downside case too.
ASSUMPTIONS = {  # (low, mode, high) for triangular sampling; money in USD
    "share_listers": (0.08, 0.15, 0.25),           # MAU who list or own a pet (photo coach users)
    "glowup_conversion": (0.02, 0.05, 0.10),       # listers who buy the pay-what-you-want Glow-Up Pack
    "glowup_avg_usd": (1.5, 3.0, 5.0),
    "donor_conversion": (0.005, 0.015, 0.03),      # pet lovers who sponsor a specific pet need in a month
    "donation_avg_usd": (3.0, 6.0, 12.0),          # micro-sponsorships (vaccine, a week of food)
    "verified_cheers_per_user": (2, 6, 15),        # bot-filtered engagements per user per month
    "sponsor_usd_per_1000_cheers": (2.0, 5.0, 10.0),  # brand sponsor pays per verified cheer
    "sponsor_fill_rate": (0.1, 0.4, 0.8),          # share of cheers with a paying sponsor attached
    "payment_fee_pct": (0.025, 0.03, 0.035), "payment_fee_fixed_usd": (0.05, 0.2, 0.3),
}
COSTS_PER_1000_MAU_USD = {  # client-side inference => no GPU or API bills
    "static hosting + CDN (free tiers, 4 sessions x 0.5 MB per user)": 0.0,
    "serverless checkout + bot scoring API (paid tier spread over 50k MAU)": 0.10,
    "database (paid tier spread over 50k MAU)": 0.50,
    "model inference (runs in the user's browser)": 0.0,
    "domain, email and monitoring": 0.20,
}
tri = lambda lo, mode, hi, n: r.triangular(lo, mode, hi, n)
N = 20000
s = {k: tri(*v, N) for k, v in ASSUMPTIONS.items()}
users = 1000
glow_n = users * s["share_listers"] * s["glowup_conversion"]
don_n = users * (1 - s["share_listers"]) * s["donor_conversion"]
gross = glow_n * s["glowup_avg_usd"] + don_n * s["donation_avg_usd"]
fees = gross * s["payment_fee_pct"] + (glow_n + don_n) * s["payment_fee_fixed_usd"]
sponsor = users * s["verified_cheers_per_user"] * s["sponsor_fill_rate"] * s["sponsor_usd_per_1000_cheers"] / 1000
net = gross - fees + sponsor
cost = sum(COSTS_PER_1000_MAU_USD.values())
econ = pd.DataFrame({"funds to shelters / month (USD)": np.percentile(net, [10, 50, 90]),
                     "running cost / month (USD)": [cost] * 3,
                     "funds per $1 of cost": np.percentile(net, [10, 50, 90]) / cost},
                    index=["P10", "P50", "P90"]).round(2)
print("Per 1,000 monthly active users:"); print(econ.to_string())
print("Revenue mix at P50 (USD):", {"glow-up": round(float(np.median(glow_n * s['glowup_avg_usd'])), 2),
      "sponsorships": round(float(np.median(don_n * s['donation_avg_usd'])), 2), "sponsor cheers": round(float(np.median(sponsor)), 2)})
econ_export = {"assumptions": ASSUMPTIONS, "costs": COSTS_PER_1000_MAU_USD, "table": econ.reset_index().to_dict("records")}
