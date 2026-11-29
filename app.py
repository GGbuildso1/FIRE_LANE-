"""
FireLane v2 - Indian FIRE planner (Flask).
Run:  python app.py   ->   http://127.0.0.1:5000

FILE MAP (explain top-down to the judge)
  Section 1  Fund universe      : 9 mutual funds (3 per tier) + risk metrics + risk analysis text
  Section 2  Inputs & reserve   : profile settings, 12x-expenses emergency reserve rule
  Section 3  AO* search         : run_ao_star_selection      -> picks ONE fund per tier
  Section 4  Hill climbing      : run_hill_climbing_weights  -> Green/Yellow/Red split
  Section 5  Simulation         : simulate_wealth_timeseries -> year-by-year nominal & real wealth
  Section 6  A* pathfinding     : run_astar_fire_path        -> milestone path to the FIRE target
  Section 7  Flask routes       : glue that chains sections 3 -> 4 -> 5 -> 6 and returns JSON
"""
import heapq
import itertools
import math
import random
from pathlib import Path

from flask import Flask, jsonify, render_template, request

BASE = Path(__file__).resolve().parent
app = Flask(__name__, template_folder=str(BASE / "templates"), static_folder=str(BASE / "static"))

TIERS = ["green", "yellow", "red"]
RF = 6.5  # risk-free rate (%) used only to display Sharpe ratios


# =====================================================================
# SECTION 1 - FUND UNIVERSE
# Top 9 funds, 3 per tier (Green = low risk, Yellow = medium, Red = high).
# cagr10 = past-decade CAGR %, vol = annualised volatility %, mdd = worst peak-to-trough fall %,
# er = expense ratio % (direct plan).  Equity 10Y figures follow Value Research / equityresearchindia
# reports of May-Aug 2026; debt/hybrid/index figures and volatility/drawdown are indicative estimates.
# VERIFY on the AMC factsheet or Value Research before investing.
# =====================================================================
def F(id_, tier, name, cat, c10, c5, vol, mdd, er, note):
    return dict(id=id_, tier=tier, name=name, cat=cat, cagr10=c10, cagr5=c5, vol=vol, mdd=mdd, er=er, note=note)


FUNDS = [
    F("liquid", "green", "Nippon India Liquid Fund", "Liquid", 6.6, 5.8, 0.4, -0.5, 0.20,
      "Lends for up to 91 days, so NAV barely moves. Ideal home for cash you may need any time."),
    F("corpbond", "green", "ICICI Prudential Corporate Bond Fund", "Corporate Bond", 7.8, 7.1, 1.6, -2.5, 0.35,
      "Lends to AAA companies. Slightly higher yield than liquid, small NAV dips when interest rates rise."),
    F("arbitrage", "green", "Kotak Equity Arbitrage Fund", "Arbitrage", 6.1, 5.6, 0.7, -1.5, 0.40,
      "Locks price gaps between cash and futures markets. Equity taxation, bond-like stability."),
    F("baf", "yellow", "ICICI Prudential Balanced Advantage Fund", "Balanced Advantage", 11.0, 12.0, 6.5, -17.0, 0.85,
      "Shifts between equity and debt by valuation, so falls are cushioned. Good first step into equity."),
    F("flexi", "yellow", "Parag Parikh Flexi Cap Fund", "Flexi Cap", 18.5, 19.0, 12.5, -30.0, 0.63,
      "Concentrated quality stocks plus some foreign shares and cash. Strong record with moderate swings."),
    F("nifty50", "yellow", "UTI Nifty 50 Index Fund", "Index (Large Cap)", 12.0, 13.0, 14.0, -37.0, 0.20,
      "Copies the Nifty 50 at very low cost. Falls as much as the market does, recovers as it does."),
    F("midicici", "red", "ICICI Prudential MidCap Fund", "Mid Cap", 18.6, 21.8, 16.5, -38.0, 1.05,
      "Mid-sized companies grow faster than large ones but fall harder in a crash."),
    F("midhdfc", "red", "HDFC Mid Cap Fund", "Mid Cap", 20.0, 24.6, 16.5, -38.0, 0.77,
      "Long-running mid-cap leader. Expect deep dips, then fast recoveries if you stay invested."),
    F("small", "red", "Nippon India Small Cap Fund", "Small Cap", 22.5, 22.0, 21.0, -45.0, 0.67,
      "Highest past-decade return in the list and the harshest drawdowns. Needs 7+ years and a strong stomach."),
]


def risk_score(f):
    """Risk score 1-10 = average of (volatility vs 30%) and (worst fall vs 55%)."""
    s = 0.5 * min(1, f["vol"] / 30) + 0.5 * min(1, abs(f["mdd"]) / 55)
    return max(1, min(10, round(1 + 9 * s)))


def analyse(f):
    """Plain-language risk analysis shown on each fund card."""
    hold = "1 year" if f["tier"] == "green" else ("5 years" if f["tier"] == "yellow" else "7+ years")
    low = round(100 + f["mdd"], 1)
    return [
        f"Worst fall seen: {f['mdd']}%. A Rs 1L holding would have dipped to about Rs {low}K at the bottom.",
        f"Volatility {f['vol']}%: in a typical year the value can swing by about +/-{f['vol']}%.",
        f"Suggested minimum holding period: {hold}.",
        f["note"],
    ]


# =====================================================================
# SECTION 2 - PROFILES AND EMERGENCY RESERVE
# risk_weight  : penalty on volatility inside the AO* cost (spec: 1.15 / 0.45 / 0.12)
# bounds       : allowed weight range per tier for hill climbing
# tilt         : small bonus so each profile visibly leans to its own tier
# =====================================================================
PROFILES = {
    "Conservative": dict(risk_weight=1.15, tilt={"green": 3.0},
                         bounds={"green": (0.50, 0.80), "yellow": (0.15, 0.40), "red": (0.00, 0.10)}),
    "Moderate": dict(risk_weight=0.45, tilt={"yellow": 2.0},
                     bounds={"green": (0.20, 0.50), "yellow": (0.30, 0.50), "red": (0.10, 0.35)}),
    "Aggressive": dict(risk_weight=0.12, tilt={"red": 3.0},
                       bounds={"green": (0.05, 0.25), "yellow": (0.20, 0.45), "red": (0.30, 0.70)}),
}
EMERGENCY_MONTHS = 12  # emergency reserve is ALWAYS 12 x monthly expenses


def num(d, key, default, lo, hi):
    """Safely read a number from the request JSON and clamp it to [lo, hi]."""
    try:
        v = float(d.get(key, default))
        if math.isnan(v) or math.isinf(v):
            raise ValueError
    except (TypeError, ValueError):
        v = default
    return max(lo, min(hi, v))


# =====================================================================
# SECTION 3 - AO* AND-OR SEARCH
# The plan is an AND-OR graph:
#   ROOT (AND) = emergency reserve AND green choice AND yellow choice AND red choice
#   each tier node (OR) = pick exactly ONE of its 3 funds
# ROOT is solved only when ALL AND-children are solved; an OR node is solved by its cheapest child.
# Cost of a fund:  ao_cost = risk_weight * volatility - (cagr - expense_ratio)   (lower = better)
# =====================================================================
def run_ao_star_selection(profile):
    rw = PROFILES[profile]["risk_weight"]
    picks, tiers, total = {}, [], 0.0
    for tier in TIERS:  # AND branches: every tier must be funded
        options = []
        for f in (x for x in FUNDS if x["tier"] == tier):  # OR branches: choose one fund
            cost = rw * f["vol"] - (f["cagr10"] - f["er"])
            options.append(dict(id=f["id"], name=f["name"], cost=round(cost, 2)))
        best = min(options, key=lambda o: o["cost"])  # OR node = cheapest child
        picks[tier] = best["id"]
        total += best["cost"]  # AND node = sum of its solved children
        tiers.append(dict(tier=tier, options=options, best=best["id"]))
    return dict(picks=picks, tiers=tiers, risk_weight=rw, total_cost=round(total, 2),
                reserve_note="AND-child 1: 12-month liquid/FD emergency reserve (fixed cost, always required)")


# =====================================================================
# SECTION 4 - RANDOM-RESTART HILL CLIMBING
# Finds Green/Yellow/Red weights. Score = Blended_CAGR - 0.45 * Blended_Risk + profile tilt.
# Weights move in 2% steps (units of 1 = 2%); only moves that improve the score are kept;
# 15 random restarts avoid getting stuck in a local peak.
# =====================================================================
def run_hill_climbing_weights(profile, picks, restarts=15, seed=42):
    cfg = PROFILES[profile]
    sel = {t: next(f for f in FUNDS if f["id"] == picks[t]) for t in TIERS}
    N = 50  # 50 units x 2% = 100%
    lo = {t: math.ceil(cfg["bounds"][t][0] * N - 1e-9) for t in TIERS}
    hi = {t: math.floor(cfg["bounds"][t][1] * N + 1e-9) for t in TIERS}

    def score(u):  # objective function being maximised
        w = {t: u[t] / N for t in TIERS}
        cagr = sum(w[t] * sel[t]["cagr10"] for t in TIERS)
        risk = sum(w[t] * sel[t]["vol"] for t in TIERS)
        return cagr - 0.45 * risk + sum(cfg["tilt"].get(t, 0) * w[t] for t in TIERS)

    rng = random.Random(seed)
    best_u, best_s, trace, moves_total = None, -1e9, [], 0
    for r in range(1, restarts + 1):
        # random feasible start: begin at lower bounds, hand out the remaining units randomly
        u = dict(lo)
        left = N - sum(u.values())
        while left > 0:
            t = rng.choice([x for x in TIERS if u[x] < hi[x]])
            u[t] += 1
            left -= 1
        cur, improved = score(u), True
        while improved:  # climb until no 2% shift improves the score
            improved = False
            for a in TIERS:
                for b in TIERS:
                    if a != b and u[a] - 1 >= lo[a] and u[b] + 1 <= hi[b]:
                        n = dict(u)
                        n[a] -= 1
                        n[b] += 1
                        s = score(n)
                        if s > cur + 1e-12:
                            u, cur, improved = n, s, True
                            moves_total += 1
        trace.append(dict(restart=r, score=round(cur, 3), weights={t: u[t] * 2 for t in TIERS}))
        if cur > best_s:
            best_u, best_s = dict(u), cur
    w = {t: best_u[t] * 2 for t in TIERS}  # percent
    return dict(weights=w, score=round(best_s, 3), restarts=trace, moves=moves_total,
                blended_cagr=round(sum(w[t] / 100 * sel[t]["cagr10"] for t in TIERS), 2),
                blended_risk=round(sum(w[t] / 100 * sel[t]["vol"] for t in TIERS), 2))


# =====================================================================
# SECTION 5 - TIME-SERIES WEALTH SIMULATION
# Month-by-month for horizon_years. Two buckets:
#   FD bucket (liquid reserve)  compounds at the monthly FD rate, filled FIRST up to 12x expenses
#   MF bucket                   compounds at the monthly blended CAGR, receives the rest of the SIP
# Each year end we store the nominal value and deflate it by (1+inflation)^year for the real value.
# fire_year = first year the REAL corpus reaches the FIRE target (target is in today's rupees).
# =====================================================================
def simulate_wealth_timeseries(invest, mf0, fd0, fd_target, fd_rate, mf_rate, years, stepup, infl, fire_target):
    fd_m = (1 + fd_rate) ** (1 / 12) - 1
    mf_m = (1 + mf_rate) ** (1 / 12) - 1
    fd, mf = fd0, mf0
    rows = [dict(year=0, fd=round(fd), mf=round(mf), nominal=round(fd + mf), real=round(fd + mf))]
    fire_year, built_month = None, (0 if fd0 >= fd_target else None)
    for m in range(1, years * 12 + 1):
        yr = (m - 1) // 12
        sip = invest * (1 + stepup) ** yr  # yearly SIP step-up
        fd *= 1 + fd_m  # compound both buckets
        mf *= 1 + mf_m
        to_fd = min(sip, max(0.0, fd_target - fd))  # reserve first ...
        fd += to_fd
        mf += sip - to_fd  # ... then everything else goes to mutual funds
        if built_month is None and fd >= fd_target - 1:
            built_month = m
        if m % 12 == 0:  # year end: record nominal and inflation-adjusted values
            y = m // 12
            nominal = fd + mf
            real = nominal / (1 + infl) ** y
            rows.append(dict(year=y, fd=round(fd), mf=round(mf), nominal=round(nominal), real=round(real)))
            if fire_year is None and real >= fire_target:
                fire_year = y
    return rows, fire_year, built_month


# =====================================================================
# SECTION 6 - A* MILESTONE PATHFINDING   f(n) = g(n) + h(n)
# State = (year, corpus, current SIP, g, path).  Works in TODAY'S rupees (real return).
# Actions each year:  Steady SIP (x1.00)  or  Step-Up (x1.10, costs a bit more effort).
# g(n): 1.0 per steady year, 1.25 per step-up year (effort / lifestyle strain).
# h(n): remaining / optimistic_gain, where optimistic_gain uses the best possible yearly gain
#       (target*real_rate + SIP cap*12), so h never over-estimates the years left (admissible).
# Pruning: for the same (year, number of step-ups) only the state with the higher corpus is kept.
# Goal: corpus >= fire_target. Milestones are read from the winning path.
# =====================================================================
def run_astar_fire_path(target, sip0, start_corpus, real_rate, delay_months, max_years):
    ACTIONS = [("Steady SIP", 1.00, 1.00), ("Step-Up (+10%)", 1.10, 1.25)]  # (name, SIP multiplier, step cost)
    cap = max(sip0, 1.0) * 3  # a SIP above 3x today's is not realistic -> blocks Step-Up past this
    gain_ub = max(1.0, target * real_rate + cap * 12)  # optimistic yearly gain used by h(n)

    def h(corpus):
        return max(0.0, target - corpus) / gain_ub

    tie = itertools.count()  # tie-breaker so the heap never compares paths
    start = (0, start_corpus, sip0, 0.0, [])
    heap = [(h(start_corpus), next(tie), start)]  # min-heap ordered by f = g + h
    best, expanded, last = {}, 0, start
    while heap:
        f, _, (year, corpus, sip, g, path) = heapq.heappop(heap)
        expanded += 1
        last = (year, corpus, sip, g, path)
        if corpus >= target:  # goal test
            return _astar_result(path, target, start_corpus, True, expanded, f)
        if year >= max_years:
            continue
        for name, mult, step_cost in ACTIONS:
            new_sip = sip * mult
            if new_sip > cap + 1e-9:
                continue
            months_on = max(0, 12 - max(0, delay_months - 12 * year))  # SIP paused while reserve is built
            new_corpus = corpus * (1 + real_rate) + new_sip * months_on * (1 + real_rate / 2)
            k = round(math.log(max(new_sip, 1e-9) / max(sip0, 1e-9), 1.10)) if sip0 > 0 else 0
            key = (year + 1, k)
            if key in best and best[key] >= new_corpus:  # dominated state -> prune
                continue
            best[key] = new_corpus
            ng = g + step_cost
            step = dict(year=year + 1, action=name, sip=round(new_sip), corpus=round(new_corpus))
            heapq.heappush(heap, (ng + h(new_corpus), next(tie), (year + 1, new_corpus, new_sip, ng, path + [step])))
    return _astar_result(last[4], target, start_corpus, False, expanded, None)


def _astar_result(path, target, start_corpus, reached, expanded, f):
    miles = []
    for pct in (25, 50, 75, 100):  # first year on the path that crosses each milestone
        goal = target * pct / 100
        hit = next((p["year"] for p in path if p["corpus"] >= goal), 0 if start_corpus >= goal else None)
        miles.append(dict(pct=pct, goal=round(goal), year=hit))
    return dict(reached=reached, path=path, milestones=miles, expanded=expanded,
                years=path[-1]["year"] if path else 0, f=None if f is None else round(f, 2))


# =====================================================================
# SECTION 7 - FLASK ROUTES (chains AO* -> hill climbing -> simulation -> A*)
# =====================================================================
@app.route("/")
def index():
    return render_template("index.html")


@app.post("/api/plan")
def plan():
    d = request.get_json(silent=True) or {}
    salary = num(d, "salary", 100000, 0, 1e8)
    expenses = num(d, "expenses", 50000, 0, 1e8)
    surplus = max(0.0, salary - expenses)
    invest = min(surplus, num(d, "invest", surplus, 0, 1e8))
    profile = d.get("profile") if d.get("profile") in PROFILES else "Moderate"
    horizon = int(num(d, "horizon", 25, 1, 40))
    infl = round(num(d, "infl", 6, 5, 7)) / 100  # inflation limited to 5-7 %
    stepup = num(d, "stepup", 7, 0, 15) / 100
    haircut = num(d, "haircut", 70, 50, 100) / 100  # share of past-decade return we expect going forward
    target = num(d, "target", 300 * expenses, 1e5, 1e11)
    mf0 = num(d, "corpus", 0, 0, 1e11)
    fd0 = num(d, "emergency", 0, 0, 1e11)
    fd_rate = num(d, "fd", 6.5, 3, 10) / 100

    fd_target = EMERGENCY_MONTHS * expenses  # 12 x expenses (fixed rule)
    gap = max(0.0, fd_target - fd0)
    build_months = None if gap > 0 and invest <= 0 else (math.ceil(gap / invest) if gap > 0 else 0)

    ao = run_ao_star_selection(profile)  # step 1: which fund in each tier
    hc = run_hill_climbing_weights(profile, ao["picks"])  # step 2: how much in each tier
    mf_rate = hc["blended_cagr"] / 100 * haircut  # forward-looking blended return
    spread = hc["blended_risk"] / 100 * 0.5
    mid, fire, built = simulate_wealth_timeseries(invest, mf0, fd0, fd_target, fd_rate, mf_rate, horizon, stepup, infl, target)
    low, fire_l, _ = simulate_wealth_timeseries(invest, mf0, fd0, fd_target, fd_rate, max(fd_rate, mf_rate - spread), horizon, stepup, infl, target)
    high, fire_h, _ = simulate_wealth_timeseries(invest, mf0, fd0, fd_target, fd_rate, mf_rate + spread, horizon, stepup, infl, target)
    real_rate = (1 + mf_rate) / (1 + infl) - 1
    astar = run_astar_fire_path(target, invest, mf0, real_rate, build_months or 0, max(horizon, 1))

    sel = {t: next(f for f in FUNDS if f["id"] == ao["picks"][t]) for t in TIERS}
    post_sip = invest  # SIP split across the 3 AO* picks once the reserve is full
    costs = {o["id"]: o["cost"] for t in ao["tiers"] for o in t["options"]}
    funds = []
    for f in FUNDS:
        row = dict(f, risk=risk_score(f), sharpe=round((f["cagr10"] - RF) / f["vol"], 2), ao_cost=costs[f["id"]],
                   analysis=analyse(f), selected=ao["picks"][f["tier"]] == f["id"])
        if row["selected"]:
            row["weight"] = hc["weights"][f["tier"]]
            row["monthly"] = round(post_sip * row["weight"] / 100)
        funds.append(row)

    dip_pct = sum(hc["weights"][t] / 100 * sel[t]["mdd"] for t in TIERS)  # worst-case dip if every pick repeats its worst fall
    dip_year = max(1, round(horizon * 0.6))
    dip_base = mid[min(dip_year, len(mid) - 1)]["nominal"]
    proj = [dict(year=i, low=low[i]["nominal"], mid=mid[i]["nominal"], high=high[i]["nominal"],
                 f=(1 + infl) ** i) for i in range(len(mid))]
    return jsonify(dict(
        surplus=round(surplus), invest=round(invest), profile=profile, target=round(target), infl=infl,
        emergency=dict(target=round(fd_target), have=round(fd0), gap=round(gap), months=build_months, built=built),
        ao=ao, hill=hc, funds=funds, projection=proj, table=mid, fire=dict(mid=fire, low=fire_l, high=fire_h),
        astar=astar, mf_rate=round(mf_rate * 100, 2),
        stress=dict(pct=round(dip_pct, 1), amount=round(dip_base * dip_pct / 100), year=dip_year, base=dip_base),
    ))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
