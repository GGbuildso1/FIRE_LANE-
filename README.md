# FireLane v2 - Indian FIRE Planner

## Run
    pip install -r requirements.txt
    python app.py        # open http://127.0.0.1:5000

## Folder structure (Flask needs templates/ and static/)
    firelane_v2/
    ├── app.py              all algorithms, commented by section
    ├── requirements.txt
    ├── templates/index.html
    └── static/style.css

## Algorithms (all in app.py)
| Section | Function | Job |
|---|---|---|
| 3 | run_ao_star_selection | AND-OR search: reserve AND green AND yellow AND red; one fund per tier (OR). cost = risk_weight*vol - (cagr - er); weights 1.15 / 0.45 / 0.12 |
| 4 | run_hill_climbing_weights | Random-restart hill climbing, 15 restarts, 2% shifts, score = CAGR - 0.45*Risk + tilt |
| 5 | simulate_wealth_timeseries | Monthly FD + mutual-fund compounding, nominal and real (inflation 5-7%) |
| 6 | run_astar_fire_path | A* with f=g+h, heapq, Steady SIP vs Step-Up +10%, pruning, 25/50/75/100% milestones |

Emergency reserve is always 12 x monthly expenses (Section 2).
Fund figures are indicative - verify on the AMC factsheet. Not investment advice.
