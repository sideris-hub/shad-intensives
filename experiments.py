"""Решение по A/B-экспериментам: CUPED, интервал Уэлча, граница по жалобам, размер выборки.

Нужны pandas, numpy, scipy и два файла рядом: users.csv и protocols.csv.
Данные принадлежат ШАДу, поэтому здесь их нет.
"""
from pathlib import Path
import math
import numpy as np
import pandas as pd
from scipy.stats import norm, t

HERE = Path(__file__).resolve().parent
def solve(users: pd.DataFrame, protocols: pd.DataFrame) -> pd.DataFrame:
    z975, z95, z80 = norm.ppf([0.975, 0.95, 0.8])
    rows = []
    for q in protocols.itertuples(index=False):
        d = users.loc[users["experiment_id"] == q.experiment_id].copy()
        d["y_adj"] = d["margin_14d"] - q.theta * (d["pre_margin_14d"] - q.x_center)
        a = d.loc[d["treatment"] == 0]
        b = d.loc[d["treatment"] == 1]
        n_a, n_b = len(a), len(b)
        effect = b["y_adj"].mean() - a["y_adj"].mean()
        va = a["y_adj"].var(ddof=1) / n_a
        vb = b["y_adj"].var(ddof=1) / n_b
        se = math.sqrt(va + vb)
        df = (va + vb)**2 / (va**2 / (n_a - 1) + vb**2 / (n_b - 1))
        half_width = t.ppf(0.975, df) * se
        ci_low, ci_high = effect - half_width, effect + half_width
        complaints_delta = b["complaint_14d"].mean() - a["complaint_14d"].mean()
        complaints_se = math.sqrt(
            a["complaint_14d"].var(ddof=1) / n_a
            + b["complaint_14d"].var(ddof=1) / n_b
        )
        complaint_upper_pp = 100 * (complaints_delta + z95 * complaints_se)
        n_primary = math.ceil(
            2 * q.sigma_adj**2 * (z975 + z80)**2 /
            (q.planned_effect - q.business_floor)**2
        )
        n_guard = math.ceil(
            (0.02 * 0.98 + 0.021 * 0.979) * (z95 + z80)**2 /
            (q.complaint_limit_pp / 100 - 0.001)**2
        )
        n_total = math.ceil(2 * max(n_primary, n_guard) * 1.10 / 1000) * 1000
        launch = int(ci_low > q.business_floor and complaint_upper_pp < q.complaint_limit_pp)
        rows.append(dict(
            experiment_id=q.experiment_id, n_total_plan=n_total,
            effect=effect, ci_low=ci_low, ci_high=ci_high,
            complaint_upper_pp=complaint_upper_pp, launch=launch,
        ))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    import sys
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    ans = solve(pd.read_csv(root / "users.csv"), pd.read_csv(root / "protocols.csv"))
    ans.to_csv(root / "answers.csv", index=False, float_format="%.10f")
    print(ans.to_string(index=False))
