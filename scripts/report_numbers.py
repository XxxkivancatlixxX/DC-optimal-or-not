#!/usr/bin/env python3
"""Every number the report quotes, computed from the model outputs (usage: report_numbers.py <project_dir>).

Reads out/v1 (6 criteria, equal weights), out/v2 (10 criteria, expert weights), out/expert/seed{1,2,3}
(10 criteria, other random seeds), out/rerun_fixed/seed{1,2,3}/v1 and out/rerun_fixed/v1_plus_conn.
Imported by update_report.py; run directly to print a summary.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

V = {"OPTIMAL": "O", "ACCEPTABLE": "K", "SUBOPTIMAL": "A", "EXCLUDED": "E"}
GROUPS = ["İstanbul", "Ankara", "İzmir", "Bursa", "Kocaeli"]
PREFIX = {"İstanbul": "IST", "Ankara": "ANK", "İzmir": "IZM", "Bursa": "BUR", "Kocaeli": "KOC", "Adana": "ADA",
          "Antalya": "ANT", "Denizli": "DEN", "Gaziantep": "GAZ", "Isparta": "ISP", "Kayseri": "KAY", "Konya": "KON",
          "Samsun": "SAM", "Tekirdağ": "TEK", "Trabzon": "TRA"}
LOC = {"address": "A", "area": "B", "postcode": "P", "city": "İ"}


def n(x, d=1):
    """Turkish number: comma decimal, dot thousands."""
    s = f"{x:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def pct(a, b, d=1):
    return n(a / b * 100, d)


def load(root):
    o = lambda *p: os.path.join(root, "out", *p)
    R = {k: json.load(open(o(k, "results.json"))) for k in ("v1", "v2")}
    F1 = pd.read_csv(o("v1", "facilities.csv")); F2 = pd.read_csv(o("v2", "facilities.csv"))
    assert (F1.name == F2.name).all()
    seeds2 = [R["v2"]["robust_uniform"]["robust_80"]] + [
        json.load(open(o("expert", f"seed{s}", "results.json")))["robust_uniform"]["robust_80"] for s in (1, 2, 3)]
    seeds1 = [R["v1"]["robust_uniform"]["robust_80"]] + [
        json.load(open(o("rerun_fixed", f"seed{s}", "v1", "results.json")))["robust_uniform"]["robust_80"] for s in (1, 2, 3)]
    plus = json.load(open(o("rerun_fixed", "v1_plus_conn", "results.json")))["facility_verdicts"]
    top = pd.read_csv(o("v2", "top10.csv"))
    cfg = json.load(open(os.path.join(root, "repo", "criteria_v2.json"), encoding="utf-8"))
    return R, F1, F2, seeds1, seeds2, plus, top, cfg


def compute(root):
    R, F1, F2, seeds1, seeds2, plus, top, cfg = load(root)
    N = len(F2)
    F = F1[["name", "province", "precision", "snapped_km"]].copy()
    F["v6"] = F1.verdict.map(V); F["v10"] = F2.verdict.map(V)
    F["score"] = F2.score; F["pct"] = F2.percentile; F["same"] = F2.same_verdict; F["gap"] = F2.gap
    c6, c10 = F.v6.value_counts(), F.v10.value_counts()
    F["grp"] = F.province.where(F.province.isin(GROUPS), "Diğer iller")

    # Table 3
    t3 = []
    for g in GROUPS + ["Diğer iller"]:
        s = F[F.grp == g]
        t3.append([g, len(s)] + [int((s.v6 == v).sum()) for v in "OKA"] + [int((s.v10 == v).sum()) for v in "OKA"]
                  + [int(((s.v6 == "E") | (s.v10 == "E")).sum())])
    t3.append(["Toplam", N] + [int(c6.get(v, 0)) for v in "OKA"] + [int(c10.get(v, 0)) for v in "OKA"]
              + [int(((F.v6 == "E") | (F.v10 == "E")).sum())])

    # Ek 1: provinces in fixed order, then 10-criteria score (desc), then name for ties
    order = list(PREFIX)
    E = F.assign(o=F.province.map(order.index)).sort_values(["o", "score", "name"], ascending=[True, False, True])
    E["code"] = E.groupby("province").cumcount().add(1)
    E["code"] = E.province.map(PREFIX) + "-" + E.code.map("{:02d}".format)
    E["star"] = np.where(E.snapped_km.notna(), "*", "")
    ek1 = [[r.code, r.province, LOC[r.precision] + r.star, r.v6, n(r.score), str(round(r.pct)), r.v10,
            f"%{round(r.same * 100)}"] for r in E.itertuples()]

    w = np.array([c["weight"] for c in cfg["criteria"]], float); w /= w.sum()
    a0 = 50  # Dirichlet concentration used by site_scorer: 50 * w_i
    cv = np.sqrt((1 - w) / (w * (a0 + 1)))
    prec = F.precision.isin(["address", "area"])
    v2, v1 = R["v2"], R["v1"]
    moved = int(((F.v6 == "A") & (F.v10 != "A")).sum())
    D = dict(
        N=N, c6=c6.to_dict(), c10=c10.to_dict(), t3=t3, ek1=ek1, moved=moved,
        weights={c["label"]: wi for c, wi in zip(cfg["criteria"], w)}, cv=(cv.min(), cv.max()),
        nat2=v2["national"], nat1=v1["national"], med2=v2["scored_medians"], m2p60=v2["median_minus_p60"],
        robust=(v1["robust_80"], v2["robust_80"]), rclass=v2["robust_median_by_class"],
        seeds1=seeds1, seeds2=seeds2, plus_A=plus.get("SUBOPTIMAL", 0),
        uniq2=v2["unique_locations"]["verdicts"], prec_n=int(prec.sum()),
        prec_A=(int((F[prec].v6 == "A").sum()), int((F[prec].v10 == "A").sum())),
        weak=v2["weak_criteria"], drop1=v1["drop_one"], drop2=v2["drop_one"], thr1=v1["thresholds"], thr2=v2["thresholds"],
        top=top, plain_top10_in_core=v2.get("plain_top10_in_core"),
        ank=F[F.name.str.startswith("VeriTeknik")].iloc[0], F=F,
    )
    return D


if __name__ == "__main__":
    D = compute(sys.argv[1])
    F = D.pop("F"); top = D.pop("top"); ek1 = D.pop("ek1")
    for k, v in D.items():
        print(k, ":", v)
    print(top.to_string())
    print(F.groupby(["grp", "v10"]).size().unstack(fill_value=0))
