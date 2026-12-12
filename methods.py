"""Method definitions: the proposed framework, its ablations and baselines."""

PROBECAST = dict(name="ProbeCast", data="ids", bcast="ids", witness="multi", hello="multi",
                 fusion="wow", decision="tcn", lossc=True)

BASELINES = {
    "Watchdog-Beta": dict(data="shortest", bcast="mpr", witness="self", hello="none",
                          fusion="deviation", decision="beta", lossc=False),
    "GNDA-rules": dict(data="shortest", bcast="nkb", witness="self", hello="none",
                       fusion="naive", decision="rules", lossc=False),
    "LTECNN-snap": dict(data="shortest", bcast="mpr", witness="self", hello="none",
                        fusion="none", decision="ltecnn", lossc=False, blacklist=True),
    "Bandit-TS": dict(data="thompson", bcast="mpr", witness="self", hello="none",
                      fusion="naive", decision="beta", lossc=False),
    "RecFilter": dict(data="shortest", bcast="mpr", witness="self", hello="none",
                      fusion="cluster", decision="beta", lossc=False),
    "Passive-TDS": dict(data="shortest", bcast="mpr", witness="multi", hello="multi",
                        fusion="wow", decision="tcn", lossc=True),
}

ABLATIONS = {
    "Full": dict(PROBECAST),
    "w/o directed scheduling": dict(PROBECAST, data="shortest", bcast="mpr"),
    "w/o co-witnesses": dict(PROBECAST, witness="self"),
    "w/o Hello verification": dict(PROBECAST, hello="single"),
    "w/o robust fusion": dict(PROBECAST, fusion="naive_capped"),
    "w/o loss correction": dict(PROBECAST, lossc=False),
    "w/o temporal detector": dict(PROBECAST, decision="posterior"),
}

ALL = dict(BASELINES)
ALL["ProbeCast-cal"] = dict(PROBECAST, hello_cal=True)
ALL["ProbeCast"] = PROBECAST
for k, v in ABLATIONS.items():
    if k != "Full":
        ALL["Abl: " + k] = v
