#!/usr/bin/env python
import auroraplot as ap
import auroraplot.data
import auroraplot.dt64tools as dt64
import auroraplot.datasets.lancsrio
import auroraplot.filter
import auroraplot.riodata
from auroraplot.riodata.qdc_algorithms import UpperEnvelope
import logging
import matplotlib as mpl
import numpy as np
import os
from pathlib import Path
import pickle
from typing import Any, Union

if os.name == "posix" and ("DISPLAY" not in os.environ or not os.environ["DISPLAY"]):
    mpl.use("Agg")

import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

PathType = Union[str, Path]

save_dir = Path.home() / "Auroraplot"


def pickle_save(obj: Any, path: PathType):
    p = Path(path)
    if p.suffix != ".pickle":
        p = Path(str(p) + ".pickle")
    print(f"Saving to {p}")
    if not p.parent.exists():
        p.parent.mkdir(parents=True)
    with open(p, "wb") as f:
        pickle.dump(obj, f)


def pickle_load(path: PathType):
    p = Path(path)
    if p.suffix != ".pickle":
        p = Path(str(p) + ".pickle")
    print(f"Loading from {p}")
    with open(p, "rb") as f:
        return pickle.load(f)


def save_fig(fh: plt.Figure, path: PathType):
    plt.savefig(str(path), dpi=150)


def main():
    # Set default values for figure
    mpl.rcParams["figure.facecolor"] = "w"
    mpl.rcParams["figure.figsize"] = [8, 6]
    mpl.rcParams["figure.subplot.bottom"] = 0.1
    mpl.rcParams["figure.subplot.left"] = 0.12
    mpl.rcParams["figure.subplot.right"] = 0.925
    mpl.rcParams["figure.subplot.top"] = 0.85
    mpl.rcParams["axes.grid"] = True
    mpl.rcParams["legend.fontsize"] = "medium"
    mpl.rcParams["legend.numpoints"] = 1

    t = np.datetime64("2026-11-10")
    project = "LANCSRIO"
    site = "AND3"
    # site = "KIL1"
    channels = ["1"]

    qdc_cadence = np.timedelta64(10, "s")
    q = dt64.floor(t, qdc_cadence)
    print(q)

    qdc_t, qdc_load_st, qdc_load_et = auroraplot.riodata.RioData.calculate_qdc_create_times(t, project, site)
    qdc_load_et = qdc_load_st + np.timedelta64(8, "D")

    print(f"Making QDC for {auroraplot.format_project_site(project, site)}")
    print(f"QDC: {qdc_t} ({dt64.fmt_dt64_range(qdc_load_st, qdc_load_et)})")
    power_data = ap.load_data(
        project,
        site,
        data_type="RioPower",
        start_time=qdc_load_st,
        end_time=qdc_load_et,
        channels=channels,
    )
    pickle_save(power_data, save_dir / "power_data")
    print(power_data)
    fh = plt.figure()
    ah = fh.gca()
    power_data.plot(channels=channels, axes=ah, label="Original data")
    plt.show(block=False)

    sliding_median_filter = auroraplot.filter.SlidingMedianFilter(window=np.timedelta64(590, "s"), cadence=qdc_cadence)
    smoothed_power_data = sliding_median_filter(power_data, inplace=False)
    print(smoothed_power_data)
    smoothed_power_data.plot(channels=channels, axes=ah, label="Smoothed data", color="red")
    ah.legend()
    plt.show(block=False)
    pickle_save(smoothed_power_data, save_dir / "smoothed_power_data")

    qdc_algorithm = UpperEnvelope(rows=[1, 2])
    qdc = power_data.make_qdc(qdc_algorithm, cadence=qdc_cadence)
    print(qdc)
    pickle_save(qdc, save_dir / "qdc")

    sgf_2h = auroraplot.filter.SavitzkyGolayFilter(
        polyorder=3, window=np.timedelta64(7210, "s"), cadence=np.timedelta64(10, "s"), mode="wrap"
    )
    smoothed_qdc = sgf_2h(qdc)
    print(smoothed_qdc)
    pickle_save(smoothed_qdc, save_dir / "smoothed_qdc")

    fh_qdc = plt.figure()
    ah_qdc = fh_qdc.gca()
    qdc.plot(channels=channels, title="QDC comparison", axes=ah_qdc, label="Original")
    smoothed_qdc.plot(channels=channels, axes=ah_qdc, label="Savitzky-Golay filter 2h window", color="red")
    ah_qdc.legend()
    save_fig(fh_qdc, save_dir / "qdc_comparison.png")
    plt.show(block=False)

    aligned_qdc = smoothed_qdc.align(power_data)
    pickle_save(aligned_qdc, save_dir / "aligned_qdc.png")
    fh_aligned = plt.figure()
    ah_aligned = fh_aligned.gca()
    power_data.plot(channels=channels, title="Aligned QDC comparison", axes=ah_aligned, label="Power")
    aligned_qdc.plot(channels=channels, axes=ah_aligned, label="QDC", color="red")
    save_fig(fh_aligned, save_dir / "aligned_qdc")
    plt.show(block=False)

    # Plot the aligned QDC back onto the original power plot
    plt.figure(fh)
    aligned_qdc.plot(channels=channels, axes=ah, label="QDC", color="orange", linewidth=2)
    ah.legend()
    save_fig(fh, save_dir / "rio_power.png")
    plt.show(block=False)

    absorption = power_data.calculate_absorption(smoothed_qdc)
    print(absorption)
    pickle_save(absorption, save_dir / "absorption")
    absorption.plot()
    save_fig(absorption, save_dir / "absorption.png")
    plt.show(block=False)

    plt.show()


if __name__ == "__main__":
    main()
