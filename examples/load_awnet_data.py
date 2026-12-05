#!/usr/bin/env python

# Demonstrate loading AuroraWatchNet data.


import logging

import matplotlib.pyplot as plt
import numpy as np

import auroraplot as ap

# pyrefly: ignore[unused-import]
import auroraplot.datasets.aurorawatchnet
from auroraplot.magdata import MagData
from auroraplot.temperaturedata import TemperatureData
from auroraplot.voltagedata import VoltageData

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


# def show_grid_for_all_axes(h: plt.Axes | Iterable[plt.Axes] | Any):
#     if isinstance(h, plt.Axes):
#         h.grid(True)
#     else:
#         for _ in h:
#             _.grid(True)


st = np.datetime64("2025-01-01T00:00:00")
et = np.datetime64("2025-01-08T00:00:00")

mag_data = ap.load_data("AWN", "LAN1", "MagData", st, et, archive="realtime")
assert mag_data is not None, "No magnetometer data could be loaded"
assert isinstance(mag_data, MagData)  # Narrow the type to get type hinting
mag_data.plot(show_grid=True)


temperature_data = ap.load_data("AWN", "LAN1", "TemperatureData", st, et)
assert temperature_data is not None, "No temperature data could be loaded"
assert isinstance(temperature_data, TemperatureData)  # Narrow the type to get type hinting
temperature_data.plot(show_grid=True)


voltage_data = ap.load_data("AWN", "LAN1", "VoltageData", st, et)
assert voltage_data is not None, "No voltage data could be loaded"
assert isinstance(voltage_data, VoltageData)  # Narrow the type to get type hinting
voltage_data.plot(show_grid=True)


plt.show()
