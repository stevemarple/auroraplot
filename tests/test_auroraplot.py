#!/usr/bin/env python

import unittest
from decimal import Decimal

import numpy as np

from auroraplot import str_units, wrap_degrees, wrap_degrees_pm180


class TestStrUnits(unittest.TestCase):
    def test_floats(self) -> None:
        self.assertEqual("1.3 mm", str_units(1.3e-3, "m"))
        self.assertEqual("1.3 m", str_units(1.3, "m"))
        self.assertEqual("1.3 km", str_units(1.3e3, "m"))
        self.assertEqual("-1.3 mm", str_units(-1.3e-3, "m"))
        self.assertEqual("-1.3 m", str_units(-1.3, "m"))
        self.assertEqual("-1.3 km", str_units(-1.3e3, "m"))

        self.assertEqual("0.0013 °C", str_units(1.3e-3, "°C"))
        self.assertEqual("1.3 °C", str_units(1.3, "°C"))
        self.assertEqual("1300 °C", str_units(1.3e3, "°C"))
        self.assertEqual("-0.0013 °C", str_units(-1.3e-3, "°C"))
        self.assertEqual("-1.3 °C", str_units(-1.3, "°C"))
        self.assertEqual("-1300 °C", str_units(-1.3e3, "°C"))

    def test_angular_degrees(self) -> None:
        # No separator
        self.assertEqual("0.0013°", str_units(1.3e-3, "°"))
        self.assertEqual("1.3°", str_units(1.3, "°"))
        self.assertEqual("1300°", str_units(1.3e3, "°"))
        self.assertEqual("-0.0013°", str_units(-1.3e-3, "°"))
        self.assertEqual("-1.3°", str_units(-1.3, "°"))
        self.assertEqual("-1300°", str_units(-1.3e3, "°"))

        # With N/S direction indicator. No separator, no sign, just the correct N/S indication
        dd = ("N", "S")
        self.assertEqual("0.0013°N", str_units(1.3e-3, "°", degrees_dir=dd))
        self.assertEqual("1.3°N", str_units(1.3, "°", degrees_dir=dd))
        self.assertEqual("1300°N", str_units(1.3e3, "°", degrees_dir=dd))
        self.assertEqual("0.0013°S", str_units(-1.3e-3, "°", degrees_dir=dd))
        self.assertEqual("1.3°S", str_units(-1.3, "°", degrees_dir=dd))
        self.assertEqual("1300°S", str_units(-1.3e3, "°", degrees_dir=dd))

    def test_decimals(self) -> None:
        # No separator
        self.assertEqual("0.0013°", str_units(Decimal("0.0013"), "°"))
        self.assertEqual("1.3°", str_units(Decimal("1.3"), "°"))
        self.assertEqual("1300°", str_units(Decimal(1300), "°"))
        self.assertEqual("-0.0013°", str_units(Decimal("-0.0013"), "°"))
        self.assertEqual("-1.3°", str_units(Decimal("-1.3"), "°"))
        self.assertEqual("-1300°", str_units(Decimal(-1300), "°"))

        # With N/S direction indicator. No separator, no sign, just the correct N/S indication
        dd = ("N", "S")
        self.assertEqual("0.0013°N", str_units(Decimal("0.0013"), "°", degrees_dir=dd))
        self.assertEqual("1.3°N", str_units(Decimal("1.3"), "°", degrees_dir=dd))
        self.assertEqual("1300°N", str_units(Decimal(1300), "°", degrees_dir=dd))
        self.assertEqual("0.0013°S", str_units(Decimal("-0.0013"), "°", degrees_dir=dd))
        self.assertEqual("1.3°S", str_units(Decimal("-1.3"), "°", degrees_dir=dd))
        self.assertEqual("1300°S", str_units(Decimal(-1300), "°", degrees_dir=dd))


class TestDt64tools(unittest.TestCase):
    @staticmethod
    def get_angles(data_type: type[float] | type[int]) -> list:
        a = [
            -720,
            -600,
            -480,
            -360,
            -240,
            -120,
            -180,
            0,
            120,
            180,
            240,
            360,
            480,
            600,
            720,
        ]
        return [data_type(a) for a in a]  # pyrefly: ignore[unnecessary-type-conversion]

    def test_wrap_degrees(self) -> None:
        expected_list = [
            0,
            120,
            240,
            0,
            120,
            240,
            180,
            0,
            120,
            180,
            240,
            0,
            120,
            240,
            0,
        ]
        for t, expected in zip(self.get_angles(int), expected_list):
            self.assertEqual(wrap_degrees(t), int(expected))  # pyrefly: ignore[unnecessary-type-conversion]

        for t, expected in zip(self.get_angles(float), expected_list):
            self.assertEqual(wrap_degrees(t), float(expected))

        results_array = wrap_degrees(np.array(self.get_angles(int)))
        self.assertIsInstance(results_array, np.ndarray)

        for result, expected in zip(results_array, expected_list):
            self.assertEqual(result, expected)

        results_array = wrap_degrees(np.array(self.get_angles(float)))
        self.assertIsInstance(results_array, np.ndarray)
        for result, expected in zip(results_array, expected_list):
            self.assertEqual(result, expected)

    def test_wrap_degrees_pm180(self) -> None:
        expected_list = [
            0,
            120,
            -120,
            0,
            120,
            -120,
            -180,
            0,
            120,
            -180,
            -120,
            0,
            120,
            -120,
            0,
        ]
        for t, expected in zip(self.get_angles(int), expected_list):
            self.assertEqual(wrap_degrees_pm180(t), int(expected))  # pyrefly: ignore[unnecessary-type-conversion]

        for t, expected in zip(self.get_angles(float), expected_list):
            self.assertEqual(wrap_degrees_pm180(t), float(expected))

        results_array = wrap_degrees_pm180(np.array(self.get_angles(int)))
        self.assertIsInstance(results_array, np.ndarray)
        for result, expected in zip(results_array, expected_list):
            self.assertEqual(result, expected)

        results_array = wrap_degrees_pm180(np.array(self.get_angles(float)))
        self.assertIsInstance(results_array, np.ndarray)
        for result, expected in zip(results_array, expected_list):
            self.assertEqual(result, expected)
