"""Personal fork: low-speed steering torque for the Ioniq 6 (HyundaiFlagsSP.LOW_SPEED_TORQUE)."""
import unittest

import numpy as np

from opendbc.car.hyundai.interface import CarInterface
from opendbc.car.hyundai.values import CAR, CarControllerParams
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP, HyundaiSafetyFlagsSP
from opendbc.sunnypilot.car.interfaces import _initialize_hyundai_low_speed_torque

# Must match HYUNDAI_CANFD_LOW_SPEED_STEERING_LIMITS / HYUNDAI_CANFD_STEERING_LIMITS in safety/modes/hyundai_canfd.h
SAFETY_LOOKUP = [8., 11., 13.], [384., 270., 270.]
SAFETY_LOW_SPEED_MAX_SPEED = 13.  # m/s
SAFETY_LOW_SPEED_RATES = (3, 3)
SAFETY_STOCK_MAX_TORQUE = 270
SAFETY_STOCK_RATES = (2, 3)


def safety_limits(speed: float) -> tuple[int, tuple[int, int]]:
  if speed >= SAFETY_LOW_SPEED_MAX_SPEED:
    return SAFETY_STOCK_MAX_TORQUE, SAFETY_STOCK_RATES
  # safety fudges the speed down 1 m/s and the torque up 1 unit, capped at max_torque
  max_torque = min(int(np.interp(speed - 1., *SAFETY_LOOKUP) + 1.), 384)
  return max_torque, SAFETY_LOW_SPEED_RATES


def make_params(candidate, enabled: bool):
  CP = CarInterface.get_non_essential_params(candidate)
  CP_SP = CarInterface.get_non_essential_params_sp(CP, candidate)
  _initialize_hyundai_low_speed_torque(CP, CP_SP, {"HyundaiLowSpeedTorque": int(enabled)})
  return CP, CP_SP


class TestLowSpeedTorque(unittest.TestCase):
  def test_flag_only_for_ioniq_6_when_enabled(self):
    CP, CP_SP = make_params(CAR.HYUNDAI_IONIQ_6, True)
    self.assertTrue(CP_SP.flags & HyundaiFlagsSP.LOW_SPEED_TORQUE)
    self.assertTrue(CP_SP.safetyParam & HyundaiSafetyFlagsSP.LOW_SPEED_TORQUE)

    CP, CP_SP = make_params(CAR.HYUNDAI_IONIQ_6, False)
    self.assertFalse(CP_SP.flags & HyundaiFlagsSP.LOW_SPEED_TORQUE)
    self.assertFalse(CP_SP.safetyParam & HyundaiSafetyFlagsSP.LOW_SPEED_TORQUE)

    for candidate in (CAR.HYUNDAI_IONIQ_5, CAR.KIA_EV6):
      CP, CP_SP = make_params(candidate, True)
      self.assertFalse(CP_SP.flags & HyundaiFlagsSP.LOW_SPEED_TORQUE, candidate)
      self.assertFalse(CP_SP.safetyParam & HyundaiSafetyFlagsSP.LOW_SPEED_TORQUE, candidate)

  def test_stock_limits_when_disabled(self):
    CP, CP_SP = make_params(CAR.HYUNDAI_IONIQ_6, False)
    CC = CarInterface(CP, CP_SP).CC
    for speed in (0., 5., 20.):
      steer_max, params = CC.get_steer_limits(speed)
      self.assertEqual(steer_max, 270)
      self.assertEqual((params.STEER_DELTA_UP, params.STEER_DELTA_DOWN), (2, 3))

  def test_spot_values(self):
    CP, CP_SP = make_params(CAR.HYUNDAI_IONIQ_6, True)
    CC = CarInterface(CP, CP_SP).CC
    for speed, expected_max, expected_rates in ((0., 384, (3, 7)), (8., 384, (3, 7)), (9.5, 327, (3, 7)),
                                                (11., 270, (2, 3)), (25., 270, (2, 3))):
      steer_max, params = CC.get_steer_limits(speed)
      self.assertEqual(steer_max, expected_max, speed)
      self.assertEqual((params.STEER_DELTA_UP, params.STEER_DELTA_DOWN), expected_rates, speed)
    # the stock params object must not be modified
    self.assertEqual((CC.params.STEER_DELTA_UP, CC.params.STEER_DELTA_DOWN), (2, 3))

  def test_car_within_safety(self):
    CP, CP_SP = make_params(CAR.HYUNDAI_IONIQ_6, True)
    CC = CarInterface(CP, CP_SP).CC
    for speed in np.arange(0., 40., 0.05):
      steer_max, params = CC.get_steer_limits(float(speed))
      safety_max, (safety_up, safety_down) = safety_limits(float(speed))
      self.assertLessEqual(steer_max, safety_max, speed)
      self.assertLessEqual(params.STEER_DELTA_UP, safety_up, speed)
      # safety's rate down is the minimum wind-down when the driver overpowers; the car must meet it
      self.assertGreaterEqual(params.STEER_DELTA_DOWN, safety_down, speed)

  def test_blend_slower_than_wind_down(self):
    # while speeding up through the blend, the torque cap must fall slower than the stock wind-down rate,
    # otherwise the car side would clip harder than its own rate limit allows
    accel = 4.0  # m/s^2, hard EV acceleration
    dv_per_frame = accel * 0.01
    bp, v = CarControllerParams.LOW_SPEED_TORQUE_BP, CarControllerParams.LOW_SPEED_TORQUE_V
    slope = (v[0] - v[1]) / (bp[1] - bp[0])  # torque units per m/s
    self.assertLess(slope * dv_per_frame, 3)

  def test_ramps_end_before_safety_gate(self):
    self.assertLess(CarControllerParams.LOW_SPEED_RAMP_MAX_SPEED, SAFETY_LOW_SPEED_MAX_SPEED - 1.)
    self.assertLessEqual(CarControllerParams.LOW_SPEED_TORQUE_BP[-1], CarControllerParams.LOW_SPEED_RAMP_MAX_SPEED)


if __name__ == "__main__":
  unittest.main()
