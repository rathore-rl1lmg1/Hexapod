"""AX-12A (Dynamixel Protocol 1.0) bus for the 18 leg servos.

Reads present position and speed of every servo, and writes all goal positions in one sync-write packet.
``FakeBus`` has the same interface and needs no hardware (for testing the deploy code on a PC).
"""

from __future__ import annotations

import math

ADDR_TORQUE_ENABLE = 24
ADDR_CW_COMPLIANCE_MARGIN = 26
ADDR_CCW_COMPLIANCE_MARGIN = 27
ADDR_CW_COMPLIANCE_SLOPE = 28
ADDR_CCW_COMPLIANCE_SLOPE = 29
ADDR_GOAL_POSITION = 30
ADDR_MOVING_SPEED = 32
ADDR_TORQUE_LIMIT = 34
ADDR_PRESENT_POSITION = 36  # 2 bytes, followed by present speed (38, 2 bytes)

# AX-12A: 300 degrees over ticks 0..1023; speed unit ~0.111 rpm, bit 10 set = clockwise.
RAD_PER_TICK = math.radians(300.0) / 1023.0
RAD_S_PER_SPEED_UNIT = 0.111 * 2.0 * math.pi / 60.0
MAX_TICK = 1023


def speed_to_rad_s(raw: int) -> float:
    """Present-speed register to rad/s, counter-clockwise (increasing ticks) positive."""
    magnitude = (raw & 0x3FF) * RAD_S_PER_SPEED_UNIT
    return -magnitude if raw & 0x400 else magnitude


class Ax12Bus:
    def __init__(self, port: str, baudrate: int, ids: list[int]):
        import dynamixel_sdk as dxl

        self._dxl = dxl
        self.ids = list(ids)
        self._port = dxl.PortHandler(port)
        self._packet = dxl.PacketHandler(1.0)
        if not self._port.openPort():
            raise RuntimeError(f"Could not open {port}. Check the cable and that you are in the 'dialout' group.")
        if not self._port.setBaudRate(baudrate):
            self._port.closePort()
            raise RuntimeError(f"Could not set {baudrate} baud on {port}")
        self._sync_goal = dxl.GroupSyncWrite(self._port, self._packet, ADDR_GOAL_POSITION, 2)

    def close(self) -> None:
        self._port.closePort()

    def _check(self, result: int, error: int, servo_id: int) -> None:
        if result != self._dxl.COMM_SUCCESS:
            raise RuntimeError(f"Servo {servo_id}: {self._packet.getTxRxResult(result)}")
        if error:
            raise RuntimeError(f"Servo {servo_id}: {self._packet.getRxPacketError(error)}")

    def _write1(self, servo_id: int, address: int, value: int) -> None:
        result, error = self._packet.write1ByteTxRx(self._port, servo_id, address, int(value))
        self._check(result, error, servo_id)

    def _write2(self, servo_id: int, address: int, value: int) -> None:
        result, error = self._packet.write2ByteTxRx(self._port, servo_id, address, int(value))
        self._check(result, error, servo_id)

    def missing_ids(self) -> list[int]:
        """IDs that do not answer a ping."""
        missing = []
        for servo_id in self.ids:
            _, result, _ = self._packet.ping(self._port, servo_id)
            if result != self._dxl.COMM_SUCCESS:
                missing.append(servo_id)
        return missing

    def configure(self, torque_limit: int, compliance_margin: int, compliance_slope: int) -> None:
        for servo_id in self.ids:
            self._write2(servo_id, ADDR_TORQUE_LIMIT, torque_limit)
            for address in (ADDR_CW_COMPLIANCE_MARGIN, ADDR_CCW_COMPLIANCE_MARGIN):
                self._write1(servo_id, address, compliance_margin)
            for address in (ADDR_CW_COMPLIANCE_SLOPE, ADDR_CCW_COMPLIANCE_SLOPE):
                self._write1(servo_id, address, compliance_slope)

    def set_speed(self, raw_speed: int) -> None:
        """Moving speed for every servo: 1-1023 (~0.111 rpm each), 0 = maximum."""
        for servo_id in self.ids:
            self._write2(servo_id, ADDR_MOVING_SPEED, raw_speed)

    def set_torque(self, enabled: bool) -> None:
        for servo_id in self.ids:
            self._write1(servo_id, ADDR_TORQUE_ENABLE, int(enabled))

    def read(self) -> tuple[list[int], list[float]]:
        """Present ticks and speeds (rad/s, increasing ticks positive) of every servo, in ``ids`` order."""
        ticks, speeds = [], []
        for servo_id in self.ids:
            value, result, error = self._packet.read4ByteTxRx(self._port, servo_id, ADDR_PRESENT_POSITION)
            self._check(result, error, servo_id)
            ticks.append(value & 0xFFFF)
            speeds.append(speed_to_rad_s((value >> 16) & 0xFFFF))
        return ticks, speeds

    def write_goal_ticks(self, ticks: list[int]) -> None:
        """All goal positions in one sync-write packet (clamped to 0..1023)."""
        self._sync_goal.clearParam()
        for servo_id, tick in zip(self.ids, ticks):
            tick = max(0, min(MAX_TICK, int(round(tick))))
            self._sync_goal.addParam(servo_id, [tick & 0xFF, (tick >> 8) & 0xFF])
        result = self._sync_goal.txPacket()
        if result != self._dxl.COMM_SUCCESS:
            raise RuntimeError(f"Sync write failed: {self._packet.getTxRxResult(result)}")


class FakeBus:
    """Stand-in for ``Ax12Bus`` without hardware: every servo reaches its goal instantly."""

    def __init__(self, ids: list[int], start_ticks: list[int] | None = None):
        self.ids = list(ids)
        self.ticks = list(start_ticks) if start_ticks else [512] * len(ids)
        self._last = list(self.ticks)

    def close(self) -> None:
        pass

    def missing_ids(self) -> list[int]:
        return []

    def configure(self, *args, **kwargs) -> None:
        pass

    def set_speed(self, raw_speed: int) -> None:
        pass

    def set_torque(self, enabled: bool) -> None:
        pass

    def read(self) -> tuple[list[int], list[float]]:
        speeds = [(t - p) * RAD_PER_TICK / 0.02 for t, p in zip(self.ticks, self._last)]
        self._last = list(self.ticks)
        return list(self.ticks), speeds

    def write_goal_ticks(self, ticks: list[int]) -> None:
        self.ticks = [max(0, min(MAX_TICK, int(round(t)))) for t in ticks]
