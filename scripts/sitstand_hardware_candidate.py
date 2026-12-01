"""V26: experimental runtime sensor smoothing, not a fitted failure model."""

import numpy as np

V26_CONFIG = {
    "id": "V26",
    "head_com_offset_trunk_mm": [0, 0, 0],
    "nominal": False,
    "kind": "hardware_sensor_filter_candidate",
    "gyro_alpha_at_100hz": 0.5,
    "joint_velocity_alpha_at_100hz": 0.4,
    "source": "reports/sitstand_hardware_check_1126.json",
    "failure_reproduced": False,
    "training_ready": False,
    "limitations": [
        "No identified actuator, contact, or inertia correction from the failed ascent.",
        "EMA evaluated at simulation policy times with source-time exponent scaling; not native 100 Hz sampling.",
        "Gravity remains ideal: runtime accelerometer correction and complementary gravity estimator are not modeled.",
    ],
}


class HardwareSensorCandidate:
    """Apply measured gyro/velocity EMA constants to one comparison world only.

    No phase-dependent physics, external forces, or prescribed joint trajectories.
    History survives Sit/Stand/Walk transitions, and resets with the simulator.
    """

    def __init__(self, index, dt):
        self.index = index
        self.gyro_alpha = V26_CONFIG["gyro_alpha_at_100hz"] ** (dt / .01)
        self.velocity_alpha = V26_CONFIG["joint_velocity_alpha_at_100hz"] ** (dt / .01)
        self.reset()

    def reset(self):
        self.gyro = self.velocity = None

    def apply(self, observation):
        row = observation[self.index]
        if self.gyro is None:
            self.gyro = row[:3].copy()
            self.velocity = row[20:34].copy()
        else:
            self.gyro *= self.gyro_alpha
            self.gyro += (1 - self.gyro_alpha) * row[:3]
            self.velocity *= self.velocity_alpha
            self.velocity += (1 - self.velocity_alpha) * row[20:34]
        row[:3] = self.gyro
        row[20:34] = self.velocity
        if not np.isfinite(row).all():
            raise RuntimeError("Nonfinite V26 observation")
