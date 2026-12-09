def drive(v, lateral, yaw, previous_steer, previous_gas, previous_brake,
          steer_ref, near, mid, far, reach):
    target = 60.0
    steer = steer_ref
    slip = abs(atan2(lateral, max(abs(v), 1.0)))
    gas = clip(0.12 * (target - v), 0.0, 0.65) * clip(1.0 - slip / 0.6, 0.1, 1.0)
    brake = clip(0.08 * (v - target), 0.0, 0.8)
    return steer, gas, brake
