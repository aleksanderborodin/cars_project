def drive(v, lateral, yaw, previous_steer, previous_gas, previous_brake,
          steer_ref, near, mid, far, reach):
    curvature = 0.055 * abs(steer_ref)
    if reach >= 15.0:
        entry_heading = atan2(near, 7.0)
        mid_heading = atan2(mid - near, 8.0)
        entry_spacing = 0.5 * (hypot(7.0, near) + hypot(8.0, mid - near))
        curvature = max(curvature, abs(mid_heading - entry_heading) / entry_spacing)
        if reach >= 25.0:
            far_heading = atan2(far - mid, 10.0)
            far_spacing = 0.5 * (hypot(8.0, mid - near) + hypot(10.0, far - mid))
            curvature = max(curvature, 0.85 * abs(far_heading - mid_heading) / far_spacing)

    slip = abs(atan2(lateral, max(abs(v), 1.0)))
    bend_start = clip((curvature - 0.020) / 0.008, 0.0, 1.0)
    bend_end = clip((0.060 - curvature) / 0.022, 0.0, 1.0)
    bend_preview = clip((reach - 17.0) / 8.0, 0.0, 1.0)
    bend_window = bend_start * bend_end * bend_preview
    stable_bend = clip((0.15 - slip) / 0.08, 0.0, 1.0)
    lateral_budget = 78.0 + (16.0 + 14.0 * stable_bend) * bend_window
    curve_speed = sqrt(lateral_budget / max(curvature, 0.015))
    visibility_speed = 26.0 + 1.7 * max(0.0, reach - 7.0)
    straightness = clip((0.020 - curvature) / 0.010, 0.0, 1.0)
    clear_preview = clip((reach - 23.0) / 5.0, 0.0, 1.0)
    straight_bonus = straightness * clear_preview
    target = min(60.0 + 12.0 * straight_bonus, curve_speed,
                 visibility_speed + 7.0 * straight_bonus)

    lateral_load = v * v * curvature / lateral_budget
    grip_margin = clip((0.94 - lateral_load) / 0.50, 0.0, 1.0)
    road_margin = clip((reach - 14.0) / 9.0, 0.0, 1.0)
    alignment_margin = clip((0.15 - slip) / 0.10, 0.0, 1.0)
    gas_ceiling = 0.65 + 0.30 * min(grip_margin, road_margin, alignment_margin)
    gas = clip(0.12 * (target - v), 0.0, gas_ceiling) * clip(1.0 - slip / 0.6, 0.1, 1.0)
    large_slip = clip((slip - 0.13) / 0.18, 0.0, 1.0)
    high_speed = clip((v - 20.0) / 18.0, 0.0, 1.0)
    gas = gas * (1.0 - 0.75 * large_slip * high_speed)
    brake = clip(0.07 * (v - target - 0.8), 0.0, 0.72)
    return steer_ref, gas, brake
