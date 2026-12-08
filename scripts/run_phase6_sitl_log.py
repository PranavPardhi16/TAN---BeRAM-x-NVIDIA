from pathlib import Path
import time
import pandas as pd
from pymavlink import mavutil

Path("outputs").mkdir(exist_ok=True)

master = mavutil.mavlink_connection("tcp:127.0.0.1:5762")
print("Waiting for SITL heartbeat...")
master.wait_heartbeat(timeout=30)
print(f"Connected (sys={master.target_system}, comp={master.target_component})")

def set_param(name: str, value: float):
    master.mav.param_set_send(
        master.target_system,
        master.target_component,
        name.encode("utf-8"),
        float(value),
        mavutil.mavlink.MAV_PARAM_TYPE_REAL32,
    )

# Request GLOBAL_POSITION_INT (33) and SIMSTATE (164) at 2 Hz
for msg_id in (33, 164):
    master.mav.command_long_send(
        master.target_system, master.target_component,
        mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
        0, msg_id, 500000, 0, 0, 0, 0, 0
    )

# Switch to GUIDED, arm, and take off to 30 m
master.set_mode("GUIDED")
time.sleep(1)
master.arducopter_arm()
master.motors_armed_wait()
print("Armed. Taking off to 30 m...")
master.mav.command_long_send(
    master.target_system, master.target_component,
    mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
    0, 0, 0, 0, 0, 0, 0, 30.0
)
time.sleep(12)

# Command constant velocity NE (5 m/s N, 5 m/s E)
def send_vel(vn: float, ve: float, vd: float = 0.0):
    master.mav.set_position_target_local_ned_send(
        0, master.target_system, master.target_component,
        mavutil.mavlink.MAV_FRAME_LOCAL_NED,
        0b0000111111000111, 0, 0, 0, vn, ve, vd, 0, 0, 0, 0, 0
    )

rows = []
t0 = time.time()
gps_disabled = False
print("Logging 60 s flight (GPS will be disabled at t=20 s)...")

while (elapsed := time.time() - t0) < 60.0:
    send_vel(5.0, 5.0, 0.0)
    if elapsed >= 20.0 and not gps_disabled:
        print("t=20s -> Injecting GPS outage (SIM_GPS_DISABLE=1)")
        set_param("SIM_GPS_DISABLE", 1.0)
        gps_disabled = True

    msg = master.recv_match(type=["GLOBAL_POSITION_INT", "SIMSTATE"], blocking=True, timeout=1.0)
    if msg and msg.get_type() == "GLOBAL_POSITION_INT":
        rows.append({
            "t_s": round(elapsed, 2),
            "gps_disabled": int(gps_disabled),
            "est_lat": msg.lat / 1e7,
            "est_lon": msg.lon / 1e7,
            "alt_msl_m": msg.alt / 1000.0,
            "rel_alt_m": msg.relative_alt / 1000.0,
            "vx_mps": msg.vx / 100.0,
            "vy_mps": msg.vy / 100.0,
        })

set_param("SIM_GPS_DISABLE", 0.0)
master.set_mode("LAND")
df = pd.DataFrame(rows)
df.to_csv("outputs/sitl_flight_log.csv", index=False)
print(f"Saved {len(df)} telemetry rows -> outputs/sitl_flight_log.csv")
