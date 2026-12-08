from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
from pymavlink import mavutil

master = mavutil.mavlink_connection("tcp:127.0.0.1:5762")
print("Waiting for SITL heartbeat...")
master.wait_heartbeat(timeout=30)
print(f"Connected (System {master.target_system}, Component {master.target_component})")

# Request GLOBAL_POSITION_INT (message ID 33) at 2 Hz (500,000 us)
master.mav.command_long_send(
    master.target_system,
    master.target_component,
    mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
    0,
    mavutil.mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT,
    500000,
    0, 0, 0, 0, 0
)

msg = master.recv_match(type="GLOBAL_POSITION_INT", blocking=True, timeout=15)
if not msg:
    raise TimeoutError("No GLOBAL_POSITION_INT received from SITL.")

lat = msg.lat / 1e7
lon = msg.lon / 1e7
alt_msl = msg.alt / 1000.0
print(f"Drone GPS: lat={lat:.6f}, lon={lon:.6f}, alt_msl={alt_msl:.1f} m")

for tif in sorted(Path("data/dem").glob("*.tif")):
    with rasterio.open(tif) as src:
        b = src.bounds
        if b.left <= lon <= b.right and b.bottom <= lat <= b.top:
            row, col = src.index(lon, lat)
            r0, c0 = max(0, row - 1), max(0, col - 1)
            win = Window(c0, r0, min(3, src.width - c0), min(3, src.height - r0))
            patch = src.read(1, window=win)
            center_elev = float(src.read(1, window=Window(col, row, 1, 1))[0, 0])

            print(f"Matched tile: {tif.name}")
            print(f"GLO-30 DSM elevation at drone: {center_elev:.1f} m (3x3 mean: {np.mean(patch):.1f} m)")
            print(f"Estimated clearance (MSL - DSM): {alt_msl - center_elev:.1f} m")
            break
else:
    print("No DEM tile in data/dem covers the drone's current coordinates.")
