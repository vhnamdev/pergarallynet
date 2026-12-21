# R5 external-mode loss in PX4 SITL

The patch targets PX4 v1.17.0, commit
`d6f12ad1c4f70ad3230afd7d86e971421e02fef4`. It adds the opt-in
`COM_RVR_EXT_HLD` parameter. When the rover is armed, the requested
external mode is active and PX4 flags it as unavailable, Commander
selects Hold if its arming checks allow that mode to run. Commander
stores Hold as the intended mode, so a restored link cannot resume the
previous trial. The normal PX4 failsafe evaluation runs afterward.

Apply the patch to a dedicated v1.17.0 checkout and rebuild. The default
parameter is zero. Enable it only in the dedicated R5 SITL instance.

```bash
test "$(git -C "$PX4_SRC" rev-parse HEAD)" = d6f12ad1c4f70ad3230afd7d86e971421e02fef4 && \
git -C "$PX4_SRC" apply --unidiff-zero "$PWD/ros2/px4_sitl/px4-v1.17.0-rover-external-hold.patch"
```

Use the v1.17 ROS dependencies and registered rover binary from the
[main README](../../README.md#r5-preview-and-px4-sitl). Start the
Micro XRCE-DDS Agent on UDP 18884 in an isolated ROS domain. Start the
Gazebo R1 rover with the same domain in a separate terminal. Use a Docker
image with PX4 build dependencies and Gazebo Harmonic.

```bash
export ROS_DOMAIN_ID=184 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
MicroXRCEAgent udp4 -p 18884
```

```bash
docker run --rm -it --name perga-px4-v117-hold-sitl --network host \\
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e HEADLESS=1 -e ROS_DOMAIN_ID=184 \\
  -e PX4_UXRCE_DDS_PORT=18883 -e PX4_UXRCE_DDS_NS=perga_real_sitl \\
  -e PX4_PARAM_COM_RVR_EXT_HLD=1 -v "$PX4_SRC:/work/px4" -w /work/px4 \\
  --entrypoint /bin/bash "$PX4_GZ_IMAGE" -lc 'make px4_sitl gz_r1_rover'
```

In a sourced ROS shell on domain 184, run both cases with `pymavlink`
available. The test arms the dedicated simulated rover in Hold, feeds
known wheel commands through the R5 adapter, and injects the fault only
after measuring motion. It observes PX4 mode and horizontal speed over
MAVLink on localhost, independently of the interrupted DDS link.

```bash
for fault in pi-loss dds-loss; do
  PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python ros2/px4_sitl/check_rover_failsafe.py "$fault" \\
    --container perga-px4-v117-hold-sitl --executable "$R5_REGISTERED_ROVER" \\
    --output "$(mktemp -d)/trial"
done
```

The Pi-loss case kills both adapter processes. The DDS-loss case blocks
datagrams in both directions at the loopback relay while the adapter
continues running and gets fresh local wheel commands. It then restores
the link and checks that PX4 stays in Hold. Each case requires Hold to
appear in MAVLink within 4 s, then requires horizontal speed below
0.10 m/s for at least 1 s. The reported reaction time includes the
MAVLink heartbeat reporting delay. These tests cover the simulator with
a working position estimate. R5 actuation remains gated to SITL pending
verification on the experiment hardware.
