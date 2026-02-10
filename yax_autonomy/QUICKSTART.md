# YAX Autonomy Package - Quick Start Guide

## Installation

### 1. Build the Package

```bash
# Navigate to your ROS2 workspace
cd ~/ros2_ws

# Build the package
colcon build --packages-select yax_autonomy

# Source the setup script
source install/setup.bash
```

### 2. Verify Installation

```bash
# Check if package is found
ros2 pkg list | grep yax_autonomy

# Check available nodes
ros2 pkg executables yax_autonomy
```

## Running Nodes

### Wall Follow Node

```bash
# Basic usage
ros2 run yax_autonomy wall_follow_node

# With custom parameters
ros2 run yax_autonomy wall_follow_node --ros-args \
  -p scan_topic:=/lidar/scan \
  -p drive_topic:=/cmd_vel \
  -p desired_distance:=0.3 \
  -p velocity:=2.0
```

### Gap Follow Node

```bash
# Basic usage
ros2 run yax_autonomy gap_follow_node

# With custom parameters
ros2 run yax_autonomy gap_follow_node --ros-args \
  -p scan_topic:=/lidar/scan \
  -p velocity:=1.5 \
  -p max_steering_angle:=0.35
```

### Pure Pursuit Node

```bash
# Basic usage
ros2 run yax_autonomy pure_pursuit_node

# With custom parameters
ros2 run yax_autonomy pure_pursuit_node --ros-args \
  -p lookahead_distance:=0.8 \
  -p velocity:=1.0 \
  -p max_steering_angle:=0.4
```

### Stanley Node

```bash
# Basic usage
ros2 run yax_autonomy stanley_node

# With custom parameters
ros2 run yax_autonomy stanley_node --ros-args \
  -p k_e:=0.5 \
  -p k_v:=0.1 \
  -p velocity:=1.0
```

### Waypoint Recorder Node

```bash
# Basic usage
ros2 run yax_autonomy waypoint_recorder_node

# With custom parameters
ros2 run yax_autonomy waypoint_recorder_node --ros-args \
  -p record_distance:=0.05 \
  -p output_dir:=/home/user/waypoints
```

## Testing Nodes

### 1. Check Node Status

```bash
# List all running nodes
ros2 node list

# Get node info
ros2 node info /wall_follow_node
```

### 2. Monitor Topics

```bash
# List all topics
ros2 topic list

# Echo a topic
ros2 topic echo /drive

# Check topic info
ros2 topic info /scan
```

### 3. View Node Parameters

```bash
# List all parameters
ros2 param list /wall_follow_node

# Get a parameter value
ros2 param get /wall_follow_node scan_topic

# Set a parameter value
ros2 param set /wall_follow_node velocity 2.0
```

## Common Issues

### Issue: Package not found
**Solution**: Make sure you've built and sourced the workspace:
```bash
colcon build --packages-select yax_autonomy
source install/setup.bash
```

### Issue: Import errors for ROS2 packages
**Solution**: Install ROS2 dependencies:
```bash
rosdep install --from-paths src --ignore-src -r -y
```

### Issue: Node crashes on startup
**Solution**: Check the logs:
```bash
ros2 run yax_autonomy wall_follow_node --ros-args --log-level debug
```

## Development Workflow

### 1. Edit Node Code

Edit the node files in `yax_autonomy/nodes/`:
- `wall_follow_node.py`
- `gap_follow_node.py`
- `pure_pursuit_node.py`
- `stanley_node.py`
- `waypoint_recorder_node.py`

### 2. Rebuild Package

```bash
colcon build --packages-select yax_autonomy
source install/setup.bash
```

### 3. Test Changes

```bash
ros2 run yax_autonomy <node_name>
```

## File Locations

- **Source code**: `yax_autonomy/nodes/`
- **Algorithms**: `yax_autonomy/algorithms/` (for future implementations)
- **Launch files**: `launch/` (create your launch files here)
- **Config files**: `config/` (create your YAML/JSON configs here)
- **Package manifest**: `package.xml`
- **Setup script**: `setup.py`

## Next Steps

1. **Implement algorithms**: Add control logic to each node
2. **Create launch files**: Add `.py` or `.xml` launch files in `launch/`
3. **Add configuration**: Create YAML files in `config/`
4. **Write tests**: Add unit tests for each algorithm
5. **Add visualization**: Include RViz markers for debugging

## Useful ROS2 Commands

```bash
# Build with verbose output
colcon build --packages-select yax_autonomy --event-handlers console_direct+

# Clean build
colcon build --packages-select yax_autonomy --cmake-clean-cache

# Run with logging
ros2 run yax_autonomy wall_follow_node --ros-args --log-level debug

# Record bag file
ros2 bag record /scan /odom /drive

# Play bag file
ros2 bag play rosbag2_2024_02_10-12_00_00

# Launch RViz
rviz2

# Check dependencies
rosdep check --from-paths src --ignore-src
```

## Documentation

- **README.md**: Full package documentation
- **PACKAGE_STRUCTURE.md**: Detailed file structure
- **QUICKSTART.md**: This file

## Support

For issues or questions, contact: YAX Team <yax@yonsei.ac.kr>
