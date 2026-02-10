# YAX Autonomy Package

ROS2 ament_python package for autonomous driving algorithms on F1TENTH vehicles.

## Package Information

- **Name**: yax_autonomy
- **Version**: 0.1.0
- **License**: MIT
- **Maintainer**: YAX Team <yax@yonsei.ac.kr>
- **Build Type**: ament_python

## Description

YAX F1TENTH autonomous driving algorithms including:
- **Wall Follow**: Follows walls using LiDAR data
- **Gap Follow**: Navigates through the largest gap in obstacles
- **Pure Pursuit**: Path tracking using pure pursuit control
- **Stanley**: Path tracking using Stanley control method
- **Waypoint Recorder**: Records vehicle trajectory for path planning

## Directory Structure

```
yax_autonomy/
├── yax_autonomy/                    # Python package
│   ├── __init__.py                  # Package initialization
│   ├── nodes/                       # ROS2 nodes
│   │   ├── __init__.py
│   │   ├── wall_follow_node.py      # Wall following algorithm
│   │   ├── gap_follow_node.py       # Gap following algorithm
│   │   ├── pure_pursuit_node.py     # Pure pursuit path tracking
│   │   ├── stanley_node.py          # Stanley control path tracking
│   │   └── waypoint_recorder_node.py # Waypoint recording utility
│   └── algorithms/                  # Algorithm implementations
│       └── __init__.py
├── launch/                          # ROS2 launch files
│   └── .gitkeep
├── config/                          # Configuration files
│   └── .gitkeep
├── resource/                        # Package resource
│   └── yax_autonomy
├── package.xml                      # ROS2 package manifest
├── setup.py                         # Python package setup
├── setup.cfg                        # Setup configuration
└── README.md                        # This file
```

## Dependencies

### Build Dependencies
- ament_cmake
- ament_python

### Runtime Dependencies
- rclpy
- sensor_msgs
- nav_msgs
- ackermann_msgs
- visualization_msgs
- geometry_msgs
- std_msgs

### Test Dependencies
- ament_copyright
- ament_flake8
- ament_pep257
- python3-pytest

## Console Scripts (Entry Points)

The following ROS2 nodes can be launched:

```bash
# Wall Follow Node
ros2 run yax_autonomy wall_follow_node

# Gap Follow Node
ros2 run yax_autonomy gap_follow_node

# Pure Pursuit Node
ros2 run yax_autonomy pure_pursuit_node

# Stanley Node
ros2 run yax_autonomy stanley_node

# Waypoint Recorder Node
ros2 run yax_autonomy waypoint_recorder_node
```

## Building the Package

```bash
# Navigate to your ROS2 workspace
cd ~/ros2_ws

# Build the package
colcon build --packages-select yax_autonomy

# Source the setup script
source install/setup.bash
```

## Running Nodes

Each node can be run individually:

```bash
# Run wall follow node with default parameters
ros2 run yax_autonomy wall_follow_node

# Run with custom parameters
ros2 run yax_autonomy wall_follow_node --ros-args -p scan_topic:=/lidar/scan -p velocity:=2.0
```

## Node Parameters

### Wall Follow Node
- `scan_topic` (string): LiDAR scan topic (default: `/scan`)
- `drive_topic` (string): Drive command topic (default: `/drive`)
- `desired_distance` (float): Desired distance from wall in meters (default: 0.5)
- `velocity` (float): Target velocity in m/s (default: 1.0)

### Gap Follow Node
- `scan_topic` (string): LiDAR scan topic (default: `/scan`)
- `drive_topic` (string): Drive command topic (default: `/drive`)
- `velocity` (float): Target velocity in m/s (default: 1.0)
- `max_steering_angle` (float): Maximum steering angle in radians (default: 0.4)

### Pure Pursuit Node
- `odom_topic` (string): Odometry topic (default: `/odom`)
- `path_topic` (string): Path topic (default: `/path`)
- `drive_topic` (string): Drive command topic (default: `/drive`)
- `lookahead_distance` (float): Lookahead distance in meters (default: 0.5)
- `velocity` (float): Target velocity in m/s (default: 1.0)
- `max_steering_angle` (float): Maximum steering angle in radians (default: 0.4)

### Stanley Node
- `odom_topic` (string): Odometry topic (default: `/odom`)
- `path_topic` (string): Path topic (default: `/path`)
- `drive_topic` (string): Drive command topic (default: `/drive`)
- `k_e` (float): Cross-track error gain (default: 0.5)
- `k_v` (float): Velocity gain (default: 0.1)
- `velocity` (float): Target velocity in m/s (default: 1.0)
- `max_steering_angle` (float): Maximum steering angle in radians (default: 0.4)

### Waypoint Recorder Node
- `odom_topic` (string): Odometry topic (default: `/odom`)
- `path_topic` (string): Recorded path topic (default: `/recorded_path`)
- `record_distance` (float): Distance between waypoints in meters (default: 0.1)
- `output_dir` (string): Output directory for saved waypoints (default: `/tmp/waypoints`)

## Implementation Notes

All node implementations include:
- Proper ROS2 node initialization and cleanup
- Parameter declaration and retrieval
- Subscriber and publisher setup
- Logging for debugging
- TODO comments for algorithm implementation

The algorithm implementations are placeholder stubs that need to be completed with actual control logic.

## Future Enhancements

- [ ] Implement wall following algorithm
- [ ] Implement gap following algorithm
- [ ] Implement pure pursuit control
- [ ] Implement Stanley control
- [ ] Add launch files for each node
- [ ] Add configuration files (YAML)
- [ ] Add unit tests
- [ ] Add visualization markers
- [ ] Add performance metrics

## License

MIT License - See LICENSE file for details

## Contact

YAX Team <yax@yonsei.ac.kr>
