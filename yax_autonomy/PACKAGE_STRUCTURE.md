# YAX Autonomy Package Structure

## Complete Package Layout

```
yax_autonomy/
├── yax_autonomy/                           # Main Python package
│   ├── __init__.py                         # Package initialization with version info
│   ├── nodes/                              # ROS2 node implementations
│   │   ├── __init__.py                     # Nodes subpackage
│   │   ├── wall_follow_node.py             # Wall following algorithm node
│   │   ├── gap_follow_node.py              # Gap following algorithm node
│   │   ├── pure_pursuit_node.py            # Pure pursuit path tracking node
│   │   ├── stanley_node.py                 # Stanley control path tracking node
│   │   └── waypoint_recorder_node.py       # Waypoint recording utility node
│   └── algorithms/                         # Algorithm implementations (future)
│       └── __init__.py                     # Algorithms subpackage
├── launch/                                 # ROS2 launch files (future)
│   └── .gitkeep                            # Placeholder for launch files
├── config/                                 # Configuration files (future)
│   └── .gitkeep                            # Placeholder for config files
├── resource/                               # Package resource files
│   └── yax_autonomy                        # Package resource marker
├── package.xml                             # ROS2 package manifest
├── setup.py                                # Python setuptools configuration
├── setup.cfg                               # Setup configuration
├── README.md                               # Package documentation
└── PACKAGE_STRUCTURE.md                    # This file
```

## File Descriptions

### Core Package Files

#### `package.xml`
ROS2 package manifest following format 3 specification:
- Package name: `yax_autonomy`
- Version: `0.1.0`
- Build type: `ament_python`
- License: MIT
- Declares all dependencies (rclpy, sensor_msgs, nav_msgs, ackermann_msgs, etc.)
- Includes test dependencies for linting and testing

#### `setup.py`
Python setuptools configuration:
- Defines package metadata
- Configures data files for launch/ and config/ directories
- Defines 5 console script entry points for ROS2 nodes
- Specifies package dependencies

#### `setup.cfg`
Setuptools configuration for development and installation paths

#### `resource/yax_autonomy`
Empty resource file required by ament_python for package discovery

### Python Package Files

#### `yax_autonomy/__init__.py`
Package initialization with metadata:
- Version: 0.1.0
- Author: YAX Team
- Email: yax@yonsei.ac.kr

#### `yax_autonomy/nodes/__init__.py`
Nodes subpackage initialization

#### `yax_autonomy/algorithms/__init__.py`
Algorithms subpackage initialization (for future algorithm implementations)

### Node Implementations

#### `wall_follow_node.py`
Wall Following Algorithm Node
- **Subscribes to**: LaserScan messages
- **Publishes to**: AckermannDriveStamped commands
- **Parameters**:
  - `scan_topic`: LiDAR scan topic
  - `drive_topic`: Drive command topic
  - `desired_distance`: Target distance from wall
  - `velocity`: Target velocity
- **Algorithm**: TODO - Implement wall following logic

#### `gap_follow_node.py`
Gap Following Algorithm Node
- **Subscribes to**: LaserScan messages
- **Publishes to**: AckermannDriveStamped commands
- **Parameters**:
  - `scan_topic`: LiDAR scan topic
  - `drive_topic`: Drive command topic
  - `velocity`: Target velocity
  - `max_steering_angle`: Maximum steering angle
- **Algorithm**: TODO - Find largest gap and navigate through it

#### `pure_pursuit_node.py`
Pure Pursuit Path Tracking Node
- **Subscribes to**: Odometry and Path messages
- **Publishes to**: AckermannDriveStamped commands
- **Parameters**:
  - `odom_topic`: Odometry topic
  - `path_topic`: Path topic
  - `drive_topic`: Drive command topic
  - `lookahead_distance`: Lookahead distance for pure pursuit
  - `velocity`: Target velocity
  - `max_steering_angle`: Maximum steering angle
- **Algorithm**: TODO - Implement pure pursuit control

#### `stanley_node.py`
Stanley Control Path Tracking Node
- **Subscribes to**: Odometry and Path messages
- **Publishes to**: AckermannDriveStamped commands
- **Parameters**:
  - `odom_topic`: Odometry topic
  - `path_topic`: Path topic
  - `drive_topic`: Drive command topic
  - `k_e`: Cross-track error gain
  - `k_v`: Velocity gain
  - `velocity`: Target velocity
  - `max_steering_angle`: Maximum steering angle
- **Algorithm**: TODO - Implement Stanley control method

#### `waypoint_recorder_node.py`
Waypoint Recording Utility Node
- **Subscribes to**: Odometry messages
- **Publishes to**: Path messages
- **Parameters**:
  - `odom_topic`: Odometry topic
  - `path_topic`: Recorded path topic
  - `record_distance`: Distance between recorded waypoints
  - `output_dir`: Directory for saving waypoint files
- **Features**:
  - Records waypoints at regular distance intervals
  - Publishes current path as ROS2 Path message
  - Saves waypoints to JSON file on shutdown
  - Supports clearing and saving waypoints

### Documentation Files

#### `README.md`
Comprehensive package documentation including:
- Package information and description
- Directory structure
- Dependencies
- Console scripts
- Building and running instructions
- Node parameters
- Implementation notes
- Future enhancements

#### `PACKAGE_STRUCTURE.md`
This file - detailed structure and file descriptions

## ROS2 Console Scripts

The following commands are available after building:

```bash
ros2 run yax_autonomy wall_follow_node
ros2 run yax_autonomy gap_follow_node
ros2 run yax_autonomy pure_pursuit_node
ros2 run yax_autonomy stanley_node
ros2 run yax_autonomy waypoint_recorder_node
```

## Dependencies

### Build & Runtime
- rclpy
- sensor_msgs
- nav_msgs
- ackermann_msgs
- visualization_msgs
- geometry_msgs
- std_msgs

### Testing
- ament_copyright
- ament_flake8
- ament_pep257
- python3-pytest

## Building

```bash
cd ~/ros2_ws
colcon build --packages-select yax_autonomy
source install/setup.bash
```

## Implementation Status

- ✅ Package structure created
- ✅ All node stubs implemented
- ✅ Parameter declarations added
- ✅ Subscriber/publisher setup complete
- ⏳ Algorithm implementations (TODO)
- ⏳ Launch files (TODO)
- ⏳ Configuration files (TODO)
- ⏳ Unit tests (TODO)

## Next Steps

1. Implement algorithm logic in each node
2. Create launch files in `launch/` directory
3. Create configuration files in `config/` directory
4. Add unit tests
5. Add visualization markers for debugging
6. Add performance metrics and logging
