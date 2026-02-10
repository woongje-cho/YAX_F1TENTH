# YAX Autonomy Package - File Index

## Quick Navigation

### 📖 Documentation Files
- **[README.md](README.md)** - Complete package documentation with all details
- **[QUICKSTART.md](QUICKSTART.md)** - Quick start guide with examples and commands
- **[PACKAGE_STRUCTURE.md](PACKAGE_STRUCTURE.md)** - Detailed file structure and descriptions
- **[INDEX.md](INDEX.md)** - This file

### ⚙️ Configuration Files
- **[package.xml](package.xml)** - ROS2 package manifest (format 3)
- **[setup.py](setup.py)** - Python setuptools configuration
- **[setup.cfg](setup.cfg)** - Setup configuration

### 📦 Python Package
- **[yax_autonomy/__init__.py](yax_autonomy/__init__.py)** - Main package initialization

### 🤖 ROS2 Nodes
All nodes are located in `yax_autonomy/nodes/`:

1. **[wall_follow_node.py](yax_autonomy/nodes/wall_follow_node.py)**
   - Wall following algorithm
   - Subscribes to: LaserScan
   - Publishes to: AckermannDriveStamped
   - Status: Stub implementation (TODO: Add algorithm)

2. **[gap_follow_node.py](yax_autonomy/nodes/gap_follow_node.py)**
   - Gap following algorithm
   - Subscribes to: LaserScan
   - Publishes to: AckermannDriveStamped
   - Status: Stub implementation (TODO: Add algorithm)

3. **[pure_pursuit_node.py](yax_autonomy/nodes/pure_pursuit_node.py)**
   - Pure pursuit path tracking
   - Subscribes to: Odometry, Path
   - Publishes to: AckermannDriveStamped
   - Status: Stub implementation (TODO: Add algorithm)

4. **[stanley_node.py](yax_autonomy/nodes/stanley_node.py)**
   - Stanley control path tracking
   - Subscribes to: Odometry, Path
   - Publishes to: AckermannDriveStamped
   - Status: Stub implementation (TODO: Add algorithm)

5. **[waypoint_recorder_node.py](yax_autonomy/nodes/waypoint_recorder_node.py)**
   - Waypoint recording utility
   - Subscribes to: Odometry
   - Publishes to: Path
   - Status: Fully implemented (saves waypoints to JSON)

### 📁 Directories
- **[launch/](launch/)** - ROS2 launch files (create your launch files here)
- **[config/](config/)** - Configuration files (create YAML/JSON configs here)
- **[resource/](resource/)** - Package resource files
- **[yax_autonomy/algorithms/](yax_autonomy/algorithms/)** - Algorithm implementations (for future use)

## File Statistics

| Category | Count |
|----------|-------|
| Python files | 8 |
| Configuration files | 3 |
| Documentation files | 4 |
| Directory placeholders | 2 |
| **Total** | **17** |

## Package Information

- **Name**: yax_autonomy
- **Version**: 0.1.0
- **License**: MIT
- **Build Type**: ament_python
- **Maintainer**: YAX Team <yax@yonsei.ac.kr>

## Quick Commands

### Build
```bash
colcon build --packages-select yax_autonomy
source install/setup.bash
```

### Run Nodes
```bash
ros2 run yax_autonomy wall_follow_node
ros2 run yax_autonomy gap_follow_node
ros2 run yax_autonomy pure_pursuit_node
ros2 run yax_autonomy stanley_node
ros2 run yax_autonomy waypoint_recorder_node
```

### Check Package
```bash
ros2 pkg list | grep yax_autonomy
ros2 pkg executables yax_autonomy
```

## Implementation Status

| Component | Status |
|-----------|--------|
| Package structure | ✅ Complete |
| Node stubs | ✅ Complete |
| Parameter setup | ✅ Complete |
| Pub/Sub setup | ✅ Complete |
| Algorithm logic | ⏳ TODO |
| Launch files | ⏳ TODO |
| Config files | ⏳ TODO |
| Unit tests | ⏳ TODO |

## Dependencies

### Runtime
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

## Next Steps

1. **Read Documentation**: Start with [README.md](README.md)
2. **Quick Start**: Follow [QUICKSTART.md](QUICKSTART.md)
3. **Build Package**: `colcon build --packages-select yax_autonomy`
4. **Implement Algorithms**: Add control logic to each node
5. **Create Launch Files**: Add files to `launch/` directory
6. **Add Configuration**: Create YAML files in `config/` directory
7. **Test Nodes**: Run and test with your F1TENTH vehicle

## Support

For questions or issues, contact: YAX Team <yax@yonsei.ac.kr>

---

**Last Updated**: February 10, 2026
**Package Version**: 0.1.0
