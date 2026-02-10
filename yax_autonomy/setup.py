from setuptools import setup, find_packages
import os
from glob import glob

package_name = "yax_autonomy"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (
            os.path.join("share", package_name, "launch"),
            glob(os.path.join("launch", "*.py")),
        ),
        (
            os.path.join("share", package_name, "launch"),
            glob(os.path.join("launch", "*.xml")),
        ),
        (
            os.path.join("share", package_name, "config"),
            glob(os.path.join("config", "*.yaml")),
        ),
        (
            os.path.join("share", package_name, "config"),
            glob(os.path.join("config", "*.json")),
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="YAX Team",
    maintainer_email="yax@yonsei.ac.kr",
    description="YAX F1TENTH autonomous driving algorithms (Wall Follow, Gap Follow, Pure Pursuit, Stanley)",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "wall_follow_node = yax_autonomy.nodes.wall_follow_node:main",
            "gap_follow_node = yax_autonomy.nodes.gap_follow_node:main",
            "pure_pursuit_node = yax_autonomy.nodes.pure_pursuit_node:main",
            "stanley_node = yax_autonomy.nodes.stanley_node:main",
            "waypoint_recorder_node = yax_autonomy.nodes.waypoint_recorder_node:main",
        ],
    },
)
