from setuptools import setup, find_packages
import os
from glob import glob

package_name = "yax_control"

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
            glob(os.path.join("config", "*.yml")),
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="YAX Team",
    maintainer_email="yax@yonsei.ac.kr",
    description="YAX F1TENTH vehicle control nodes (teleop, safety, command mux)",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "teleop_node = yax_control.nodes.teleop_node:main",
            "safety_node = yax_control.nodes.safety_node:main",
            "mux_node = yax_control.nodes.mux_node:main",
        ],
    },
)
