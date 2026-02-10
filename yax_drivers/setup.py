from setuptools import setup, find_packages
from glob import glob
import os

package_name = "yax_drivers"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (
            os.path.join("share", package_name, "launch"),
            glob(os.path.join("launch", "*.py"))
            + glob(os.path.join("launch", "*.launch.xml")),
        ),
        (
            os.path.join("share", package_name, "config"),
            glob(os.path.join("config", "*.yaml"))
            + glob(os.path.join("config", "*.yml")),
        ),
        (
            os.path.join("share", package_name, "udev"),
            glob(os.path.join("udev", "*.rules")),
        ),
        (
            os.path.join("share", package_name, "scripts"),
            glob(os.path.join("scripts", "*")),
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="YAX Team",
    maintainer_email="yax@yonsei.ac.kr",
    description="YAX F1TENTH sensor driver wrappers for LiDAR, Camera, and VESC",
    license="MIT",
    tests_require=["pytest"],
    entry_points={},
)
