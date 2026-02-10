from setuptools import setup, find_packages

package_name = "yax_data_collection"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", []),
        ("share/" + package_name + "/config", []),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="YAX Team",
    maintainer_email="yax@yonsei.ac.kr",
    description="YAX F1TENTH data collection utilities for recording and extracting training datasets",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "record_bag = yax_data_collection.scripts.record_bag:main",
            "extract_dataset = yax_data_collection.scripts.extract_dataset:main",
            "visualize_data = yax_data_collection.scripts.visualize_data:main",
        ],
    },
)
