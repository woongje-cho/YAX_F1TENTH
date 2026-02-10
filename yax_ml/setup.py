from setuptools import setup, find_packages

package_name = "yax_ml"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", []),
        ("share/" + package_name + "/config", []),
        ("share/" + package_name + "/checkpoints", []),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="YAX Team",
    maintainer_email="yax@yonsei.ac.kr",
    description="YAX F1TENTH machine learning models for end-to-end autonomous driving",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "inference_node = yax_ml.nodes.inference_node:main",
            "train = yax_ml.scripts.train:main",
            "export_onnx = yax_ml.scripts.export_onnx:main",
            "convert_tensorrt = yax_ml.scripts.convert_tensorrt:main",
        ],
    },
)
