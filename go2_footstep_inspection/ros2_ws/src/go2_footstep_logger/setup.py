from glob import glob
from setuptools import setup

pkg = "go2_footstep_logger"
setup(
    name=pkg,
    version="0.1.0",
    packages=[pkg],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + pkg]),
        ("share/" + pkg, ["package.xml"]),
        ("share/" + pkg + "/launch", glob("launch/*.py")),
        ("share/" + pkg + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={
        "console_scripts": [
            "trial_runner = go2_footstep_logger.trial_runner:main",
            "signal_check = go2_footstep_logger.signal_check:main",
            "online_detector = go2_footstep_logger.online_detector:main",
            "bag_to_npz = go2_footstep_logger.bag_to_npz:main",
        ],
    },
)
