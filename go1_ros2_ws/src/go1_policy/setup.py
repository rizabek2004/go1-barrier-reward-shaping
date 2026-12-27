import os
from glob import glob

from setuptools import setup

PKG = "go1_policy"


def tree(src, dst_root):
    """data_files entries for every file below src, keeping the layout under share/go1_policy/<dst_root>."""
    out = {}
    for path in glob(os.path.join(src, "**", "*"), recursive=True):
        if os.path.isfile(path):
            rel = os.path.relpath(os.path.dirname(path), src)
            out.setdefault(os.path.normpath(os.path.join("share", PKG, dst_root, rel)), []).append(path)
    return list(out.items())


setup(
    name=PKG,
    version="0.1.0",
    packages=[PKG],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{PKG}"]),
        (f"share/{PKG}", ["package.xml"]),
        (f"share/{PKG}/config", glob("config/*.yaml")),
        (f"share/{PKG}/launch", glob("launch/*.launch.py")),
        (f"lib/{PKG}", ["scripts/sim_bridge"]),
        *tree("policies", "policies"),
        *tree("sim", "sim"),
    ],
    install_requires=["setuptools"],
    zip_safe=False,
    maintainer="rml",
    maintainer_email="125566843+rizabek2004@users.noreply.github.com",
    description="Go1 policy runner for go1_bridge, with a MuJoCo stand-in",
    license="BSD-3-Clause",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "policy_node = go1_policy.policy_node:main",
            "monitor = go1_policy.monitor:main",
            "keyboard_remote = go1_policy.keyboard_remote:main",
            "sim_scenario = go1_policy.sim_scenario:main",
        ],
    },
)
