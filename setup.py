"""Setup configuration for noise-blob-synth package."""

from setuptools import setup, find_packages
import os


def read_requirements():
    """Read requirements from requirements.txt."""
    with open("requirements.txt", "r") as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


def read_readme():
    """Read README content."""
    if os.path.exists("README.md"):
        with open("README.md", "r", encoding="utf-8") as f:
            return f.read()
    return ""


setup(
    name="noise-blob-synth",
    version="0.1.0",
    author="Agent Swarm",
    author_email="agent@swarm.ai",
    description="GPU-accelerated procedural noise and morphing blob synthesis for video generation",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/brainnotincluded/noise-blob-synth",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Multimedia :: Video",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Recognition",
    ],
    python_requires=">=3.9",
    install_requires=read_requirements(),
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.5.0",
        ],
        "server": [
            "gunicorn>=21.0.0",
            "fastapi>=0.100.0",
            "uvicorn>=0.23.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "noise-blob-synth=noises.cli:main",
        ],
    },
)
