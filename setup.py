from setuptools import setup, find_packages

setup(
    name="beta_elliptic_3d",
    version="1.0.0",
    description="3D Spatiotemporal Hand Trajectory Modeling via Beta-Elliptic Decomposition",
    author="Najiba & Ansar Hani",
    author_email="najiba@isims.usf.tn",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24.0",
        "scipy>=1.11.0",
        "pandas>=2.0.0",
        "matplotlib>=3.7.0",
        "scikit-learn>=1.3.0",
        "torch>=2.0.0",
        "tqdm>=4.65.0",
        "pyyaml>=6.0",
        "h5py>=3.9.0",
    ],
    extras_require={
        "dev": ["pytest", "pytest-cov", "black", "mypy"],
    },
)
