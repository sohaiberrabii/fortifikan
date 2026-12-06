from setuptools import setup, find_packages

setup(
    name="tpu",
    version="0.1.0",
    author="Sohaib Errabii",
    author_email="sohaib.errabii@inria.fr",
    description="KAN-SAs PEs and array in Amaranth",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "amaranth[builtin-yosys] @ git+https://github.com/amaranth-lang/amaranth.git@638edff214f7a95a050ca7e4ca1287cfe64d682c",
        "numpy",
    ],
    extras_require={
        "test": ["pytest"],
    },
)
