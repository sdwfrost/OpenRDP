from setuptools import setup
from setuptools_rust import Binding, RustExtension

setup(
    rust_extensions=[
        RustExtension(
            "openrdp._rust",
            path="Cargo.toml",
            binding=Binding.PyO3,
            optional=True,
        )
    ],
    zip_safe=False,
)
