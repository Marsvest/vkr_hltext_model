from setuptools import setup, find_packages


def get_requirements() -> list[str]:
    with open(file="requirements.txt") as f:
        return [
            line.strip()
            for line in f.readlines()
            if line.strip() and not line.startswith(("#", "--"))
        ]


setup(
    name="hltext_model",
    version="0.1.1",
    packages=find_packages(),
    install_requires=get_requirements(),
    package_data={
        "": [
            "*.txt",
            "*.md",
            "*.json",
            "*.yaml",
            "*.yml",
            "*.geojson",
            "*.csv",
            "*.safetensors",
            "*.html",
        ],
    },
    author="Personal_info_deleted",
    description="Personal_info_deleted",
    url="Personal_info_deleted",
)
