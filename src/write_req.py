from importlib.metadata import version

names = ["streamlit", "numpy", "pandas", "matplotlib"]
with open("requirements.txt", "w") as f:
    f.write("--extra-index-url https://download.pytorch.org/whl/cpu\n")
    f.write("torch\n")
    for n in names:
        f.write(n + "==" + version(n) + "\n")