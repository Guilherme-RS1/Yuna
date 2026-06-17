"""Utility script to concatenate all Python source files in the 'yuna' package
into a single text file named 'projeto_completo.txt'.

Each file's content is preceded by a header line indicating its relative path
within the repository, e.g.:
    --- yuna/module/submodule.py ---

The script respects UTF-8 encoding and adds a blank line between files for
readability.
"""

import os

def main() -> None:
    root_dir = "yuna"
    output_path = "projeto_completo.txt"

    with open(output_path, "w", encoding="utf-8") as out_file:
        for dirpath, _, filenames in os.walk(root_dir):
            for filename in filenames:
                if filename.endswith(".py"):
                    full_path = os.path.join(dirpath, filename)
                    # Write header
                    out_file.write(f"--- {full_path} ---\n")
                    # Write file content
                    with open(full_path, "r", encoding="utf-8") as src:
                        out_file.write(src.read())
                    out_file.write("\n\n")


if __name__ == "__main__":
    main()
