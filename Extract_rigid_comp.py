"""Extract the rigid part of an ANTs affine transform.

Called by pineapple_process.py. Works in the folder that contains this script.
Reads  RigidAffine.txt (text file written by ConvertTransformFile).
Writes Rigid_only.txt: rotation of the polar decomposition, same translation.
"""

import os

import numpy as np
from scipy.linalg import polar

FOLDER = os.path.dirname(os.path.abspath(__file__))


def read_values(lines, name):
    """Return the numbers of the line that starts with this name."""
    line = [line for line in lines if line.startswith(name)][0]
    return [float(value) for value in line.replace(name, "").strip().split()]


def main():
    with open(os.path.join(FOLDER, "RigidAffine.txt")) as file:
        lines = file.readlines()
    parameters = read_values(lines, "Parameters:")
    fixed = read_values(lines, "FixedParameters:")

    # Polar decomposition: matrix = rotation x (scale and shear)
    rotation, _ = polar(np.array(parameters[:9]).reshape(3, 3))
    rigid = list(rotation.flatten()) + list(np.array(parameters[9:12]))

    with open(os.path.join(FOLDER, "Rigid_only.txt"), "w") as file:
        file.write("#Insight Transform File V1.0\n")
        file.write("#Transform 0\n")
        file.write("Transform: AffineTransform_double_3_3\n")
        file.write("Parameters: " + " ".join(str(value) for value in rigid) + "\n")
        file.write("FixedParameters: " + " ".join(str(value) for value in fixed) + "\n")


if __name__ == "__main__":
    main()
