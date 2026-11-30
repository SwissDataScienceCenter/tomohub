#!/bin/bash
# First deployment test: the REAL viewer (tomohub serve: UI + MCP) on a GPU node, driven only through its MCP endpoint, as the agent would drive it.
# A phantom Scan is reconstructed on the GPU, pyramid built, re-projected, Fourier-transformed, filmed; every worker is started by the viewer itself.
cd /myhome/tomohub || exit 1
python -m pip install --quiet vtk 2>&1 | tail -1
python spike/pod_serve_test.py
