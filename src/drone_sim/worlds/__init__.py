"""Textured 3D worlds (a house, an apartment, yards) for testing computer vision.

``drone-sim world fetch <name>`` downloads a freely licensed scene and converts it once
into MuJoCo meshes, textures and collision boxes under ``data/worlds/<name>/mjcf``.
Missions and the flight app then build their scene from that cache. See docs/worlds.md.
"""
