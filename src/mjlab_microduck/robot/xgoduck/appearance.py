"""Official-style visual materials, keeping the original STL collision meshes.

Run this file to rebuild the visual OBJ assets and update existing robot XMLs.
Only asset generation needs trimesh and networkx; simulation does not.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
MATERIALS = {
    "shell": ("0.94 0.95 0.96 1", "0.35", "0.45"),
    "face": ("0.16 0.17 0.18 1", "0.18", "0.25"),
    "servo": ("0.035 0.04 0.048 1", "0.22", "0.35"),
    "metal": ("0.55 0.58 0.61 1", "0.65", "0.65"),
    "orange": ("1 0.20 0.012 1", "0.35", "0.45"),
    "yellow": ("1 0.80 0.015 1", "0.35", "0.45"),
    "lens": ("0.008 0.015 0.025 1", "0.85", "0.85"),
    "sole": ("0.025 0.028 0.032 1", "0.05", "0.1"),
}


def component_material(link: str, faces: int) -> str:
    """Identify CAD components by their stable descending triangle counts."""
    if link == "head_roll":
        return {5544: "yellow", 5490: "shell", 2960: "orange",
                1272: "orange", 674: "metal"}.get(faces, "servo")
    if link == "trunk_base":
        return "shell" if faces in (1470, 1466, 300) else (
            "metal" if faces in (914, 848) else "servo")
    if link.endswith("hip_pitch"):
        return "shell" if faces in (664, 668) else ("metal" if faces == 648 else "servo")
    if link.endswith("hip_yaw"):
        return "metal" if faces in (1186, 356) else "servo"
    if link.endswith("knee"):
        return "metal" if faces == 1056 else "servo"
    if link == "neck_pitch":
        return "metal" if faces == 252 else "servo"
    if link == "head_pitch":
        return "metal"
    return "servo"


def generate_assets(directory: Path = HERE) -> None:
    import numpy as np
    import trimesh

    visual_dir = directory / "assets" / "appearance"
    visual_dir.mkdir(parents=True, exist_ok=True)
    root = ET.Element("mujocoinclude")
    asset = ET.SubElement(root, "asset")
    for name, (rgba, specular, shininess) in MATERIALS.items():
        ET.SubElement(asset, "material", name=f"duck_{name}", rgba=rgba,
                      specular=specular, shininess=shininess)
    for source in sorted((directory / "assets").glob("*.stl")):
        link = source.stem
        original = trimesh.load_mesh(source)
        parts = sorted(original.split(only_watertight=False),
                       key=lambda part: len(part.faces), reverse=True)
        groups: dict[str, list] = {}
        for part in parts:
            if link.endswith("ankle"):
                # Cut long side triangles at exact planes for level sole bands.
                def above(mesh, x):
                    return trimesh.intersections.slice_mesh_plane(mesh, [1, 0, 0], [x, 0, 0])

                def below(mesh, x):
                    return trimesh.intersections.slice_mesh_plane(mesh, [-1, 0, 0], [x, 0, 0])

                for material, mesh in (
                    ("orange", below(part, 0.0175)),
                    ("yellow", below(above(part, 0.0175), 0.0225)),
                    ("sole", above(part, 0.0225)),
                ):
                    groups.setdefault(material, []).append(mesh)
                continue
            labels = np.full(len(part.faces), component_material(link, len(part.faces)), dtype=object)
            if link == "head_roll" and len(part.faces) == 5544:
                xy = part.triangles_center[:, :2] - [0.00037724792, 0.015116275]
                labels[np.linalg.norm(xy, axis=1) < 0.0065] = "lens"
            elif link == "head_roll" and len(part.faces) == 5490:
                # The flat faceplate is part of the same connected shell STL.
                z = part.triangles_center[:, 2]
                front = (np.abs(z + 0.0717) < 0.00001) | (np.abs(z + 0.0679) < 0.00001)
                labels[front & (np.abs(part.face_normals[:, 2]) > 0.99)] = "face"
            for material in np.unique(labels):
                indices = np.flatnonzero(labels == material)
                groups.setdefault(str(material), []).append(part.submesh([indices], append=True))
        for material, pieces in sorted(groups.items()):
            mesh = trimesh.util.concatenate(pieces)
            name = f"duck_{link}_{material}"
            # OBJ keeps CAD coordinates; MuJoCo's mesh transform restores them.
            (visual_dir / f"{name}.obj").write_text(trimesh.exchange.obj.export_obj(mesh, include_color=False))
            ET.SubElement(asset, "mesh", name=name, file=f"appearance/{name}.obj")
    ET.indent(root, space="  ")
    (directory / "appearance.xml").write_text(ET.tostring(root, encoding="unicode") + "\n")


def apply_appearance(xml: str, directory: Path = HERE) -> str:
    """Replace only original visual geoms; leave physics XML byte-for-byte intact."""
    assets = ET.parse(directory / "appearance.xml").getroot().find("asset")
    assert assets is not None
    names = [mesh.attrib["name"] for mesh in assets.findall("mesh")]
    seen: set[str] = set()

    def restore(match: re.Match) -> str:
        link = match.group("link")
        if link in seen:
            return ""
        seen.add(link)
        return f'{match.group("pad")}<geom type="mesh" class="visual" mesh="{link}"/>\n'

    # Rebuild existing appearance too, without reformatting the physics XML.
    xml = re.sub(r'(?m)^(?P<pad>[ \t]*)<geom\b[^\n]*mesh="duck_(?P<link>\w+?)_(?:shell|face|servo|metal|orange|yellow|lens|sole)"[^\n]*/>\n', restore, xml)
    xml = re.sub(r'(?m)^[ \t]*<geom name="duck_(?:camera_glass|tof_glass)"[^\n]*/>\n', '', xml)

    def replace(match: re.Match) -> str:
        geom = ET.fromstring(match.group(0).strip())
        link = geom.attrib["mesh"]
        candidates = [name for name in names if name.startswith(f"duck_{link}_")]
        if not candidates:
            raise ValueError(f"No appearance meshes for {link}")
        result = []
        for name in candidates:
            attrs = dict(geom.attrib)
            attrs.update(mesh=name, material=f"duck_{name.removeprefix(f'duck_{link}_')}")
            if "name" in attrs:
                attrs["name"] += "_" + name
            result.append(match.group("pad") + ET.tostring(ET.Element("geom", attrs), encoding="unicode"))
        if link == "head_roll":
            pad = match.group("pad")
            result.extend([
                f'{pad}<geom name="duck_camera_glass" type="cylinder" class="visual" size="0.0062 0.001" pos="0.00037724792 0.015116275 -0.078" material="duck_lens"/>',
                f'{pad}<geom name="duck_tof_glass" type="ellipsoid" class="visual" size="0.0045 0.0022 0.001" pos="-0.019622752 0.015116128 -0.072" material="duck_lens"/>',
            ])
        return "\n".join(result)

    xml = re.sub(r'(?m)^(?P<pad>[ \t]*)<geom\b[^\n]*class="visual"[^\n]*/>', replace, xml)
    if '<include file="appearance.xml"' not in xml:
        xml = re.sub(r'(<mujoco\b[^>]*>)', r'\1\n  <include file="appearance.xml"/>', xml, count=1)
    return xml


if __name__ == "__main__":
    generate_assets()
    for path in sorted(HERE.glob("robot*.xml")):
        text = path.read_text()
        path.write_text(apply_appearance(text))
        print(f"Appearance ready: {path.name}")
