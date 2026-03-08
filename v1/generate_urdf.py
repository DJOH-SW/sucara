from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET
import yaml

ROOT = Path(__file__).resolve().parent
SPEC_PATH = ROOT / "config" / "robot_spec.yaml"
URDF_DIR = ROOT / "urdf"


def load_spec(spec_path: Path = SPEC_PATH) -> dict:
    with spec_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fmt(values) -> str:
    return " ".join(f"{float(v):.12g}" for v in values)


def indent(elem: ET.Element, level: int = 0) -> None:
    i = "\n" + level * "  "
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = i + "  "
        for child in elem:
            indent(child, level + 1)
        if not elem[-1].tail or not elem[-1].tail.strip():
            elem[-1].tail = i
    if level and (not elem.tail or not elem.tail.strip()):
        elem.tail = i


def add_inertial(parent: ET.Element, mass: float, com: list[float], inertia: list[float]) -> None:
    inertial = ET.SubElement(parent, "inertial")
    ET.SubElement(inertial, "origin", xyz=fmt(com), rpy="0 0 0")
    ET.SubElement(inertial, "mass", value=f"{float(mass):.12g}")
    ixx, iyy, izz, ixy, ixz, iyz = [float(v) for v in inertia]
    ET.SubElement(
        inertial,
        "inertia",
        ixx=f"{ixx:.12g}",
        iyy=f"{iyy:.12g}",
        izz=f"{izz:.12g}",
        ixy=f"{ixy:.12g}",
        ixz=f"{ixz:.12g}",
        iyz=f"{iyz:.12g}",
    )


def add_box_visual_or_collision(
    parent: ET.Element,
    tag_name: str,
    size_xyz: list[float],
    origin_xyz: list[float],
    color: list[float] | None = None,
) -> None:
    tag = ET.SubElement(parent, tag_name)
    ET.SubElement(tag, "origin", xyz=fmt(origin_xyz), rpy="0 0 0")
    geometry = ET.SubElement(tag, "geometry")
    ET.SubElement(geometry, "box", size=fmt(size_xyz))

    if tag_name == "visual" and color is not None:
        material = ET.SubElement(tag, "material", name=f"mat_{parent.attrib['name']}")
        ET.SubElement(material, "color", rgba=fmt(color))


def link_box_size(link_cfg: dict, is_base: bool) -> list[float]:
    if is_base:
        return [float(v) for v in link_cfg["size"]]
    return [
        float(link_cfg["length"]),
        float(link_cfg["width"]),
        float(link_cfg["thickness"]),
    ]


def link_visual_origin(link_cfg: dict, is_base: bool) -> list[float]:
    if is_base:
        return [0.0, 0.0, 0.0]
    return [float(link_cfg["length"]) / 2.0, 0.0, 0.0]


def add_link(robot_elem: ET.Element, link_name: str, link_cfg: dict, is_base: bool = False) -> None:
    link_elem = ET.SubElement(robot_elem, "link", name=link_name)
    add_inertial(
        link_elem,
        mass=float(link_cfg["mass"]),
        com=[float(v) for v in link_cfg["com"]],
        inertia=[float(v) for v in link_cfg["inertia"]],
    )

    size = link_box_size(link_cfg, is_base=is_base)
    origin_xyz = link_visual_origin(link_cfg, is_base=is_base)
    color = link_cfg.get("color")

    add_box_visual_or_collision(link_elem, "visual", size, origin_xyz, color)
    add_box_visual_or_collision(link_elem, "collision", size, origin_xyz)



def add_dummy_tcp_link(robot_elem: ET.Element, tcp_name: str) -> None:
    link_elem = ET.SubElement(robot_elem, "link", name=tcp_name)
    add_inertial(
        link_elem,
        mass=1e-6,
        com=[0.0, 0.0, 0.0],
        inertia=[1e-9, 1e-9, 1e-9, 0.0, 0.0, 0.0],
    )



def add_joint(robot_elem: ET.Element, joint_name: str, joint_cfg: dict) -> None:
    joint_type = joint_cfg["type"]
    joint_elem = ET.SubElement(robot_elem, "joint", name=joint_name, type=joint_type)
    ET.SubElement(joint_elem, "parent", link=joint_cfg["parent"])
    ET.SubElement(joint_elem, "child", link=joint_cfg["child"])
    ET.SubElement(
        joint_elem,
        "origin",
        xyz=fmt(joint_cfg["origin_xyz"]),
        rpy=fmt(joint_cfg.get("origin_rpy", [0.0, 0.0, 0.0])),
    )

    if joint_type != "fixed":
        ET.SubElement(joint_elem, "axis", xyz=fmt(joint_cfg["axis"]))
        limit = joint_cfg["limit"]
        ET.SubElement(
            joint_elem,
            "limit",
            lower=f"{float(limit['lower']):.12g}",
            upper=f"{float(limit['upper']):.12g}",
            effort=f"{float(limit['effort']):.12g}",
            velocity=f"{float(limit['velocity']):.12g}",
        )


def build_urdf_tree(spec: dict) -> ET.ElementTree:
    robot_name = spec["robot"]["name"]
    robot_elem = ET.Element("robot", name=robot_name)

    add_link(robot_elem, "base", spec["links"]["base"], is_base=True)

    for link_name in spec["chain"]["link_order"]:
        add_link(robot_elem, link_name, spec["links"][link_name], is_base=False)

    for joint_name in spec["chain"]["joint_order"]:
        add_joint(robot_elem, joint_name, spec["joints"][joint_name])

    tcp_name = spec["tcp"]["name"]
    add_dummy_tcp_link(robot_elem, tcp_name)
    add_joint(
        robot_elem,
        f"{tcp_name}_fixed",
        {
            "type": "fixed",
            "parent": spec["tcp"]["parent"],
            "child": tcp_name,
            "origin_xyz": spec["tcp"]["origin_xyz"],
            "origin_rpy": spec["tcp"]["origin_rpy"],
        },
    )

    indent(robot_elem)
    return ET.ElementTree(robot_elem)



def generate_urdf_file(spec_path: Path = SPEC_PATH) -> Path:
    spec = load_spec(spec_path)
    URDF_DIR.mkdir(parents=True, exist_ok=True)
    output_path = URDF_DIR / f"{spec['robot']['name']}.urdf"
    tree = build_urdf_tree(spec)
    tree.write(output_path, encoding="utf-8", xml_declaration=True)
    return output_path


if __name__ == "__main__":
    urdf_path = generate_urdf_file()
    print(f"URDF saved to: {urdf_path}")
