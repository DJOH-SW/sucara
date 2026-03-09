
from __future__ import annotations

from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def make_pdf(out_path: Path) -> None:
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="Title2",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=22,
        leading=28,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#17324D"),
        spaceAfter=8,
    ))
    styles.add(ParagraphStyle(
        name="Sub2",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=10.5,
        leading=14,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#5A6B7B"),
        spaceAfter=18,
    ))
    styles.add(ParagraphStyle(
        name="H2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#17324D"),
        spaceBefore=8,
        spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name="Body2",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=10.2,
        leading=14.5,
        textColor=colors.HexColor("#22313F"),
        spaceAfter=7,
    ))
    styles.add(ParagraphStyle(
        name="CellHead",
        parent=styles["BodyText"],
        fontName="Helvetica-Bold",
        fontSize=9.5,
        leading=12,
        textColor=colors.HexColor("#22313F"),
    ))
    styles.add(ParagraphStyle(
        name="CellBody",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=12,
        textColor=colors.HexColor("#22313F"),
    ))
    styles.add(ParagraphStyle(
        name="MonoBox",
        parent=styles["Code"],
        fontName="Courier",
        fontSize=9.2,
        leading=12,
        textColor=colors.HexColor("#22313F"),
        backColor=colors.HexColor("#F4F7FA"),
        borderPadding=8,
        borderColor=colors.HexColor("#D6E0EA"),
        borderWidth=0.6,
        borderRadius=3,
        spaceAfter=8,
    ))
    styles.add(ParagraphStyle(
        name="SmallRef",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=8.8,
        leading=12,
        textColor=colors.HexColor("#465A69"),
        spaceAfter=4,
    ))

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=18*mm,
        rightMargin=18*mm,
        topMargin=18*mm,
        bottomMargin=16*mm,
    )

    story = []

    story.append(Paragraph("Servo-aware posture selection for open-loop straightness", styles["Title2"]))
    story.append(Paragraph(
        "4R planar SCARA - fixed world-frame X motion - fixed TCP yaw - unequal joint servo dynamics",
        styles["Sub2"],
    ))

    info_rows = [
        ("Problem", "Kinematics says the TCP moves on a straight line, but the real robot draws a shallow arc because each joint tracks the command differently."),
        ("What is optimized", "The start posture family, not the Cartesian path and not the servo loop."),
        ("Main idea", "Keep the world-frame task fixed and search posture families that reduce cross-track leakage while preserving X-direction capability."),
    ]
    info_table = Table(
        [[Paragraph(k, styles["CellHead"]), Paragraph(v, styles["CellBody"])] for k, v in info_rows],
        colWidths=[34*mm, 130*mm],
    )
    info_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), colors.HexColor("#F7FAFC")),
        ("BOX", (0,0), (-1,-1), 0.6, colors.HexColor("#D6E0EA")),
        ("INNERGRID", (0,0), (-1,-1), 0.3, colors.HexColor("#E5EDF4")),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ("LEFTPADDING", (0,0), (-1,-1), 7),
        ("RIGHTPADDING", (0,0), (-1,-1), 7),
        ("TOPPADDING", (0,0), (-1,-1), 7),
        ("BOTTOMPADDING", (0,0), (-1,-1), 7),
    ]))
    story.append(info_table)
    story.append(Spacer(1, 8))

    story.append(Paragraph("1. Fixed task definition", styles["H2"]))
    story.append(Paragraph(
        "The task is defined in world coordinates, not in joint coordinates. The TCP must move only along world X, while Y and yaw remain fixed. "
        "That turns the problem into a posture-selection problem under a fixed Cartesian task.",
        styles["Body2"],
    ))
    story.append(Paragraph("r_d(t) = [x_d(t), y_0, psi_0]^T", styles["MonoBox"]))

    story.append(Paragraph("2. Why the real robot can still draw an arc", styles["H2"]))
    story.append(Paragraph(
        "If the commanded joint motion is qdot_c and the real closed-loop servo response of each joint is different, the actual joint motion is approximately qdot_a = G qdot_c, "
        "with G = diag(G1, G2, G3, G4). If all joints had the same response, only the timing would change. "
        "The arc appears because the joint mismatch is non-uniform, so the unwanted Y and yaw components no longer cancel perfectly.",
        styles["Body2"],
    ))
    story.append(Paragraph("rdot_a ≈ J_t(q) G qdot_c,    rdot_d = [vx, 0, 0]^T", styles["MonoBox"]))

    story.append(Paragraph("3. Constrained directional capability", styles["H2"]))
    story.append(Paragraph(
        "A plain manipulability volume is too general for this problem. Here we care about a very specific question: "
        "under the constraints ydot = 0 and psidot = 0, how much X motion can the robot generate without overusing weak joints?",
        styles["Body2"],
    ))
    story.append(Paragraph("Mx(q) = max  jx(q) qdot    s.t.    Jc(q) qdot = 0,    qdot^T W qdot <= 1", styles["MonoBox"]))
    story.append(Paragraph(
        "W is a joint penalty matrix derived from the independent servo quality of each joint. A weak or slow joint receives a larger penalty. "
        "The code evaluates this quantity along the whole stroke, not only at the first sample.",
        styles["Body2"],
    ))

    story.append(Paragraph("4. Servo-aware leakage metrics", styles["H2"]))
    story.append(Paragraph(
        "The final objective is straightness, so the code does not rank candidates only by capability. "
        "It also simulates the actual open-loop joint response with a first-order lag plus delay for each joint, then computes the TCP path again.",
        styles["Body2"],
    ))
    story.append(Paragraph("e_y(t) = y_act(t) - y_des(t)    ,    e_psi(t) = wrap(psi_act(t) - psi_des(t))", styles["MonoBox"]))
    story.append(Paragraph(
        "The ranking therefore combines: cross-track RMS and peak, yaw RMS, weighted constrained X capability, a leakage proxy from local mismatch, and weak-joint burden.",
        styles["Body2"],
    ))

    fig1 = RESULTS / "baseline_candidate_overview.png"
    fig2 = RESULTS / "posture_search_summary.png"

    if fig1.exists():
        story.append(Spacer(1, 3))
        story.append(Image(str(fig1), width=166*mm, height=112*mm))
        story.append(Paragraph(
            "Figure 1. Baseline posture from analysis.q0. The blue curve is the ideal kinematic path, the red curve is the servo-simulated open-loop path. "
            "The path is still close to a line, but a measurable Y-bias arc appears because the joint responses differ.",
            styles["SmallRef"],
        ))

    story.append(Paragraph("5. Search strategy used in the code", styles["H2"]))
    story.append(Paragraph(
        "For this 4R planar robot, the redundancy is parameterized with a constant q4 family. "
        "Yaw is fixed, so choosing q4 fixes the orientation that must be produced by joints 1-3. At each X sample, the code solves the remaining 3R pose analytically. "
        "This keeps the world-frame task fixed while varying the posture family.",
        styles["Body2"],
    ))
    story.append(Paragraph("Given x(t), y0, psi0 and q4 = const, solve q1, q2, q3 analytically for every sample.", styles["MonoBox"]))
    story.append(Paragraph(
        "The search also allows a small shift of the start X position. This is useful when the process allows a small change in stroke length but not in TCP yaw or Y location. "
        "That freedom helps pick a more favorable configuration band over the entire motion.",
        styles["Body2"],
    ))

    if fig2.exists():
        story.append(Image(str(fig2), width=168*mm, height=120*mm))
        story.append(Paragraph(
            "Figure 2. Search summary. The upper-left plot shows the trade-off between mean constrained X capability and cross-track RMS. "
            "The lower-left plot overlays the top actual paths, while the baseline q0 is shown in red.",
            styles["SmallRef"],
        ))

    story.append(Paragraph("6. Practical interpretation", styles["H2"]))
    story.append(Paragraph(
        "A good posture in this setting is not simply the one with the largest manipulability ellipsoid. It is the posture that, under fixed Y and fixed yaw, "
        "produces the required X motion while using the weak joints less and leaking less mismatch into Y and yaw. That is why the code is posture-aware, "
        "direction-aware, and servo-aware at the same time.",
        styles["Body2"],
    ))

    story.append(Paragraph("References", styles["H2"]))
    refs = [
        "Lynch, K. M., and Park, F. C., Modern Robotics: Mechanics, Planning, and Control, manipulability and velocity/force ellipsoids.",
        "Haviland, J., and Corke, P., Manipulator Differential Kinematics: Part 1 and Part 2, for Jacobian-based differential kinematics and null-space reasoning.",
        "Cheah, C. C., et al., Adaptive Tracking Control for Robots with Unknown Kinematic and Dynamic Properties, for the control-side view that tracking performance is strongly affected by kinematic and dynamic mismatch.",
        "Stradovnik, S., and Hace, A., Task-Oriented Evaluation of the Feasible Kinematic Performance of a Robot Manipulator, for task-oriented capability rather than pure ellipsoid volume.",
    ]
    for r in refs:
        story.append(Paragraph(r, styles["SmallRef"]))

    def add_page_num(canvas, doc):
        canvas.setFont("Helvetica", 8.5)
        canvas.setFillColor(colors.HexColor("#66788A"))
        canvas.drawRightString(A4[0] - 18*mm, 10*mm, f"Page {doc.page}")
        canvas.drawString(18*mm, 10*mm, "Servo-aware posture selection note")

    doc.build(story, onFirstPage=add_page_num, onLaterPages=add_page_num)


if __name__ == "__main__":
    make_pdf(ROOT / "servo_aware_posture_note.pdf")
