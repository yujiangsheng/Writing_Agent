"""Example 09 — inspect and extend Russell's skill manifest.

Demonstrates:

  1. Listing every skill Russell knows about.
  2. Rendering the exact prompt block the agent sees.
  3. Discovering which tool belongs to which skill.
  4. Adding a brand-new skill at runtime (monkey-patching ``SKILLS``) so the
     Critic, the prompt manifest, and the lesson tags all pick it up.

Run::

    python examples/09_skills.py
"""
from __future__ import annotations

from russell import skills as sk
from russell.skills import Skill, render_skill_manifest


def main() -> None:
    # --- 1. enumerate ---------------------------------------------------
    print("Russell currently knows", len(sk.SKILLS), "skills:\n")
    for s in sk.SKILLS:
        tools = ", ".join(s.tools) or "(no tools)"
        print(f"  • {s.name:<28} [{s.id}]  tools: {tools}")

    # --- 2. inspect the prompt block ------------------------------------
    print("\n--- system-prompt manifest (first 600 chars) ---")
    manifest = render_skill_manifest()
    print(manifest[:600] + ("…" if len(manifest) > 600 else ""))

    # --- 3. reverse lookup: which skill owns a given tool? --------------
    target_tool = "read_pdf_visual"
    owners = [s.id for s in sk.SKILLS if target_tool in s.tools]
    print(f"\nTool `{target_tool}` belongs to skill(s): {owners}")

    # --- 4. add a new skill at runtime ---------------------------------
    # `SKILLS` is a frozen tuple, so we replace the module attribute
    # rather than mutating in place. Any newly-constructed Russell
    # instance after this point will see the extended manifest.
    new_skill = Skill(
        id="data_viz",
        name="Inline data visualisation",
        description=("Translate raw numbers into compact ASCII tables or "
                     "Mermaid diagrams when text alone would underwhelm."),
        tools=("python_exec",),
        success_criteria=(
            "Tables align numerically and have a clear header row.",
            "Diagrams stay under 12 nodes — anything bigger belongs in a figure.",
        ),
        failure_modes=(
            "Pasting raw JSON dumps and calling them 'data'.",
            "Drawing a chart a screen-reader can't parse.",
        ),
    )
    sk.SKILLS = sk.SKILLS + (new_skill,)
    sk.SKILL_IDS = sk.SKILL_IDS + (new_skill.id,)
    print(f"\nAdded skill `{new_skill.id}` — manifest now has "
          f"{len(sk.SKILLS)} skills.")

    # Confirm the new skill flows into the prompt block:
    assert new_skill.name in render_skill_manifest()
    print("✓ render_skill_manifest() now includes it.")


if __name__ == "__main__":
    main()
