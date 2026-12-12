import re
from pathlib import Path


INDEX_FILE = Path(__file__).parents[1] / "index.html"


def css_rule(stylesheet: str, selector: str) -> dict[str, str]:
    for match in re.finditer(r"([^{}]+)\{([^{}]*)\}", stylesheet):
        selectors = [item.strip() for item in match.group(1).split(",")]
        if selector in selectors:
            return {
                name.strip(): value.strip()
                for declaration in match.group(2).split(";")
                if ":" in declaration
                for name, value in [declaration.split(":", 1)]
            }
    raise AssertionError(f"CSS rule not found for {selector}")


def test_expanded_branches_reserve_space_for_their_subtrees():
    html = INDEX_FILE.read_text(encoding="utf-8")
    stylesheet = re.search(r"<style>(.*?)</style>", html, re.DOTALL)
    assert stylesheet is not None
    css = stylesheet.group(1)

    branch = css_rule(css, ".node-branch")
    card = css_rule(css, ".node-card")
    descendant_branch = css_rule(css, ".descendants .node-branch")
    descendant_card = css_rule(css, ".descendants .node-card")

    assert branch["width"] == "max-content"
    assert branch["flex"] == "0 0 auto"
    assert card["width"] == "244px"
    assert descendant_branch["width"] == "max-content"
    assert descendant_branch["flex-basis"] == "auto"
    assert descendant_card["width"] == "218px"


def test_growth_card_and_chat_rail_have_responsive_layout():
    html = INDEX_FILE.read_text(encoding="utf-8")
    stylesheet = re.search(r"<style>(.*?)</style>", html, re.DOTALL)
    assert stylesheet is not None
    css = stylesheet.group(1)

    content = css_rule(css, ".content")
    desktop_chat = css_rule(css, ".tree-coach")

    assert content["display"] == "grid"
    assert "minmax(310px, 360px)" in content["grid-template-columns"]
    assert desktop_chat["position"] == "fixed"
    assert desktop_chat["top"] == "20px"
    assert desktop_chat["bottom"] == "20px"
    assert 'id="growth-progress" role="progressbar"' in html
    assert "Congratulations, you planted the seed" in html
    assert "@media (max-width: 1050px)" in css
    assert ".tree-coach { position: fixed;" in css
    assert ".tree-coach.is-collapsed { height: 58px;" in css
    assert ".tree-coach.is-collapsed .tree-chat-messages" in css
