"""Build the readable HTML guide from its single Markdown source."""

import argparse
from pathlib import Path
import re

from latex2mathml.converter import convert
import markdown2


def prepare_prose(text: str) -> str:
    text = re.sub(r"\*\*(?=\S)([^\n]+?\S)\*\*", r"<strong>\1</strong>", text)
    # Keep TeX commands separate across lines: "\qquad\nx" must not turn
    # into an unknown command "\qquadx" in markdown2's latex extra.
    return re.sub(r"\$\$(.*?)\$\$",
                  lambda match: "$$" + match.group(1).replace("\n", " ") + "$$",
                  text, flags=re.DOTALL)


def protect_math(source: str) -> tuple[str, dict[str, tuple[str, bool]]]:
    """Keep MathML out of Markdown's raw-HTML block parser."""
    formulas = {}

    def replace(match):
        block = match.group(1) is not None
        expression = match.group(1) if block else match.group(2)
        token = f"XGODUCKMATHTOKEN{len(formulas):06d}END"
        if token in source:
            raise ValueError("Math placeholder collides with guide text")
        formulas[token] = (
            convert(expression.replace("\n", " "),
                    display="block" if block else "inline"),
            block,
        )
        return token

    # Shell variables and literal examples inside code must remain untouched.
    parts = re.split(r"(```[\s\S]*?```|`[^`\n]*`)", source)
    pattern = re.compile(r"\$\$(.*?)\$\$|(?<![\\$])\$(?!\$)([^\n$]+?)\$(?!\$)",
                         re.DOTALL)
    protected = "".join(part if index % 2 else pattern.sub(replace, part)
                        for index, part in enumerate(parts))
    return protected, formulas


def restore_math(html: str, formulas: dict[str, tuple[str, bool]]) -> str:
    for token, (mathml, block) in formulas.items():
        if block:
            # Display formulas stand alone; inline formulas stay in paragraphs
            # or table cells created by Markdown.
            html = html.replace(f"<p>{token}</p>", mathml)
        html = html.replace(token, mathml)
    return html


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("guide", type=Path)
    args = parser.parse_args()
    # Normalize CommonMark tilde fences before markdown2 builds the headings.
    source = re.sub(r"^~~~(?=\w*[ \t]*$)", "```", args.guide.read_text(),
                    flags=re.MULTILINE)
    # Chinese prose can directly follow closing bold punctuation. Preserve
    # that emphasis without interpreting Python exponentiation inside fences.
    parts = re.split(r"(```[\s\S]*?```)", source)
    source = "".join(part if index % 2 else prepare_prose(part)
        for index, part in enumerate(parts))
    source, formulas = protect_math(source)
    markdown = markdown2.markdown(source, extras=[
        "tables", "fenced-code-blocks", "toc", "header-ids", "strike"])
    body = restore_math(str(markdown), formulas)
    toc = restore_math(markdown.toc_html, formulas)
    style = """
    :root{color-scheme:light;font-family:-apple-system,BlinkMacSystemFont,'PingFang SC',sans-serif;color:#17202b}
    *{box-sizing:border-box}body{margin:0;background:#f7f8fa;line-height:1.75}
    .layout{display:grid;grid-template-columns:300px minmax(0,1fr);gap:24px;max-width:1480px;margin:0 auto;padding:24px}
    main{min-width:0;padding:32px 40px 100px;background:white;border-radius:8px}
    .sidebar{position:sticky;top:24px;align-self:start;max-height:calc(100vh - 48px);overflow-y:auto;overscroll-behavior:contain}
    .sidebar details{margin:0;padding:16px 12px;background:white;border:1px solid #e0e5eb;border-radius:8px}
    .sidebar summary{padding:0 10px 12px;cursor:default;list-style:none;font-size:16px}
    .sidebar summary::-webkit-details-marker{display:none}
    .sidebar ul{list-style:none;margin:0;padding:0}
    .sidebar ul ul{padding-left:12px}
    .sidebar li{margin:2px 0;font-size:13px;line-height:1.5}
    .sidebar a{display:block;padding:7px 10px;border-radius:5px;color:#486176}
    .sidebar a:hover{background:#f2f5f8;text-decoration:none}
    .sidebar a[aria-current="location"]{background:#e9f2fa;color:#1768a3;font-weight:600}
    .sidebar a:focus-visible{outline:2px solid #1768a3;outline-offset:1px}
    h1{font-size:32px;line-height:1.4}h2{margin:48px 0 20px;padding-top:16px;border-top:1px solid #ddd}
    h3{margin-top:36px}a{color:#1768a3;text-decoration:none}a:hover{text-decoration:underline}
    p,li{font-size:15px}table{width:100%;border-collapse:collapse;margin:24px 0;table-layout:auto}
    th,td{text-align:left;vertical-align:top;padding:10px 12px;border:1px solid #dce1e6;font-size:14px}
    th{background:#eef3f7}td:first-child{min-width:150px}pre{padding:18px;background:#f2f5f8;overflow-x:auto;border-radius:6px;line-height:1.55}
    code{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:13px;overflow-wrap:anywhere}
    pre code{overflow-wrap:normal}img{max-width:100%;height:auto;display:block;margin:24px auto}
    math{font-family:"STIX Two Math","Cambria Math",math}
    math[display="block"]{margin:24px 0;padding:12px 8px;overflow-x:auto;overflow-y:hidden;font-size:1.12em}
    code{word-break:break-word}pre code{word-break:normal}h1,h2,h3,h4{scroll-margin-top:20px}
    summary{cursor:pointer;font-weight:600}.banner{padding:12px 18px;background:#fff3d6;border-left:4px solid #ba871a}
    @media(max-width:960px){.layout{display:block;padding:16px}.sidebar{position:static;max-height:none;margin-bottom:16px}
    .sidebar summary{cursor:pointer;padding-bottom:0}.sidebar details[open] summary{padding-bottom:12px}
    .sidebar details[open] nav{max-height:50vh;overflow-y:auto}main{padding:28px 24px 80px}}
    @media(max-width:700px){main{padding:24px 16px}h1{font-size:25px}table{display:block;overflow-x:auto}th,td{min-width:130px}}
    @media print{body{background:white}.layout{display:block;padding:0}.sidebar{display:none}main{padding:0}pre,table,img,math{break-inside:avoid}}
    """
    script = """
    const menu = document.querySelector('.sidebar details');
    const compact = matchMedia('(max-width: 960px)');
    const setMenu = () => { menu.open = !compact.matches; };
    setMenu();
    compact.addEventListener('change', setMenu);
    menu.querySelector('summary').addEventListener('click', event => {
      if (!compact.matches) event.preventDefault();
    });
    const links = [...document.querySelectorAll('.sidebar nav a')];
    const sections = links.map(link => ({
      link, heading: document.getElementById(decodeURIComponent(link.hash.slice(1)))
    })).filter(section => section.heading);
    let pending = false;
    const highlight = () => {
      let current = sections[0];
      for (const section of sections) {
        if (section.heading.getBoundingClientRect().top <= 100) current = section;
      }
      for (const section of sections) {
        if (section === current) section.link.setAttribute('aria-current', 'location');
        else section.link.removeAttribute('aria-current');
      }
      pending = false;
    };
    addEventListener('scroll', () => {
      if (!pending) { pending = true; requestAnimationFrame(highlight); }
    }, {passive: true});
    for (const link of links) link.addEventListener('click', () => {
      if (compact.matches) menu.open = false;
    });
    highlight();
    """
    page = ("<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            "<title>手把手教小鸭子跑步 · 从设计动作到 ONNX</title><style>" + style + "</style></head>"
            "<body><div class='layout'><aside class='sidebar'><details open><summary>章节目录</summary>"
            "<nav aria-label='教程章节'>" + toc + "</nav></details></aside>"
            "<main><div class='banner'>从第 0 课开始，按同一条路线动手。已有候选尚未通过直行验收，状态与文件校验记录见 manifest.json。</div>"
            + body + "</main></div><script>" + script + "</script></body></html>")
    output = args.guide.with_name("guide.html")
    output.write_text(page)
    print(f"Rendered {len(args.guide.read_text().splitlines())} guide lines to {output}")


if __name__ == "__main__":
    main()
