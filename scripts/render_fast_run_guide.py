"""Build the readable HTML guide from its single Markdown source."""

import argparse
from pathlib import Path

import markdown2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("guide", type=Path)
    args = parser.parse_args()
    markdown = markdown2.markdown(args.guide.read_text(), extras=[
        "tables", "fenced-code-blocks", "toc", "header-ids", "strike"])
    style = """
    :root{color-scheme:light;font-family:-apple-system,BlinkMacSystemFont,'PingFang SC',sans-serif;color:#17202b}
    *{box-sizing:border-box}body{margin:0;background:#f7f8fa;line-height:1.75}
    main{max-width:1160px;margin:0 auto;padding:48px 40px 100px;background:white}
    h1{font-size:32px;line-height:1.4}h2{margin:48px 0 20px;padding-top:16px;border-top:1px solid #ddd}
    h3{margin-top:36px}a{color:#1768a3;text-decoration:none}a:hover{text-decoration:underline}
    p,li{font-size:15px}table{width:100%;border-collapse:collapse;margin:24px 0;table-layout:auto}
    th,td{text-align:left;vertical-align:top;padding:10px 12px;border:1px solid #dce1e6;font-size:14px}
    th{background:#eef3f7}td:first-child{min-width:150px}pre{padding:18px;background:#f2f5f8;overflow-x:auto;border-radius:6px;line-height:1.55}
    code{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:13px;overflow-wrap:anywhere}
    pre code{overflow-wrap:normal}img{max-width:100%;height:auto;display:block;margin:24px auto}
    details{padding:16px 24px;background:#f2f5f8;border-radius:6px;margin:28px 0}details ul{margin-top:8px}
    summary{cursor:pointer;font-weight:600}.banner{padding:12px 18px;background:#fff3d6;border-left:4px solid #ba871a}
    @media(max-width:700px){main{padding:24px 16px}h1{font-size:25px}table{display:block;overflow-x:auto}th,td{min-width:130px}}
    """
    page = ("<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            "<title>小鸭子快速跑步 · 全部物料与操作指南</title><style>" + style + "</style></head>"
            "<body><main><div class='banner'>训练物料快照：当前候选尚未通过0.50 m/s直行验收。具体状态见status.json。</div>"
            "<details><summary>章节目录</summary>" + markdown.toc_html + "</details>"
            + str(markdown) + "</main></body></html>")
    output = args.guide.with_name("guide.html")
    output.write_text(page)
    print(f"Rendered {len(args.guide.read_text().splitlines())} guide lines to {output}")


if __name__ == "__main__":
    main()
