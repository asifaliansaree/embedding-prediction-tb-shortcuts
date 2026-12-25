"""Report markdown -> PDF with headless Chrome.  python src/make_pdf.py reports/final_report.md   (needs: pip install markdown)"""
import re
import subprocess
import sys
from pathlib import Path

import markdown

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CSS = """@page{size:A4;margin:17mm 16mm} body{font:10.5pt/1.42 Georgia,serif;color:#111} h1{font-size:19pt;margin:0 0 4pt}
h2{font-size:13pt;color:#444;margin:0 0 8pt} h3{font-size:13.5pt;margin:16pt 0 5pt} h4{font-size:11.5pt;margin:12pt 0 4pt}
h1,h2,h3,h4{font-family:Helvetica,Arial,sans-serif;break-after:avoid} hr{border:0;border-top:1px solid #ccc;margin:10pt 0}
table{border-collapse:collapse;font:8.8pt/1.3 Helvetica,Arial,sans-serif;margin:7pt 0;width:100%;break-inside:avoid}
th,td{border:1px solid #bbb;padding:3pt 5pt;text-align:left;vertical-align:top} th{background:#eef1f5}
img{max-width:100%;max-height:150mm;display:block;margin:8pt auto 3pt} p:has(img){break-inside:avoid;break-after:avoid;margin:0}
p:has(img)+p{font-size:9pt;color:#333;margin-top:2pt} code{font-size:9pt} li{margin:2pt 0}"""
src = Path(sys.argv[1]).resolve()
html = src.with_suffix(".tmp.html")
# python-markdown needs a blank line before a list; GitHub does not
text = re.sub(r"(?m)^(?!\s*(?:[-*]|\d+\.) )(\S.*)\n(?=(?:- |1\. ))", r"\1\n\n", src.read_text())
body = markdown.markdown(text, extensions=["tables", "sane_lists"])
html.write_text(f"<!doctype html><meta charset=utf-8><title>{src.stem}</title><style>{CSS}</style>{body}")
try:
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={src.with_suffix('.pdf')}", html.as_uri()], check=True, capture_output=True, timeout=90)
finally:
    html.unlink()
print("wrote", src.with_suffix(".pdf"))
