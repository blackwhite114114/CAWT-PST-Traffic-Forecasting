"""
Export SCI_Paper_因果小波多尺度交通速度预测.md to a publication-grade
Chinese academic Word (.docx) manuscript with:
  - Native editable Word OMML equations (via latex2mathml + Office MML2OMML.XSL)
  - Standard Chinese academic typography (SimSun / SimHei + Times New Roman)
  - Academic three-line tables (三线表) preserving bold, italic, underline, inline math
  - Academic three-line Algorithm box
  - Embedded 300 DPI figures with keep-with-next captions
  - Hanging-indent GB/T 7714-2015 references & centered page numbers
"""
import os
import re
import lxml.etree as ET
import latex2mathml.converter
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CODE_DIR)
MD_PATH = os.path.join(ROOT_DIR, 'SCI_Paper_因果小波多尺度交通速度预测.md')
OUT_PATH = os.path.join(ROOT_DIR, 'SCI_Paper_因果小波多尺度交通速度预测_正式中文稿.docx')

XSL_CANDIDATES = [
    r'C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL',
    r'C:\Program Files (x86)\Microsoft Office\root\Office16\MML2OMML.XSL',
    r'C:\Program Files\Microsoft Office\Office16\MML2OMML.XSL',
]
XSL_PATH = next((p for p in XSL_CANDIDATES if os.path.exists(p)), None)
if not XSL_PATH:
    raise FileNotFoundError('MML2OMML.XSL not found in Microsoft Office installation.')

MML2OMML = ET.XSLT(ET.parse(XSL_PATH))

OMML_FAILS = []


def clean_latex(tex: str) -> str:
    """Normalize LaTeX constructs for reliable latex2mathml -> OMML conversion."""
    s = tex.strip()
    # Replace \dfrac with \frac
    s = s.replace(r'\dfrac', r'\frac')
    # Replace spacing commands that sometimes confuse latex2mathml
    s = s.replace(r'\!', '')
    s = re.sub(r'\\\[[0-9]+pt\]', r'\\\\', s)
    # Handle \Big( \Big) \Big[ \Big]
    s = s.replace(r'\Big(', r'\left(').replace(r'\Big)', r'\right)')
    s = s.replace(r'\Big[', r'\left[').replace(r'\Big]', r'\right]')
    s = s.replace(r'\big(', '(').replace(r'\big)', ')')
    # Handle \bmod
    s = s.replace(r'\bmod', r'\operatorname{mod}')
    # Handle \text{...} with Chinese or spaces cleanly
    return s


def latex_to_omml_element(tex: str):
    """Convert LaTeX math string to Word OMML XML element (<m:oMath>)."""
    cleaned = clean_latex(tex)
    try:
        mml_str = latex2mathml.converter.convert(cleaned)
        mml_xml = ET.fromstring(mml_str.encode('utf-8'))
        omml_tree = MML2OMML(mml_xml)
        omml_root = omml_tree.getroot()
        # Strip xml:space or unwanted namespaces if needed; parse_xml via docx
        return parse_xml(ET.tostring(omml_root, encoding='unicode'))
    except Exception as e:
        OMML_FAILS.append((tex, str(e)))
        return None


def set_run_font(run, cn_font='宋体', en_font='Times New Roman', size_pt=10.5,
                 bold=False, italic=False, underline=False, color=None):
    run.font.name = en_font
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.underline = underline
    if color is not None:
        run.font.color.rgb = RGBColor(*color)
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn('w:rFonts'))
    if rFonts is None:
        rFonts = OxmlElement('w:rFonts')
        rPr.insert(0, rFonts)
    rFonts.set(qn('w:ascii'), en_font)
    rFonts.set(qn('w:hAnsi'), en_font)
    rFonts.set(qn('w:eastAsia'), cn_font)
    rFonts.set(qn('w:cs'), en_font)


def add_inline_formatted(paragraph, text, cn_font='宋体', en_font='Times New Roman',
                         size_pt=10.5, base_bold=False, base_italic=False,
                         base_underline=False, color=None):
    """Parse inline **bold**, *italic*, <u>underline</u>, and $math$ recursively."""
    # Tokenize by math first, then formatting tags
    token_pat = re.compile(
        r'(\$[^$]+\$'
        r'|\*\*[^*]+\*\*'
        r'|<u>[^<]+</u>'
        r'|\*[^*]+\*)'
    )
    pos = 0
    for m in token_pat.finditer(text):
        if m.start() > pos:
            r = paragraph.add_run(text[pos:m.start()])
            set_run_font(r, cn_font, en_font, size_pt, base_bold, base_italic, base_underline, color)
        tok = m.group(0)
        if tok.startswith('$') and tok.endswith('$'):
            tex = tok[1:-1]
            omml = latex_to_omml_element(tex)
            if omml is not None:
                paragraph._p.append(omml)
            else:
                r = paragraph.add_run(tex)
                set_run_font(r, cn_font, en_font, size_pt, base_bold, True, base_underline, color)
        elif tok.startswith('**') and tok.endswith('**'):
            add_inline_formatted(paragraph, tok[2:-2], cn_font, en_font, size_pt,
                                 True, base_italic, base_underline, color)
        elif tok.startswith('<u>') and tok.endswith('</u>'):
            add_inline_formatted(paragraph, tok[3:-4], cn_font, en_font, size_pt,
                                 base_bold, base_italic, True, color)
        elif tok.startswith('*') and tok.endswith('*'):
            add_inline_formatted(paragraph, tok[1:-1], cn_font, en_font, size_pt,
                                 base_bold, True, base_underline, color)
        pos = m.end()
    if pos < len(text):
        r = paragraph.add_run(text[pos:])
        set_run_font(r, cn_font, en_font, size_pt, base_bold, base_italic, base_underline, color)


def set_cell_borders(cell, top=None, bottom=None, left=None, right=None):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.find(qn('w:tcBorders'))
    if tcBorders is None:
        tcBorders = OxmlElement('w:tcBorders')
        tcPr.append(tcBorders)
    for side, spec in [('top', top), ('bottom', bottom), ('left', left), ('right', right)]:
        el = tcBorders.find(qn(f'w:{side}'))
        if el is None:
            el = OxmlElement(f'w:{side}')
            tcBorders.append(el)
        if spec is None:
            el.set(qn('w:val'), 'none')
            el.set(qn('w:sz'), '0')
            el.set(qn('w:space'), '0')
            el.set(qn('w:color'), 'auto')
        else:
            val, sz, color = spec
            el.set(qn('w:val'), val)
            el.set(qn('w:sz'), str(sz))
            el.set(qn('w:space'), '0')
            el.set(qn('w:color'), color)


def set_cell_margins(cell, top=45, bottom=45, left=60, right=60):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = tcPr.find(qn('w:tcMar'))
    if tcMar is None:
        tcMar = OxmlElement('w:tcMar')
        tcPr.append(tcMar)
    for side, val in [('top', top), ('bottom', bottom), ('left', left), ('right', right)]:
        node = tcMar.find(qn(f'w:{side}'))
        if node is None:
            node = OxmlElement(f'w:{side}')
            tcMar.append(node)
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')


def set_table_no_borders(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:bottom w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:insideH w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '<w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '</w:tblBorders>'
    )
    old = tblPr.find(qn('w:tblBorders'))
    if old is not None:
        tblPr.remove(old)
    tblPr.append(borders)


def add_display_equation(doc, tex_body: str):
    """Add centered display OMML equation with right-aligned (N) tag in a borderless table."""
    tag = ''
    m = re.search(r'\\tag\{([^}]+)\}', tex_body)
    if m:
        tag = f'({m.group(1)})'
        tex_body = re.sub(r'\\tag\{[^}]+\}', '', tex_body).strip()

    tbl = doc.add_table(rows=1, cols=3)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_no_borders(tbl)

    widths = [Cm(1.4), Cm(13.8), Cm(1.4)]
    row = tbl.rows[0]
    for idx, w in enumerate(widths):
        cell = row.cells[idx]
        cell.width = w
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_margins(cell, top=40, bottom=40, left=0, right=0)

    # Center cell: equation
    p_eq = row.cells[1].paragraphs[0]
    p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_eq.paragraph_format.space_before = Pt(3)
    p_eq.paragraph_format.space_after = Pt(3)
    omml = latex_to_omml_element(tex_body)
    if omml is not None:
        p_eq._p.append(omml)
    else:
        r = p_eq.add_run(tex_body)
        set_run_font(r, '宋体', 'Times New Roman', 10.5, italic=True)

    # Right cell: tag
    p_tag = row.cells[2].paragraphs[0]
    p_tag.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_tag.paragraph_format.space_before = Pt(3)
    p_tag.paragraph_format.space_after = Pt(3)
    if tag:
        r_t = p_tag.add_run(tag)
        set_run_font(r_t, '宋体', 'Times New Roman', 10.5)


def add_three_line_table(doc, md_rows):
    """Render Markdown table as academic three-line table (三线表)."""
    parsed = []
    for line in md_rows:
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        parsed.append(cells)
    # Remove separator row (---)
    header = parsed[0]
    data = [r for r in parsed[2:] if len(r) == len(header)]
    ncols = len(header)
    nrows = 1 + len(data)

    tbl = doc.add_table(rows=nrows, cols=ncols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = True
    set_table_no_borders(tbl)

    # Choose font size based on column count so wide 11-col tables stay crisp
    if ncols >= 10:
        fs = 7.5
        pad_lr = 32
    elif ncols >= 7:
        fs = 8.5
        pad_lr = 45
    else:
        fs = 9.0
        pad_lr = 60

    # Header row: top 1.5pt (sz=12), bottom 0.75pt (sz=6)
    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(OxmlElement('w:tblHeader'))
    trPr.append(OxmlElement('w:cantSplit'))

    for j, text in enumerate(header):
        cell = hdr_row.cells[j]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_borders(cell, top=('single', 12, '000000'), bottom=('single', 6, '000000'))
        set_cell_margins(cell, top=55, bottom=55, left=pad_lr, right=pad_lr)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.line_spacing = 1.1
        add_inline_formatted(p, text, '宋体', 'Times New Roman', fs, base_bold=True)

    # Data rows
    for i, row_vals in enumerate(data):
        row = tbl.rows[i + 1]
        r_trPr = row._tr.get_or_add_trPr()
        r_trPr.append(OxmlElement('w:cantSplit'))
        is_last = (i == len(data) - 1)
        for j, text in enumerate(row_vals):
            cell = row.cells[j]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if is_last:
                set_cell_borders(cell, bottom=('single', 12, '000000'))
            else:
                set_cell_borders(cell)
            set_cell_margins(cell, top=40, bottom=40, left=pad_lr, right=pad_lr)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.1
            add_inline_formatted(p, text, '宋体', 'Times New Roman', fs)


def add_algorithm_box(doc, code_lines):
    """Render Algorithm 1 as a clean academic three-line algorithm box."""
    lines = [l for l in code_lines if l.strip()]
    if not lines:
        return
    title = lines[0].strip()
    body_lines = lines[1:]

    tbl = doc.add_table(rows=2, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_no_borders(tbl)

    # Title row
    c0 = tbl.rows[0].cells[0]
    c0.width = Cm(16.6)
    set_cell_borders(c0, top=('single', 12, '000000'), bottom=('single', 6, '000000'))
    set_cell_margins(c0, top=60, bottom=60, left=80, right=80)
    p0 = c0.paragraphs[0]
    p0.paragraph_format.space_before = Pt(1)
    p0.paragraph_format.space_after = Pt(1)
    r0 = p0.add_run(title)
    set_run_font(r0, '黑体', 'Times New Roman', 9.5, bold=True)

    # Body row
    c1 = tbl.rows[1].cells[0]
    c1.width = Cm(16.6)
    set_cell_borders(c1, bottom=('single', 12, '000000'))
    set_cell_margins(c1, top=60, bottom=60, left=100, right=80)
    for idx, line in enumerate(body_lines):
        p = c1.paragraphs[0] if idx == 0 else c1.add_paragraph()
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.line_spacing = 1.25
        # Bold 输入/输出 or step numbers
        m_io = re.match(r'^(输入：|输出：)(.*)$', line)
        m_step = re.match(r'^(\d+:\s*)(.*)$', line)
        if m_io:
            r_k = p.add_run(m_io.group(1))
            set_run_font(r_k, '宋体', 'Times New Roman', 9.0, bold=True)
            r_v = p.add_run(m_io.group(2))
            set_run_font(r_v, '宋体', 'Times New Roman', 9.0)
        elif m_step:
            r_k = p.add_run(m_step.group(1))
            set_run_font(r_k, '宋体', 'Times New Roman', 9.0, bold=True)
            r_v = p.add_run(m_step.group(2))
            set_run_font(r_v, '宋体', 'Times New Roman', 9.0)
        else:
            r_v = p.add_run(line)
            set_run_font(r_v, '宋体', 'Times New Roman', 9.0)


def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = p.add_run()
    set_run_font(r1, '宋体', 'Times New Roman', 9.5)
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls('w'))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls('w'))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls('w'))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls('w'))
    r1._r.append(fldChar1)
    r1._r.append(instrText)
    r1._r.append(fldChar2)
    r1._r.append(fldChar3)


def build_docx():
    with open(MD_PATH, 'r', encoding='utf-8') as f:
        lines = [l.rstrip('\r\n') for l in f.readlines()]

    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.5)
    sec.bottom_margin = Cm(2.5)
    sec.left_margin = Cm(2.2)
    sec.right_margin = Cm(2.2)
    add_page_number_footer(sec)

    # Set default Normal style
    normal = doc.styles['Normal']
    normal.font.name = 'Times New Roman'
    normal.font.size = Pt(10.5)
    normal._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')

    i = 0
    n = len(lines)
    current_section = 'title'

    while i < n:
        line = lines[i].strip()

        # Skip blank lines and horizontal rules
        if not line or line == '---':
            i += 1
            continue

        # 1. Main Chinese Title (# ...)
        if line.startswith('# '):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.line_spacing = 1.25
            r = p.add_run(line[2:].strip())
            set_run_font(r, '黑体', 'Times New Roman', 16.5, bold=True)
            i += 1
            continue

        # 2. English Subtitle right after main title
        if current_section == 'title' and line.startswith('**Exposing'):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(12)
            p.paragraph_format.line_spacing = 1.2
            r = p.add_run(line.strip('*'))
            set_run_font(r, '宋体', 'Times New Roman', 13.0, bold=True)
            i += 1
            continue

        # 3. Level-1 Heading (## ...)
        if line.startswith('## '):
            h_text = line[3:].strip()
            if h_text == 'Highlights':
                current_section = 'highlights'
            elif h_text == '摘要':
                current_section = 'zh_abstract'
            elif h_text == 'Abstract':
                current_section = 'en_abstract'
            elif h_text == '参考文献':
                current_section = 'references'
            elif h_text.startswith('声明'):
                current_section = 'declarations'
            else:
                current_section = 'body'

            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.line_spacing = 1.25
            add_inline_formatted(p, h_text, '黑体', 'Times New Roman', 13.5, base_bold=True)
            i += 1
            continue

        # 4. Level-2 Heading (### ...)
        if line.startswith('### '):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(9)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.line_spacing = 1.25
            add_inline_formatted(p, line[4:].strip(), '黑体', 'Times New Roman', 12.0, base_bold=True)
            i += 1
            continue

        # 5. Level-3 Heading (#### ...)
        if line.startswith('#### '):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.line_spacing = 1.25
            add_inline_formatted(p, line[5:].strip(), '黑体', 'Times New Roman', 10.5, base_bold=True)
            i += 1
            continue

        # 6. Display Math block ($$ ... $$)
        if line == '$$':
            math_lines = []
            i += 1
            while i < n and lines[i].strip() != '$$':
                math_lines.append(lines[i])
                i += 1
            i += 1  # skip closing $$
            add_display_equation(doc, '\n'.join(math_lines))
            continue

        # 7. Code fence (Algorithm 1)
        if line.startswith('```'):
            code_lines = []
            i += 1
            while i < n and not lines[i].strip().startswith('```'):
                code_lines.append(lines[i])
                i += 1
            i += 1
            add_algorithm_box(doc, code_lines)
            continue

        # 8. Markdown Table
        if line.startswith('|'):
            tbl_lines = []
            while i < n and lines[i].strip().startswith('|'):
                tbl_lines.append(lines[i])
                i += 1
            add_three_line_table(doc, tbl_lines)
            continue

        # 9. Image (![alt](path))
        m_img = re.match(r'^!\[([^\]]*)\]\(([^)]+)\)$', line)
        if m_img:
            rel_path = m_img.group(2).replace('/', os.sep)
            img_path = os.path.join(ROOT_DIR, rel_path)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            if os.path.exists(img_path):
                run = p.add_run()
                run.add_picture(img_path, width=Cm(15.8))
            else:
                r = p.add_run(f'[Image missing: {rel_path}]')
                set_run_font(r, '宋体', 'Times New Roman', 9.5, color=(200, 0, 0))
            i += 1
            continue

        # 10. Table caption (**表 N...**)
        if re.match(r'^\*\*表\s*\d+', line):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.line_spacing = 1.2
            add_inline_formatted(p, line, '黑体', 'Times New Roman', 9.5)
            i += 1
            continue

        # 11. Figure caption (**图 N...**)
        if re.match(r'^\*\*图\s*\d+', line):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(8)
            p.paragraph_format.line_spacing = 1.25
            add_inline_formatted(p, line, '宋体', 'Times New Roman', 9.0)
            i += 1
            continue

        # 12. Table note (*注：...*)
        if line.startswith('*注：') and line.endswith('*'):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(8)
            p.paragraph_format.line_spacing = 1.2
            add_inline_formatted(p, line[1:-1], '宋体', 'Times New Roman', 8.5, base_italic=True)
            i += 1
            continue

        # 13. References ([1] ...)
        if current_section == 'references' and re.match(r'^\[\d+\]\s+', line):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Cm(0.75)
            p.paragraph_format.first_line_indent = Cm(-0.75)
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(1.5)
            p.paragraph_format.line_spacing = 1.2
            add_inline_formatted(p, line, '宋体', 'Times New Roman', 9.5)
            i += 1
            continue

        # 14. Numbered list item (1. ...)
        m_num = re.match(r'^(\d+\.)\s+(.*)$', line)
        if m_num:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Cm(0.74)
            p.paragraph_format.first_line_indent = Cm(-0.55)
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.35
            r_num = p.add_run(m_num.group(1) + ' ')
            set_run_font(r_num, '宋体', 'Times New Roman', 10.5, bold=True)
            add_inline_formatted(p, m_num.group(2), '宋体', 'Times New Roman', 10.5)
            i += 1
            continue

        # 15. Bullet list item (- ...)
        m_bul = re.match(r'^-\s+(.*)$', line)
        if m_bul:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Cm(0.74)
            p.paragraph_format.first_line_indent = Cm(-0.45)
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(2.5)
            p.paragraph_format.line_spacing = 1.3
            r_b = p.add_run('•  ')
            set_run_font(r_b, '宋体', 'Times New Roman', 10.0)
            fs = 9.5 if current_section == 'highlights' else 10.5
            add_inline_formatted(p, m_bul.group(1), '宋体', 'Times New Roman', fs)
            i += 1
            continue

        # 16. Regular paragraphs
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.4

        # Indent Chinese narrative paragraphs by 2 characters (21 pt), except labels/English/Declarations
        is_label = line.startswith('**关键词**') or line.startswith('**Keywords**') or \
                   line.startswith('**English:') or line.startswith('**中文对照') or \
                   current_section in ('en_abstract', 'highlights', 'declarations')
        if not is_label:
            p.paragraph_format.first_line_indent = Pt(21)
        elif line.startswith('**关键词**') or line.startswith('**Keywords**'):
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)

        fs = 10.0 if current_section in ('zh_abstract', 'en_abstract', 'highlights') else 10.5
        add_inline_formatted(p, line, '宋体', 'Times New Roman', fs)
        i += 1

    doc.save(OUT_PATH)
    print('Exported:', OUT_PATH)
    print('OMML conversion failures:', len(OMML_FAILS))
    for tex, err in OMML_FAILS:
        print('  FAIL:', tex, '->', err)


if __name__ == '__main__':
    build_docx()
