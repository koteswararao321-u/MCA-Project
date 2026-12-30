"""Pure-Python Excel (.xlsx) and PDF (.pdf) exporters for Attendance Reports."""

import io
import zipfile
from html import escape


def _col_letter(idx: int) -> str:
    """Convert 1-based column index to Excel column letters (e.g. 1 -> A, 27 -> AA)."""
    letters = []
    while idx > 0:
        idx, rem = divmod(idx - 1, 26)
        letters.append(chr(65 + rem))
    return ''.join(reversed(letters))


def build_attendance_xlsx(headers: list[str], rows: list[list], sheet_title: str = 'Attendance Report') -> bytes:
    """Generate a valid OOXML .xlsx workbook in memory without external dependencies."""
    all_rows = [headers] + rows
    sheet_rows_xml = []

    for r_idx, row in enumerate(all_rows, start=1):
        cells_xml = []
        style_id = '1' if r_idx == 1 else '0'
        for c_idx, val in enumerate(row, start=1):
            ref = f"{_col_letter(c_idx)}{r_idx}"
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                cells_xml.append(f'<c r="{ref}" s="{style_id}"><v>{val}</v></c>')
            else:
                text = escape(str(val if val is not None else ''))
                cells_xml.append(f'<c r="{ref}" t="inlineStr" s="{style_id}"><is><t>{text}</t></is></c>')
        sheet_rows_xml.append(f'<row r="{r_idx}">{"".join(cells_xml)}</row>')

    safe_title = escape(sheet_title[:31] or 'Report')
    worksheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(sheet_rows_xml)}</sheetData>'
        '</worksheet>'
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets><sheet name="{safe_title}" sheetId="1" r:id="rId1"/></sheets>'
        '</workbook>'
    )
    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="2">'
        '<font><sz val="11"/><name val="Calibri"/></font>'
        '<font><b/><sz val="11"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font>'
        '</fonts>'
        '<fills count="3">'
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FF1E3A8A"/></patternFill></fill>'
        '</fills>'
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="2">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1"/>'
        '</cellXfs>'
        '</styleSheet>'
    )
    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        '</Types>'
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '</Relationships>'
    )
    wb_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        '</Relationships>'
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.writestr('[Content_Types].xml', content_types_xml)
        zf.writestr('_rels/.rels', rels_xml)
        zf.writestr('xl/workbook.xml', workbook_xml)
        zf.writestr('xl/_rels/workbook.xml.rels', wb_rels_xml)
        zf.writestr('xl/styles.xml', styles_xml)
        zf.writestr('xl/worksheets/sheet1.xml', worksheet_xml)
    return buf.getvalue()


def _pdf_escape(text: str) -> str:
    return text.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')


def build_attendance_pdf(
    title: str,
    subtitle: str,
    headers: list[str],
    rows: list[dict],
) -> bytes:
    """
    Generate a clean multi-page PDF 1.4 report in memory.
    Each row dict has keys: 'cells' (list[str]) and 'is_low' (bool, highlights in red if <75%).
    """
    page_w, page_h = 595, 842  # A4 portrait
    margin_x = 36
    y_start = 795
    row_h = 20
    col_widths = [125, 85, 70, 75, 75, 90]  # fits 6 columns nicely (~520pt)

    pages_ops: list[list[str]] = []
    current_ops: list[str] = []
    y = y_start

    def start_page():
        nonlocal current_ops, y
        current_ops = []
        # Header banner
        current_ops.append('0.11 0.23 0.54 rg')
        current_ops.append(f'{margin_x} 775 {page_w - 2 * margin_x} 40 re f')
        current_ops.append('1 1 1 rg')
        current_ops.append(f'BT /F2 13 Tf {margin_x + 12} 798 Td ({_pdf_escape(title)}) Tj ET')
        current_ops.append(f'BT /F1 9 Tf {margin_x + 12} 783 Td ({_pdf_escape(subtitle)}) Tj ET')
        # Table header
        y = 748
        current_ops.append('0.90 0.93 0.97 rg')
        current_ops.append(f'{margin_x} {y - 5} {page_w - 2 * margin_x} {row_h} re f')
        current_ops.append('0.10 0.14 0.22 rg')
        x = margin_x + 6
        for idx, h in enumerate(headers):
            w = col_widths[idx] if idx < len(col_widths) else 80
            current_ops.append(f'BT /F2 9 Tf {x} {y} Td ({_pdf_escape(str(h)[:22])}) Tj ET')
            x += w
        y -= row_h

    start_page()
    for row in rows:
        if y < 55:
            pages_ops.append(current_ops)
            start_page()
        cells = row.get('cells', [])
        is_low = bool(row.get('is_low', False))
        if is_low:
            current_ops.append('0.99 0.91 0.91 rg')
            current_ops.append(f'{margin_x} {y - 5} {page_w - 2 * margin_x} {row_h} re f')
            current_ops.append('0.80 0.10 0.10 rg')
        else:
            current_ops.append('0.12 0.16 0.23 rg')

        x = margin_x + 6
        for idx, cell in enumerate(cells):
            w = col_widths[idx] if idx < len(col_widths) else 80
            current_ops.append(f'BT /F1 9 Tf {x} {y} Td ({_pdf_escape(str(cell)[:24])}) Tj ET')
            x += w
        # Subtle row divider
        current_ops.append('0.86 0.88 0.92 RG 0.5 w')
        current_ops.append(f'{margin_x} {y - 5} m {page_w - margin_x} {y - 5} l S')
        y -= row_h

    pages_ops.append(current_ops)

    # Assemble PDF objects
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b'')  # placeholder 1
    pages_id = add_obj(b'')    # placeholder 2
    font1_id = add_obj(b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>')
    font2_id = add_obj(b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>')

    page_ids = []
    for ops in pages_ops:
        stream_bytes = '\n'.join(ops).encode('latin-1', errors='replace')
        content_id = add_obj(
            f'<< /Length {len(stream_bytes)} >>\nstream\n'.encode('ascii') + stream_bytes + b'\nendstream'
        )
        page_id = add_obj(
            (
                f'<< /Type /Page /Parent {pages_id} 0 R '
                f'/MediaBox [0 0 {page_w} {page_h}] '
                f'/Resources << /Font << /F1 {font1_id} 0 R /F2 {font2_id} 0 R >> >> '
                f'/Contents {content_id} 0 R >>'
            ).encode('ascii')
        )
        page_ids.append(page_id)

    kids = ' '.join(f'{pid} 0 R' for pid in page_ids)
    objects[catalog_id - 1] = f'<< /Type /Catalog /Pages {pages_id} 0 R >>'.encode('ascii')
    objects[pages_id - 1] = f'<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>'.encode('ascii')

    out = io.BytesIO()
    out.write(b'%PDF-1.4\n')
    offsets = [0]
    for i, obj in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(f'{i} 0 obj\n'.encode('ascii'))
        out.write(obj)
        out.write(b'\nendobj\n')
    xref_pos = out.tell()
    out.write(f'xref\n0 {len(objects) + 1}\n'.encode('ascii'))
    out.write(b'0000000000 65535 f \n')
    for off in offsets[1:]:
        out.write(f'{off:010d} 00000 n \n'.encode('ascii'))
    out.write(
        f'trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\nstartxref\n{xref_pos}\n%%EOF'.encode('ascii')
    )
    return out.getvalue()


def build_attendance_zip(files: list[tuple[str, bytes]]) -> bytes:
    """Bundle multiple in-memory export files (e.g., .xlsx and .pdf) into a single ZIP archive."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as zf:
        for filename, content in files:
            zf.writestr(filename, content)
    return buf.getvalue()
