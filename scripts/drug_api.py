import json
import posixpath
import re
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
import xml.etree.ElementTree as ET


PROJECT_DIR = Path(__file__).resolve().parent
WORKBOOK_PATH = PROJECT_DIR / "cid_unique.xlsx"
MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


def _column_index(reference):
    letters = re.match(r"[A-Z]+", reference)
    if not letters:
        raise ValueError(f"Invalid spreadsheet cell reference: {reference}")
    index = 0
    for letter in letters.group(0):
        index = index * 26 + ord(letter) - ord("A") + 1
    return index - 1


def _read_cell(cell, shared_strings):
    value = cell.find(f"{{{MAIN_NS}}}v")
    if cell.attrib.get("t") == "inlineStr":
        return "".join(text.text or "" for text in cell.iter(f"{{{MAIN_NS}}}t"))
    if value is None or value.text is None:
        return ""
    if cell.attrib.get("t") == "s":
        return shared_strings[int(value.text)]
    return value.text


def load_drugs():
    with zipfile.ZipFile(WORKBOOK_PATH) as workbook:
        workbook_xml = ET.fromstring(workbook.read("xl/workbook.xml"))
        relationships = ET.fromstring(workbook.read("xl/_rels/workbook.xml.rels"))
        relation_targets = {
            relation.attrib["Id"]: relation.attrib["Target"]
            for relation in relationships.findall(f"{{{PACKAGE_REL_NS}}}Relationship")
        }
        first_sheet = workbook_xml.find(f".//{{{MAIN_NS}}}sheet")
        if first_sheet is None:
            raise ValueError("The drug workbook does not contain a worksheet.")

        relation_id = first_sheet.attrib[f"{{{REL_NS}}}id"]
        target = relation_targets[relation_id]
        sheet_path = target.lstrip("/")
        if not sheet_path.startswith("xl/"):
            sheet_path = posixpath.normpath(posixpath.join("xl", sheet_path))

        shared_strings = []
        if "xl/sharedStrings.xml" in workbook.namelist():
            strings_xml = ET.fromstring(workbook.read("xl/sharedStrings.xml"))
            shared_strings = [
                "".join(text.text or "" for text in item.iter(f"{{{MAIN_NS}}}t"))
                for item in strings_xml.findall(f"{{{MAIN_NS}}}si")
            ]

        sheet_xml = ET.fromstring(workbook.read(sheet_path))
        rows = sheet_xml.findall(f".//{{{MAIN_NS}}}sheetData/{{{MAIN_NS}}}row")
        if not rows:
            raise ValueError("The drug workbook contains no drug records.")

        header = {
            _column_index(cell.attrib["r"]): _read_cell(cell, shared_strings)
            for cell in rows[0].findall(f"{{{MAIN_NS}}}c")
        }
        header_indexes = {name: index for index, name in header.items()}
        if "cid" not in header_indexes or "cid_title" not in header_indexes:
            raise ValueError("The drug workbook must include cid and cid_title columns.")

        drugs = []
        for row in rows[1:]:
            cells = {
                _column_index(cell.attrib["r"]): _read_cell(cell, shared_strings)
                for cell in row.findall(f"{{{MAIN_NS}}}c")
            }
            raw_cid = cells.get(header_indexes["cid"], "").strip()
            name = cells.get(header_indexes["cid_title"], "").strip()
            if not raw_cid and not name:
                continue
            if not raw_cid or not name:
                raise ValueError(f"Drug workbook row {row.attrib.get('r', '?')} has a missing CID or name.")
            drugs.append({"cid": int(raw_cid), "name": name})

    if not drugs:
        raise ValueError("No complete drug records were found in the workbook.")
    return drugs


class DrugApiHandler(BaseHTTPRequestHandler):
    drugs = []

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def _send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        request = urlsplit(self.path)
        if request.path == "/":
            page = (PROJECT_DIR / "DDIcheckerhomepage.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)
            return
        if request.path != "/api/v1/drugs":
            self.send_error(404)
            return

        params = parse_qs(request.query, keep_blank_values=True)
        query = params.get("q", [""])[0].strip()
        try:
            limit = int(params.get("limit", ["20"])[0])
            offset = int(params.get("offset", ["0"])[0])
        except ValueError:
            self._send_json(400, {
                "error": {"code": "invalid_pagination", "message": "limit and offset must be integers."}
            })
            return

        if limit < 1 or limit > 100 or offset < 0:
            self._send_json(400, {
                "error": {"code": "invalid_pagination", "message": "limit must be 1-100 and offset must be non-negative."}
            })
            return
        if "q" in params and not query:
            self._send_json(400, {
                "error": {"code": "invalid_query", "message": "q must not be empty when provided."}
            })
            return

        normalized_query = query.casefold()
        matches = [
            drug for drug in self.drugs
            if not normalized_query or normalized_query in drug["name"].casefold()
        ]
        self._send_json(200, {
            "items": matches[offset:offset + limit],
            "total": len(matches),
            "limit": limit,
            "offset": offset,
        })


def main():
    DrugApiHandler.drugs = load_drugs()
    server = ThreadingHTTPServer(("127.0.0.1", 8000), DrugApiHandler)
    print(f"Loaded {len(DrugApiHandler.drugs)} drugs. Open http://127.0.0.1:8000/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping drug search server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
